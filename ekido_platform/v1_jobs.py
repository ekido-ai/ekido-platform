"""`POST /v1/orgs/{org_id}/jobs`: start a training job from a paid order (tickets C7 and A14, tag jobs).

The customer has paid (the order is HELD). This route checks that the order is theirs and claims it before creating a job.
If activation is uncertain, the order and team stay linked to the job. A retry can activate the same job if it is still OPEN.
When the job ends the Coordinator settles or refunds the order (ekido-coordinator fiat_settlement).

The job's budget is the order's provider budget in rupees (paise / 100); the Coordinator only uses it as a ceiling and to
weigh providers against each other. If the Coordinator refuses, the claim is released and nothing is recorded, so the customer
can try again. A team and a member cannot start a job from another team's order: it looks missing, not forbidden.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from decimal import Decimal
from typing import Any, Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ekido_core.job_states import JobState

from . import accounts, data_lock
from .accounts import AccountError, JobOwner, Principal
from .payments import EXPIRED_QUOTE, HELD, PaymentOrder, expired_capture, expiry_detail
from .request_id import forward_request_id

# (method, path, JSON body) -> (status, parsed JSON); raises OSError when the Coordinator cannot be reached.
CoordinatorPost = Callable[[str, str, dict | None], tuple[int, Any]]


class StartJob(BaseModel):
    """Either `{quote_id}` (the contract: the Platform builds the job from what was quoted and paid for), or the older
    `{order_id, workload, policy}`, where the workload is checked against the quote."""

    model_config = ConfigDict(extra="forbid")
    order_id: str | None = Field(default=None, min_length=1, max_length=36)
    quote_id: str | None = Field(default=None, min_length=1, max_length=36)
    workload: dict[str, Any] | None = None
    policy: dict[str, Any] | None = None
    deadline_seconds: int = Field(default=86_400, gt=0, le=7 * 24 * 3600)


# Starting a job makes the Coordinator probe real devices before it answers, which takes minutes, not seconds.
ACTIVATE_TIMEOUT = 300.0


def coordinator_poster(base_url: str, token: str, timeout: float = 20.0) -> CoordinatorPost:
    """Calls the Coordinator's operator API with a JSON body. No redirects; replies are capped at 2 MB."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def call(method: str, path: str, body: dict | bytes | None) -> tuple[int, Any]:
        raw_body = isinstance(body, bytes)  # a dataset upload: the exact bytes, not JSON
        data = body if raw_body else (json.dumps(body).encode() if body is not None else b"")
        request = urllib.request.Request(base_url.rstrip("/") + path, method=method, data=data)
        forward_request_id(request)
        request.add_header("Content-Type", "application/octet-stream" if raw_body else "application/json")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with opener.open(request, timeout=ACTIVATE_TIMEOUT if path.endswith("/activate") else timeout) as response:
                status, raw = response.status, response.read(2_000_001)
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read(2_000_001)
        if len(raw) > 2_000_000:
            raise OSError("Coordinator response too large")
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, None

    return call


STALE_CLAIM_SECONDS = 600


def claim_marker(now: float | None = None) -> str:
    """`claim-<unix time>-<random>`: the time lets a claim left by a crashed request be recognised later (36 characters at most)."""
    return f"claim-{int(now if now is not None else time.time())}-{uuid.uuid4().hex[:19]}"


def is_stale_claim(job_id: str | None, now: float | None = None) -> bool:
    if not job_id or not job_id.startswith("claim-"):
        return False
    try:
        stamp = int(job_id.split("-")[1])
    except (IndexError, ValueError):
        return True  # a claim we cannot read is not one of ours worth keeping
    return (now if now is not None else time.time()) - stamp > STALE_CLAIM_SECONDS


def workload_problems(quote: dict, workload: dict) -> list[str]:
    """What the customer is sending must be what they paid for: same recipe, model and data, and no more work than the quote's plan."""
    plan = quote.get("plan", {})
    model, dataset = workload.get("model"), workload.get("dataset")
    model = model if isinstance(model, dict) else {}
    dataset = dataset if isinstance(dataset, dict) else {}
    problems = []
    if workload.get("template") != "llm-lora/v1":
        problems.append("template must be llm-lora/v1")
    if workload.get("recipe_id") != quote.get("recipe_id"):
        problems.append("recipe_id is not the recipe that was quoted")
    if model.get("id") != quote.get("base_model"):
        problems.append("model.id is not the base model that was quoted")
    if dataset.get("sha256") != quote.get("dataset_sha256"):
        problems.append("dataset.sha256 is not the dataset that was quoted")
    if dataset.get("test_rows") != quote.get("test_rows"):
        problems.append("dataset.test_rows is not what was quoted")
    train = dataset.get("train_rows")
    if type(train) is not int or train > plan.get("train_rows", 0) + plan.get("generated_rows", 0):
        problems.append("dataset.train_rows is more than was quoted")
    steps = workload.get("total_logical_steps")
    if type(steps) is not int or steps > plan.get("total_logical_steps", 0):
        problems.append("total_logical_steps is more than was quoted")
    if workload.get("logical_batch_size") != plan.get("logical_batch_size"):
        problems.append("logical_batch_size is not what was quoted")
    return problems


def release_claim(session: Session, order_id: str, claim: str) -> None:
    session.execute(update(PaymentOrder).where(PaymentOrder.id == order_id, PaymentOrder.job_id == claim).values(job_id=None))
    session.commit()


def job_state(coordinator: CoordinatorPost, job_id: str) -> tuple[int | None, JobState | None]:
    try:
        status, job = coordinator("GET", f"/jobs/{job_id}", None)
        if status == 200 and isinstance(job, dict):
            return status, JobState(job.get("state"))
        return status, None
    except (OSError, ValueError):
        return None, None


def uncertain_error() -> AccountError:
    return AccountError("UNAVAILABLE", "Your job may still be starting. Please try again.", 503)


def ask_to_start(coordinator: CoordinatorPost, job_id: str) -> tuple[int | None, Any]:
    try:
        return coordinator("POST", f"/jobs/{job_id}/activate", None)
    except OSError:
        return None, None


def start_refusal(status: int, answer: Any) -> AccountError:
    return AccountError("JOB_REFUSED", "The job could not be started: " + _reason(answer), 422 if status in (400, 409, 422) else 502)


def activate_new_job(coordinator: CoordinatorPost, session: Session, order_id: str, job_id: str, claim: str) -> dict | None:
    """Start a job just made for this order. None if nobody can say whether it started: it must then stay linked to the order, or
    the customer's retry would start a second one."""
    status, started = ask_to_start(coordinator, job_id)
    if status == 200:
        return started or {}
    if not cancel_quietly(coordinator, job_id) and (status is None or status >= 500):
        _, state = job_state(coordinator, job_id)
        if state is None or state == JobState.OPEN:
            return None
        if state != JobState.CANCELLED:
            return {"state": state}
    release_claim(session, order_id, claim)
    if status is None:
        raise AccountError("UNAVAILABLE", "The training service is not reachable. Please try again.", 503)
    raise start_refusal(status, started)


def activate_linked_job(coordinator: CoordinatorPost, job_id: str) -> dict:
    """Start the job an order already has. Never cancels it or frees the order: a cancelled job's order is refunded, and a new job
    must not start from an order that is about to be. A job that never starts is refunded at its deadline."""
    status, state = job_state(coordinator, job_id)
    if state is None and status != 404:
        raise uncertain_error()
    if state != JobState.OPEN:
        raise AccountError("ALREADY_STARTED", "A job has already been started from this order.", 409)
    status, started = ask_to_start(coordinator, job_id)
    if status == 200:
        return started or {}
    if status is not None and status < 500:
        raise start_refusal(status, started)
    _, state = job_state(coordinator, job_id)
    if state in (None, JobState.OPEN, JobState.CANCELLED):
        raise uncertain_error()
    return {"state": state}


def build_jobs_router(engine: Engine, principal: Callable, coordinator: CoordinatorPost, *, wrapper: data_lock.IdentityWrapper | None) -> APIRouter:
    router = APIRouter(prefix="/v1")

    def db():
        with Session(engine) as session:
            yield session

    @router.post("/orgs/{org_id}/jobs", status_code=201)
    def start_job(org_id: str, body: StartJob, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        if (body.order_id is None) == (body.quote_id is None):
            raise AccountError("BAD_REQUEST", "Send a quote_id (or an order_id with its workload and policy).", 422)
        if body.quote_id is not None:
            order = session.scalar(select(PaymentOrder).where(PaymentOrder.quote_id == body.quote_id, PaymentOrder.org_id == org_id)
                                   .order_by((PaymentOrder.status == HELD).desc(), PaymentOrder.created_at.desc()))
            if order is None:
                raise AccountError("NOT_PAID", "This quote hasn't been paid for yet.", 402)
        else:
            order = session.get(PaymentOrder, body.order_id)
        if order is None or order.org_id != org_id:
            raise AccountError("NOT_FOUND", "No such order.", 404)
        if order.status != HELD:
            if expired_capture(session, order):
                raise AccountError(EXPIRED_QUOTE, expiry_detail(order), 410)
            raise AccountError("NOT_PAID", f"This order is {order.status}, so no job can start from it.", 402 if body.quote_id else 409)
        if order.job_id and not order.job_id.startswith("claim-"):
            order_id, job_id = order.id, order.job_id
            session.rollback()
            return {"job_id": job_id, "order_id": order_id, "state": activate_linked_job(coordinator, job_id).get("state")}
        if is_stale_claim(order.job_id):  # a request that died after claiming left this behind; let the customer try again
            release_claim(session, order.id, order.job_id)
        dataset_blob: tuple[str, bytes] | None = None
        if body.quote_id is not None:
            from .v1_datasets import Dataset, Quote, recipe_job

            quote_row = session.get(Quote, order.quote_id)
            dataset = session.get(Dataset, quote_row.dataset_id) if quote_row is not None else None
            if dataset is None:
                raise AccountError("NOT_FOUND", "The data for this quote is gone.", 404)
            content = data_lock.read_dataset(dataset, wrapper)
            workload, policy = recipe_job(order.quote, dataset, content)
            dataset_blob = (dataset.sha256, content)
        else:
            if body.workload is None or body.policy is None:
                raise AccountError("BAD_REQUEST", "An order_id needs its workload and policy.", 422)
            workload, policy = body.workload, body.policy
        problems = workload_problems(order.quote, workload)
        if problems:
            raise AccountError("WORKLOAD_MISMATCH", "This is not what was paid for: " + "; ".join(problems) + ".", 422)
        claim = claim_marker()
        order_id = order.id
        taken = session.execute(update(PaymentOrder).where(PaymentOrder.id == order_id, PaymentOrder.job_id.is_(None)).values(job_id=claim))
        session.commit()
        if taken.rowcount != 1:
            raise AccountError("ALREADY_STARTED", "A job has already been started from this order.", 409)
        budget = (Decimal(order.quote["provider_budget_paise"]) / 100).quantize(Decimal("0.000001"))
        session.rollback()  # Reading the budget after commit opened a new transaction.
        try:
            if dataset_blob is not None:
                # The providers fetch the rows by hash from the Coordinator's store; it re-checks the hash on write.
                status, stored = coordinator("PUT", f"/datasets/{dataset_blob[0]}", dataset_blob[1])
                if status not in (200, 201):
                    raise AccountError("JOB_REFUSED", "The training data could not be handed over: " + _reason(stored), 502)
            status, created = create_paid_job(coordinator, {"workload": workload, "policy": policy, "budget_usdc": str(budget), "deadline_seconds": body.deadline_seconds})
            if status != 200 and status != 201 or not isinstance(created, dict) or not created.get("job_id"):
                raise AccountError("JOB_REFUSED", "The job could not be created: " + _reason(created), 422 if status in (400, 422) else 502)
            job_id = created["job_id"]
            # A slow request may have outlived its claim. Don't activate a second job.
            owns_claim = (PaymentOrder.id == order_id, PaymentOrder.job_id == claim)
            current = session.scalar(select(PaymentOrder.id).where(*owns_claim))
            session.rollback()
            if current is None:
                cancel_quietly(coordinator, job_id)
                raise AccountError("ALREADY_STARTED", "A job has already been started from this order.", 409)
        except OSError:
            release_claim(session, order_id, claim)
            raise AccountError("UNAVAILABLE", "The training service is not reachable. Nothing was charged again; try again.", 503) from None
        except AccountError:
            release_claim(session, order_id, claim)
            raise
        started = activate_new_job(coordinator, session, order_id, job_id, claim)
        linked = session.execute(update(PaymentOrder).where(*owns_claim).values(job_id=job_id))
        if linked.rowcount != 1:  # the claim changed during activation
            session.rollback()
            cancel_quietly(coordinator, job_id)
            raise AccountError("ALREADY_STARTED", "A job has already been started from this order.", 409)
        session.add(JobOwner(job_id=job_id, org_id=org_id))
        session.commit()
        if started is None:
            raise uncertain_error()
        return {"job_id": job_id, "order_id": order_id, "state": started.get("state")}

    return router


def cancel_quietly(post: CoordinatorPost, job_id: str) -> bool:
    """Best effort: the Coordinator may be the thing that is unreachable. True only if it confirmed."""
    try:
        status, _ = post("POST", f"/jobs/{job_id}/cancel", None)
        return status == 200
    except OSError:
        return False


def create_paid_job(post: Callable, body: dict) -> tuple[int, Any]:
    """`POST /jobs` for a job a rupee order has paid for, saying so (`payment_rail: "fiat"`).

    A Coordinator with an on-chain escrow needs to be told, or it takes the job for an on-chain one and refuses it. A Coordinator that
    does not know the field, or has no rupee rail configured, refuses the request because of it and has created nothing: ask again
    without it, which is what such a Coordinator has always received. So neither service has to be deployed before the other."""
    status, created = post("POST", "/jobs", {**body, "payment_rail": "fiat"})
    if status == 422 and "payment_rail" in str(created):
        status, created = post("POST", "/jobs", body)
    return status, created


def _reason(body: Any) -> str:
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail[:200] if isinstance(detail, str) else "the service refused it"
