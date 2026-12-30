"""Few examples, more rows, and the customer approves before training (ticket #154, the Platform half; contract: distillation, 25 Nov).

A customer with only a few examples (the plan: 30 to learn from, 20 to test with) asks for generated examples. One quote covers both steps. This
module is the Platform's side of that flow; the Coordinator's side (placing the generation job on a T4-class device, storing the rows) is separate.

    paid order (HELD) whose quote asked for distillation
      -> POST   /v1/orgs/{org}/distillations                  starts the generation job              GENERATING
      -> (the Coordinator posts the rows to /internal/distillations/{id}/generated)
           rows pass the checks                                                                     REVIEW (20 random generated rows to look at)
           rows fail the checks, or the job fails                full refund                        FAILED
      -> GET    .../distillations                               the newest sets of the team, without rows
      -> GET    .../distillations/{id}                          the state and, in REVIEW, the sample
      -> POST   .../distillations/{id}/remove                   mark sample rows wrong
      -> POST   .../distillations/{id}/regenerate               once: a new generation               GENERATING
      -> POST   .../distillations/{id}/approve                  builds the training set, starts it   APPROVED, then TRAINING
      -> POST   .../distillations/{id}/reject                   full refund                          REJECTED

Rules kept here:
- The sample is 20 rows drawn at random from the **generated** rows with the system's random source, never from the customer's test rows (those are
  not in the generated file at all, and a generated row equal to a test input fails the whole file).
- Rows the customer removes are left out of the training set. If more than a quarter of the sample is removed, the answer says so and suggests
  regenerating; it does not force it.
- Regenerating is allowed once. Rejecting, or a failed generation, refunds the order in full (`RazorpayRail.refund`, which is idempotent).
- Training is started on the paid order exactly like a normal job (same claim, same budget, same link), so the Coordinator settles or refunds it
  when it ends. **The generation job is not linked to the order**, so settlement ignores it: what the generation provider is paid is an open
  question (see the PR).
- Everything is the team's own: another team's distillation looks missing (404). The generated rows are customer data and are erased with the team.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, DateTime, Integer, LargeBinary, String, delete, func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, defer, mapped_column

from ekido_core import distill_contract
from ekido_core.job_states import JobState
from ekido_core.recipes import recipe

from . import accounts, data_lock
from .accounts import AccountError, JobOwner, Principal
from .models import Base, Timestamped, utcnow
from .payments import HELD, NEEDS_REVIEW, REFUNDED, LedgerEntry, PaymentError, PaymentOrder
from .v1_datasets import Dataset, Quote, dataset_bytes, json_line, recipe_job, split_rows
from .v1_jobs import activate_linked_job, activate_new_job, cancel_quietly, claim_marker, create_paid_job, is_stale_claim, job_state, release_claim, uncertain_error

GENERATING, REVIEW, APPROVED, TRAINING, REJECTED, FAILED = "GENERATING", "REVIEW", "APPROVED", "TRAINING", "REJECTED", "FAILED"
SAMPLE_SIZE = 20
LISTED = 20
MAX_REGENERATIONS = 1
SUGGEST_REGENERATE_ABOVE = 0.25
MAX_GENERATED_ROWS = 20_000

# (method, path, JSON or raw bytes body) -> (status, parsed JSON); raises OSError when the Coordinator cannot be reached.
CoordinatorPost = Callable[[str, str, "dict | bytes | None"], "tuple[int, Any]"]


class Distillation(Timestamped, Base):
    """One distillation of one paid order. The generated rows are customer data: they are erased with the team."""

    __tablename__ = "distillations"
    org_id: Mapped[str] = mapped_column(String(36), index=True)
    order_id: Mapped[str] = mapped_column(String(36), unique=True)
    dataset_id: Mapped[str] = mapped_column(String(36))
    state: Mapped[str] = mapped_column(String(16), index=True)
    generation_job_id: Mapped[str | None] = mapped_column(String(36))
    generating_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # when the current generation started; see `sweep_stuck_generations`
    generated: Mapped[bytes | None] = mapped_column(LargeBinary)
    generated_wrapped_key: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    generated_rows: Mapped[int] = mapped_column(Integer, default=0)
    generated_sha256: Mapped[str | None] = mapped_column(String(64))
    sample: Mapped[list] = mapped_column(JSON, default=list)  # indexes into the generated rows
    removed: Mapped[list] = mapped_column(JSON, default=list)  # indexes the customer marked wrong (all inside the sample)
    regenerations: Mapped[int] = mapped_column(Integer, default=0)
    training_dataset_id: Mapped[str | None] = mapped_column(String(36))
    training_job_id: Mapped[str | None] = mapped_column(String(36))
    reason: Mapped[str | None] = mapped_column(String(200))


class StartBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1, max_length=36)


class RemoveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    indices: list[int] = Field(min_length=1, max_length=SAMPLE_SIZE)


class GenerationFailed(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generation_job_id: str | None = None
    reason: str = Field(default="the generation job failed", max_length=200)


class SweepBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    older_than_minutes: int = Field(default=360, ge=15, le=7 * 24 * 60)  # 6 hours unless told otherwise


class Generated(BaseModel):
    """What the Coordinator posts when generation finished: the rows file and the verifier's verdict on it."""

    model_config = ConfigDict(extra="forbid")
    generation_job_id: str | None = None
    rows_jsonl: str = Field(max_length=40_000_000)
    passed: bool
    reasons: list[str] = Field(default_factory=list, max_length=40)


def normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def generation_request(quote: dict, dataset: Dataset, *, attempt: int, wrapper: data_lock.IdentityWrapper | None) -> tuple[dict, str]:
    """The generation job for a paid quote: the `distill-gen/v1` spec and `seeds.jsonl`, both as docs/api/distill-gen-v1.md in ekido-core says.
    The test rows never leave the Platform: the spec carries only hashes of their inputs."""
    r = recipe(dataset.recipe_id)
    content = data_lock.read_dataset(dataset, wrapper)
    seeds = [{column: row[column] for column in r.columns} for row in split_rows(content, "train")]
    seeds_bytes = distill_contract.jsonl_bytes(seeds)
    wanted = quote["plan"]["generated_rows"]
    spec = {
        "template": distill_contract.TEMPLATE,
        "recipe_id": dataset.recipe_id,
        "teacher": {"id": distill_contract.TEACHER_ID, "revision": distill_contract.TEACHER_REVISION,
                    "quantization": distill_contract.TEACHER_QUANTIZATION},
        "seeds": {"sha256": hashlib.sha256(seeds_bytes).hexdigest(), "bytes": len(seeds_bytes), "rows": len(seeds)},
        "test_input_sha256": distill_contract.test_input_hashes(dataset.recipe_id, split_rows(content, "test")),
        "per_seed": min(20, max(1, -(-wanted // max(1, len(seeds))))),
        "generation_seed": int(dataset.sha256[:8], 16) % 1_000_000 + attempt,
        "max_new_tokens": 96,
        "attempts": 3,
        "filter_version": distill_contract.FILTER_VERSION,
        "attempt": attempt,
    }
    problems = distill_contract.spec_problems(spec)
    if problems:
        raise AccountError("GENERATION_REFUSED", "These examples cannot be used to generate more: " + "; ".join(problems[:3]), 422)
    return spec, seeds_bytes.decode("utf-8")


def own(session: Session, org_id: str, distillation_id: str, *, for_update: bool = False) -> Distillation:
    row = session.get(Distillation, distillation_id, options=[defer(Distillation.generated)], with_for_update=for_update,
                      populate_existing=for_update)
    if row is None or row.org_id != org_id:
        raise AccountError("NOT_FOUND", "No such distillation.", 404)
    return row


def _lock_for_review(session: Session, org_id: str, distillation_id: str) -> Distillation:
    # On Postgres, FOR UPDATE serializes concurrent remove/restore/approve on this row.
    # On SQLite, FOR UPDATE is ignored; end the read-only role check so the no-op UPDATE takes a clean write lock before reading `removed`.
    if session.get_bind().dialect.name == "sqlite":
        session.rollback()
        session.execute(update(Distillation).where(Distillation.id == distillation_id, Distillation.org_id == org_id,
                                                   Distillation.state == REVIEW).values(state=REVIEW))
    return own(session, org_id, distillation_id, for_update=True)


def _edit_removed(session: Session, org_id: str, distillation_id: str, indices: list[int], *, restore: bool) -> Distillation:
    row = _lock_for_review(session, org_id, distillation_id)
    action = "put back" if restore else "marked wrong"
    if row.state != REVIEW:
        raise AccountError("NOT_IN_REVIEW", f"Rows can only be {action} while the examples are being reviewed; this is {row.state}.", 409)
    if any(i not in (row.sample or []) for i in indices):
        raise AccountError("NOT_IN_SAMPLE", f"Only the rows shown for review can be {action}.", 422)
    current = set(row.removed or [])
    row.removed = sorted(current - set(indices) if restore else current | set(indices))
    session.commit()
    return row


def _refund_view(session: Session, row: Distillation) -> dict[str, Any] | None:
    """What payments.py actually records about the money for a FAILED or REJECTED set. Never says refunded without a matching ledger entry."""
    if row.state not in (REJECTED, FAILED):
        return None
    order = session.get(PaymentOrder, row.order_id)
    if order is None:
        return None
    refunded_paise = -(session.scalar(
        select(func.coalesce(func.sum(LedgerEntry.amount_paise), 0))
        .where(LedgerEntry.order_id == order.id, LedgerEntry.kind == "REFUND")
    ) or 0)
    if order.status == REFUNDED and order.amount_paise > 0 and refunded_paise == order.amount_paise:
        return {"status": "refunded", "amount_paise": refunded_paise}
    if order.status == REFUNDED:
        return {"status": "pending", "amount_paise": order.amount_paise}
    if order.status == HELD and not (order.job_id and not order.job_id.startswith("claim-")):
        return {"status": "retry", "amount_paise": order.amount_paise}
    if order.status == NEEDS_REVIEW:
        return {"status": "pending", "amount_paise": order.amount_paise}
    return {"status": "none", "amount_paise": 0}


def generated_rows(row: Distillation, wrapper: data_lock.IdentityWrapper | None) -> list[dict]:
    return [json.loads(line) for line in data_lock.read_generated(row, wrapper).decode("utf-8").split("\n") if line.strip()]


def view(row: Distillation, *, with_sample: bool = False, wrapper: data_lock.IdentityWrapper | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"distillation_id": row.id, "order_id": row.order_id, "state": row.state, "generated_rows": row.generated_rows,
                           "removed": len(row.removed or []), "regenerations_left": max(0, MAX_REGENERATIONS - row.regenerations),
                           "training_job_id": row.training_job_id, "reason": row.reason}
    if row.state == REVIEW:
        sample = row.sample or []
        out["suggest_regenerate"] = bool(sample) and len(row.removed or []) / len(sample) > SUGGEST_REGENERATE_ABOVE
        if with_sample:
            rows = generated_rows(row, wrapper)
            out["sample"] = [{"index": i, "removed": i in (row.removed or []), **rows[i]} for i in sample]
    return out


# ------------------------------------------------------------------------------------------------------------- what happens, step by step

def _refund(rail, session: Session, order_id: str, reason: str) -> None:
    if rail is None:
        raise AccountError("PAYMENTS_UNAVAILABLE", "Payments aren't set up on this server yet.", 503)
    try:
        rail.refund(session, order_id, reason)
    except PaymentError as exc:
        raise AccountError(exc.code, exc.detail, exc.status) from None


def _ensure_refunded(session: Session, row: Distillation, rail) -> None:
    """A failed or rejected distillation must end with the money back. If the order is still HELD (the refund failed earlier), try again."""
    order = session.get(PaymentOrder, row.order_id)
    if order is not None and order.status == HELD and not (order.job_id and not order.job_id.startswith("claim-")):
        _refund(rail, session, row.order_id, row.reason or "distillation ended without a model")


def _start_generation(session: Session, row: Distillation, quote: dict, dataset: Dataset, coordinator: CoordinatorPost, wrapper: data_lock.IdentityWrapper | None) -> None:
    """Ask the Coordinator for the generation job. On any refusal nothing changes and the caller sees why."""
    spec, seeds_jsonl = generation_request(quote, dataset, attempt=row.regenerations, wrapper=wrapper)
    try:
        status, created = coordinator("POST", "/distillations", {"spec": spec, "distillation_id": row.id, "seeds_jsonl": seeds_jsonl})
    except OSError:
        raise AccountError("UNAVAILABLE", "The training service is not reachable. Nothing was charged again; try again.", 503) from None
    if status not in (200, 201) or not isinstance(created, dict) or not isinstance(created.get("job_id"), str) or not created["job_id"]:
        detail = created.get("detail") if isinstance(created, dict) and isinstance(created.get("detail"), str) else "the service refused it"
        raise AccountError("GENERATION_REFUSED", "The example generation could not start: " + detail[:200], 422 if status in (400, 409, 422) else 502)
    row.generation_job_id = created["job_id"]
    row.generating_since = utcnow()


def sweep_stuck_generations(session: Session, rail, *, older_than: timedelta, now: datetime | None = None) -> dict[str, int]:
    """For a timer. (1) Fail and refund every distillation that has been GENERATING for longer than `older_than`: the Coordinator never
    reported, so the customer's money must not stay held for ever. (2) Retry the refund of any FAILED or REJECTED one whose order is still
    held (an earlier refund failed). One refund that fails does not stop the others; it is counted in `refund_errors` and the next run retries it.
    Safe to run twice."""
    now = now or utcnow()
    cutoff = now - older_than
    failed = errors = 0
    handled: set[str] = set()
    for row in list(session.scalars(select(Distillation).options(defer(Distillation.generated)).where(Distillation.state == GENERATING))):
        since = row.generating_since or row.created_at
        since = since if since.tzinfo else since.replace(tzinfo=cutoff.tzinfo)
        if since > cutoff:
            continue
        handled.add(row.id)
        try:
            fail_generation(session, row.id, "example generation took too long", rail)
            failed += 1
        except AccountError:
            session.rollback()
            failed += 1  # it is FAILED now (the state was saved before the refund); only the refund is outstanding
            errors += 1
    for row in list(session.scalars(select(Distillation).options(defer(Distillation.generated)).where(Distillation.state.in_((FAILED, REJECTED))))):
        if row.id in handled:
            continue  # just failed above; its refund was tried once in this run
        try:
            _ensure_refunded(session, row, rail)
        except AccountError:
            session.rollback()
            errors += 1
    return {"failed": failed, "refund_errors": errors}


def _lock_generation(session: Session, distillation_id: str, generation_job_id: str | None = None) -> Distillation:
    if session.get_bind().dialect.name == "sqlite":
        session.execute(update(Distillation).where(Distillation.id == distillation_id).values(state=Distillation.state))
    row = session.get(Distillation, distillation_id, options=[defer(Distillation.generated)], with_for_update=True, populate_existing=True)
    if row is None:
        raise AccountError("NOT_FOUND", "No such distillation.", 404)
    if generation_job_id is not None:
        if row.generation_job_id is None and row.state == GENERATING:
            # A lost start reply leaves the job unknown. A stale verdict would discard its rows forever.
            raise AccountError("UNAVAILABLE", "The generation job is not confirmed yet. Try again.", 503)
        if row.generation_job_id != generation_job_id:
            raise AccountError("STALE_GENERATION", "This report is for a different generation job.", 409)
    return row


def accept_rows(session: Session, distillation_id: str, body: Generated, rail, wrapper: data_lock.IdentityWrapper | None) -> Distillation:
    """The Coordinator's report that generation finished. Idempotent: a repeat after the state moved on changes nothing."""
    row = _lock_generation(session, distillation_id, body.generation_job_id)
    if row.state != GENERATING:
        if row.state == FAILED:
            _ensure_refunded(session, row, rail)  # a repeat of the same report retries a refund that failed the first time
        return row
    dataset = session.get(Dataset, row.dataset_id)
    problem = None if body.passed else "the rows failed the verifier's checks: " + ", ".join(body.reasons[:8])
    rows: list[dict] = []
    if problem is None:
        try:
            rows = [json.loads(line) for line in body.rows_jsonl.split("\n") if line.strip()]
        except ValueError:
            problem = "the generated file is not JSON lines"
    if problem is None:
        r = recipe(dataset.recipe_id)
        columns = set(r.columns)
        source = r.columns[0]
        test_inputs = {normalise(x[source]) for x in split_rows(data_lock.read_dataset(dataset, wrapper), "test")}
        if not rows or len(rows) > MAX_GENERATED_ROWS:
            problem = "the generated file has no rows or too many"
        elif any(not isinstance(x, dict) or set(x) != columns or not all(isinstance(x[c], str) and x[c].strip() for c in columns) for x in rows):
            problem = "the generated rows do not have the recipe's columns"
        elif any(normalise(x[source]) in test_inputs for x in rows):
            problem = "a generated row equals one of the customer's test examples"  # the Platform checks this itself and does not rely on the verifier
    if problem is not None:
        row.state, row.reason = FAILED, problem[:200]
        session.commit()
        _refund(rail, session, row.order_id, "example generation failed")
        return row
    content = ("\n".join(json_line(x) for x in rows) + "\n").encode("utf-8")
    row.generated_rows = len(rows)
    data_lock.store_generated(row, content, wrapper)
    row.sample = sorted(secrets.SystemRandom().sample(range(len(rows)), min(SAMPLE_SIZE, len(rows))))
    row.removed, row.state, row.reason = [], REVIEW, None
    session.commit()
    return row


def fail_generation(session: Session, distillation_id: str, reason: str, rail, generation_job_id: str | None = None) -> Distillation:
    row = _lock_generation(session, distillation_id, generation_job_id)
    if row.state != GENERATING:
        if row.state == FAILED:
            _ensure_refunded(session, row, rail)
        return row
    row.state, row.reason = FAILED, reason[:200]
    session.commit()
    _refund(rail, session, row.order_id, "example generation failed")
    return row


def erase_distillations(session: Session, org_id: str) -> None:
    """Part of "delete my data": the generated rows, the datasets and quotes of an erased team."""
    session.execute(delete(Distillation).where(Distillation.org_id == org_id))
    session.execute(delete(Quote).where(Quote.org_id == org_id))
    session.execute(delete(Dataset).where(Dataset.org_id == org_id))


# ----------------------------------------------------------------------------------------------------------------------- the customer routes

def build_distill_router(engine: Engine, principal: Callable, coordinator: CoordinatorPost, rail: Callable[[], Any] = lambda: None,
                         *, wrapper: data_lock.IdentityWrapper | None) -> APIRouter:
    router = APIRouter(prefix="/v1")

    def db():
        with Session(engine) as session:
            yield session

    @router.post("/orgs/{org_id}/distillations", status_code=201, tags=["jobs"])
    def start(org_id: str, body: StartBody, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        order = session.get(PaymentOrder, body.order_id)
        if order is None or order.org_id != org_id:
            raise AccountError("NOT_FOUND", "No such order.", 404)
        if order.status != HELD:
            raise AccountError("NOT_PAID", f"This order is {order.status}, so no examples can be generated for it.", 409)
        quote = order.quote
        if not quote.get("distill") or not quote["plan"]["generated_rows"]:
            raise AccountError("NOT_A_DISTILLATION", "This order's quote did not ask for generated examples.", 422)
        quote_row = session.scalar(select(Quote).where(Quote.terms_hash == order.terms_hash, Quote.org_id == org_id))
        dataset = session.get(Dataset, quote_row.dataset_id) if quote_row is not None else None
        if dataset is None or dataset.sha256 != quote["dataset_sha256"]:
            raise AccountError("NOT_FOUND", "The examples this quote was made for are not here any more.", 404)
        if order.job_id:
            raise AccountError("ALREADY_STARTED", "A training job has already been started from this order.", 409)
        distillation_id = session.scalar(select(Distillation.id).where(Distillation.order_id == order.id))
        if distillation_id is None:
            row = Distillation(org_id=org_id, order_id=order.id, dataset_id=dataset.id, state=GENERATING, regenerations=0)
            session.add(row)
            try:
                session.flush()
                distillation_id = row.id
                session.commit()  # The Coordinator uses this id and attempt to find a job after a lost reply.
            except IntegrityError:
                session.rollback()
                raise AccountError("ALREADY_STARTED", "Example generation has already been started for this order.", 409) from None
        row = _lock_generation(session, distillation_id)
        if row.state != GENERATING or row.generation_job_id is not None or row.regenerations:
            raise AccountError("ALREADY_STARTED", "Example generation has already been started for this order.", 409)
        try:
            _start_generation(session, row, quote, dataset, coordinator, wrapper)
        except AccountError as exc:
            if exc.status != 422:  # Keep the same id for the retry.
                session.rollback()
                raise
            # A final no. The customer has paid for something that will never start, so the money goes back now.
            row.state, row.reason = FAILED, exc.detail[:200]
            session.commit()
            _refund(rail(), session, order.id, "example generation could not start")
            return view(row)
        session.commit()
        return view(row)

    @router.get("/orgs/{org_id}/distillations", tags=["jobs"])
    def mine(org_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> list[dict[str, Any]]:
        """The team's newest sets, so that a customer who closed the page finds the review again. No rows are in it."""
        accounts.require_role(session, who, org_id, "owner", "admin", "member")
        found = session.execute(select(Distillation, Dataset.recipe_id).join(Dataset, Dataset.id == Distillation.dataset_id).where(Distillation.org_id == org_id)
                                .options(defer(Distillation.generated)).order_by(Distillation.created_at.desc()).limit(LISTED)).all()
        return [{**view(row), "recipe_id": recipe_id, "created_at": row.created_at.isoformat()} for row, recipe_id in found]

    @router.get("/orgs/{org_id}/distillations/{distillation_id}", tags=["jobs"])
    def show(org_id: str, distillation_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin", "member")
        row = own(session, org_id, distillation_id)
        out = view(row, with_sample=True, wrapper=wrapper)
        out["created_at"] = row.created_at.isoformat()
        dataset = session.get(Dataset, row.dataset_id)
        if dataset is not None:
            source, target = recipe(dataset.recipe_id).columns
            out["recipe_id"] = dataset.recipe_id
            out["columns"] = {"input": source, "answer": target}
        refund = _refund_view(session, row)
        if refund is not None:
            out["refund"] = refund
        return out

    @router.post("/orgs/{org_id}/distillations/{distillation_id}/remove", tags=["jobs"])
    def remove(org_id: str, distillation_id: str, body: RemoveBody, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        row = _edit_removed(session, org_id, distillation_id, body.indices, restore=False)
        return view(row, with_sample=True, wrapper=wrapper)

    @router.post("/orgs/{org_id}/distillations/{distillation_id}/restore", tags=["jobs"])
    def restore(org_id: str, distillation_id: str, body: RemoveBody, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        row = _edit_removed(session, org_id, distillation_id, body.indices, restore=True)
        return view(row, with_sample=True, wrapper=wrapper)

    @router.post("/orgs/{org_id}/distillations/{distillation_id}/regenerate", tags=["jobs"])
    def regenerate(org_id: str, distillation_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        row = own(session, org_id, distillation_id, for_update=True)  # backfill must not leave a key behind when we clear the file
        if row.state != REVIEW:
            raise AccountError("NOT_IN_REVIEW", f"Examples can only be regenerated from the review step; this is {row.state}.", 409)
        if row.regenerations >= MAX_REGENERATIONS:
            raise AccountError("NO_REGENERATIONS_LEFT", "Examples can be regenerated once. Approve this set or reject it for a full refund.", 409)
        order = session.get(PaymentOrder, row.order_id)
        dataset = session.get(Dataset, row.dataset_id)
        row.regenerations += 1
        try:
            _start_generation(session, row, order.quote, dataset, coordinator, wrapper)
        except AccountError:
            session.rollback()
            raise
        row.generated, row.generated_wrapped_key, row.generated_sha256 = None, None, None
        row.state, row.generated_rows, row.sample, row.removed = GENERATING, 0, [], []
        row.generating_since = utcnow()
        session.commit()
        return view(row)

    @router.post("/orgs/{org_id}/distillations/{distillation_id}/approve", status_code=201, tags=["jobs"])
    def approve(org_id: str, distillation_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        row = _lock_for_review(session, org_id, distillation_id)
        if row.state not in (REVIEW, APPROVED):
            raise AccountError("NOT_IN_REVIEW", f"Only a set under review can be approved; this is {row.state}.", 409)
        order = session.get(PaymentOrder, row.order_id)
        seeds = session.get(Dataset, row.dataset_id)
        if row.state == REVIEW:
            seed_bytes = data_lock.read_dataset(seeds, wrapper)
            train = split_rows(seed_bytes, "train") + [x for i, x in enumerate(generated_rows(row, wrapper)) if i not in set(row.removed or [])]
            test = split_rows(seed_bytes, "test")
            content = dataset_bytes(seeds.recipe_id, train, test)
            combined = Dataset(org_id=org_id, recipe_id=seeds.recipe_id, train_rows=len(train),
                               test_rows=len(test), redactions=seeds.redactions or {})
            data_lock.store_dataset(combined, content, wrapper)
            session.add(combined)
            session.flush()
            row.training_dataset_id, row.state = combined.id, APPROVED
            session.commit()
        combined = session.get(Dataset, row.training_dataset_id)
        started = _start_training(session, row, order, combined, coordinator)
        return {**view(row), "job_id": started}

    @router.post("/orgs/{org_id}/distillations/{distillation_id}/reject", tags=["jobs"])
    def reject(org_id: str, distillation_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        row = own(session, org_id, distillation_id)
        if row.state == REJECTED:
            _ensure_refunded(session, row, rail())  # asking again retries a refund that failed the first time
            return view(row)
        if row.state not in (REVIEW, APPROVED):
            raise AccountError("CANNOT_REJECT", f"A set can only be rejected while it is under review; this is {row.state}.", 409)
        row.state, row.reason = REJECTED, "rejected by the customer"
        session.commit()
        _refund(rail(), session, row.order_id, "customer rejected the generated examples")
        return view(row)

    def _start_training(session: Session, row: Distillation, order: PaymentOrder, combined: Dataset, post: CoordinatorPost) -> str:
        """The same claim, dataset handover, budget and activation rules as a normal paid job (`v1_jobs`), on the approved training set."""
        if order is None or order.status != HELD:  # refunded (or never paid) while the examples were under review
            raise AccountError("NOT_PAID", "This order isn't paid any more, so no training can start from it.", 409)
        order_id = order.id
        if order.job_id and not order.job_id.startswith("claim-"):
            if row.training_job_id != order.job_id:
                raise AccountError("ALREADY_STARTED", "A training job has already been started from this order.", 409)
            job_id = order.job_id
            session.rollback()
            # An earlier request may have started it without hearing back. Then only our own state is behind.
            if job_state(post, job_id)[1] in (None, JobState.OPEN, JobState.CANCELLED):
                activate_linked_job(post, job_id)
            row.state = TRAINING
            session.commit()
            return job_id
        if is_stale_claim(order.job_id):  # a request that died after claiming left this behind; let the customer try again
            release_claim(session, order_id, order.job_id)
        claim = claim_marker()  # timestamped claim so a crashed request can be recovered safely: one paid order, one job
        taken = session.execute(update(PaymentOrder).where(PaymentOrder.id == order_id, PaymentOrder.job_id.is_(None), PaymentOrder.status == HELD)
                                .values(job_id=claim))
        session.commit()
        if taken.rowcount != 1:
            raise AccountError("ALREADY_STARTED", "A training job has already been started from this order.", 409)
        owns_claim = (PaymentOrder.id == order_id, PaymentOrder.job_id == claim)
        try:
            content = data_lock.read_dataset(combined, wrapper)
            dataset_sha256 = combined.sha256
            org_id = order.org_id
            spec, policy = _training_job(order.quote, combined, content)
            budget = (Decimal(order.quote["provider_budget_paise"]) / 100).quantize(Decimal("0.000001"))
            session.rollback()  # The claim is durable. Release the read transaction before calling the Coordinator.
            status, stored = post("PUT", f"/datasets/{dataset_sha256}", content)
            if status not in (200, 201):
                detail = stored.get("detail") if isinstance(stored, dict) and isinstance(stored.get("detail"), str) else "the service refused it"
                raise AccountError("JOB_REFUSED", "The training data could not be handed over: " + detail[:200], 502)
            status, created = create_paid_job(post, {"workload": spec, "policy": policy, "budget_usdc": str(budget), "deadline_seconds": 86_400})
            if status not in (200, 201) or not isinstance(created, dict) or not created.get("job_id"):
                raise AccountError("JOB_REFUSED", "The training job could not be created.", 422 if status in (400, 422) else 502)
            job_id = created["job_id"]
            # A slow request may have outlived its claim. Don't activate a second job.
            current = session.scalar(select(PaymentOrder.id).where(*owns_claim))
            session.rollback()
            if current is None:
                cancel_quietly(post, job_id)
                raise AccountError("ALREADY_STARTED", "A training job has already been started from this order.", 409)
        except OSError:
            release_claim(session, order_id, claim)
            raise AccountError("UNAVAILABLE", "The training service is not reachable. Nothing was charged again; try again.", 503) from None
        except AccountError:
            release_claim(session, order_id, claim)
            raise
        started = activate_new_job(post, session, order_id, job_id, claim)
        linked = session.execute(update(PaymentOrder).where(*owns_claim).values(job_id=job_id))
        if linked.rowcount != 1:  # the claim changed during activation
            session.rollback()
            cancel_quietly(post, job_id)
            raise AccountError("ALREADY_STARTED", "A training job has already been started from this order.", 409)
        session.add(JobOwner(job_id=job_id, org_id=org_id))
        row.training_job_id = job_id
        if started is not None:
            row.state = TRAINING
        session.commit()
        if started is None:
            raise uncertain_error()
        return job_id

    return router


def _training_job(quote: dict, combined: Dataset, content: bytes) -> tuple[dict, dict]:
    """The `llm-lora/v1` spec and policy for the approved set: `recipe_job` with the plan's generated rows already inside the dataset."""
    adjusted = {**quote, "plan": {**quote["plan"], "generated_rows": 0}, "dataset_sha256": combined.sha256}
    return recipe_job(adjusted, combined, content)
