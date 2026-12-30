"""What a customer sees of their own jobs and models (ticket C12, contract tags jobs and models).

The Coordinator knows everything about a job, including which devices trained it. A customer must never learn that
(decision 8), so these views are built from an allow-list: only the fields below leave this module, whatever the
Coordinator returns. Devices are never named, listed or counted; recoveries are reported only as "the work moved".

A job is the team's if the Platform started it from the team's paid order (`job_owners`). Anything else looks missing.
"""

from __future__ import annotations

import asyncio
import http.client
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterator

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, load_only

from ekido_core.recipes import RECIPES

from . import accounts
from .accounts import AccountError, JobOwner, Principal
from .model_download import model_response
from .payments import PaymentOrder
from .request_id import forward_request_id
from .v1_inference_authority import allowed_engine_hosts, model_manifest

CoordinatorCall = Callable[[str, str], tuple[int, Any]]
MAX_MODEL_BYTES = 1024 * 1024 * 1024

STAGES = {
    "OPEN": "starting", "ASSIGNED": "starting",
    "RUNNING": "training", "RECOVERING": "training",
    "VALIDATING": "checking", "COMPLETED": "checking", "DISPUTED": "checking",
    "SETTLED": "passed", "REFUNDED": "refunded", "FAILED": "refunded", "CANCELLED": "cancelled",
}
MODEL_READY = {"COMPLETED", "SETTLED"}
DONE_STAGES = {"passed", "refunded", "cancelled"}
# The live stream (ticket #156). The close codes tell the page whether trying again makes sense.
LIVE_INTERVAL = 5.0  # seconds between looks at the Coordinator, the same as the page's old polling
LIVE_MAX_SECONDS = 1800  # then closed; the page connects again, which checks the sign-in again from the start
LISTED = 50  # jobs or models in one answer, the newest
LOOKED_AT = 200  # a team's newest jobs searched for models: refunded ones among them must not hide an older model
LIVE_PER_PERSON = 5
CLOSE_DONE, CLOSE_BAD_ORIGIN, CLOSE_SIGN_IN, CLOSE_NOT_FOUND, CLOSE_TOO_MANY = 1000, 1008, 4401, 4404, 4429
SESSION_COOKIE = "ekido_session"


def _when(value: Any) -> datetime | None:
    """An event's timestamp, or None when it has none or it is not one."""
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _check_progress(value: Any) -> dict[str, int] | None:
    """Only a valid (done, total) pair of integers leaves here; anything else becomes None."""
    if not isinstance(value, dict):
        return None
    done, total = value.get("done"), value.get("total")
    if type(done) is not int or type(total) is not int:
        return None
    if total < 1 or not (0 <= done <= total):
        return None
    return {"done": done, "total": total}


def job_timing(job: dict, events: list[dict], now: datetime | None = None) -> dict[str, Any]:
    """Only times and counts, for a page that shows how long things take: whether the job waits for a device, how fast the training
    goes, how long the final check has run and how many checkers have answered. No device or checker is named, listed or identified:
    a number of answers says nothing about who gave them."""
    now = now or datetime.now(timezone.utc)
    first = last = checking = None
    answered: set[str] = set()
    no_device = False
    for event in events if isinstance(events, list) else []:
        kind, data = event.get("type"), event.get("data") if isinstance(event.get("data"), dict) else {}
        at = _when(event.get("ts"))
        if kind == "training.progress" and at is not None:
            first, last = first or at, at
        elif kind == "job.state_changed" and data.get("to") == "VALIDATING" and at is not None:
            checking = at
        elif kind == "quality.result" and data.get("is_final"):
            answered.add(str(data.get("verifier", len(answered))))
        elif kind == "failure.warning" and data.get("rule") == "NO_PROVIDER":
            no_device = True
    state = str(job.get("state", ""))
    steps = [e["data"]["step"] for e in events if isinstance(events, list) and e.get("type") == "training.progress"
             and isinstance(e.get("data"), dict) and isinstance(e["data"].get("step"), int)]
    seconds = (last - first).total_seconds() if first and last else None
    return {
        "waiting_for_device": no_device and state == "OPEN",
        "training_seconds": round(seconds, 1) if seconds is not None else None,
        "steps_per_second": round((max(steps) - min(steps)) / seconds, 2) if seconds and seconds > 0 and len(steps) > 1 else None,
        "checking_seconds": round(max(0.0, (now - checking).total_seconds()), 1) if checking and state == "VALIDATING" else None,
        "checks_answered": len(answered),
        "check_progress": _check_progress(job.get("check_progress")) if state == "VALIDATING" else None,
    }


def _healthy(origin: str) -> bool:
    """A direct request to a validated origin. No proxy, redirects or unbounded headers."""
    url = urllib.parse.urlsplit(origin)
    deadline = time.monotonic() + 1
    try:
        with closing(http.client.HTTPConnection(url.hostname, url.port, timeout=1)) as connection:
            connection.request("GET", "/health")
            # Only the status line matters. Bound both the bytes and the time spent on a slow reply.
            reply = b""
            while len(reply) < 4096 and (left := deadline - time.monotonic()) > 0:
                connection.sock.settimeout(left)
                chunk = connection.sock.recv(4096 - len(reply))
                if not chunk:
                    break
                reply += chunk
                if b"\r\n" in reply:
                    fields = reply.split(b"\r\n", 1)[0].split()
                    return len(fields) >= 2 and fields[0] in (b"HTTP/1.0", b"HTTP/1.1") and fields[1] == b"200"
    except (OSError, ValueError, http.client.HTTPException):
        pass
    return False


class Serving:
    """Read the manifest each time, but remember a health answer for ten seconds."""

    def __init__(self, model_root: str, allowed_hosts: str):
        self.root = Path(model_root).resolve() if model_root else None
        self.hosts = allowed_engine_hosts(allowed_hosts)
        self.cache: dict[str, tuple[str, float, bool]] = {}
        self.lock = threading.Lock()

    def status(self, job_id: str, finished: datetime | None) -> tuple[str, str | None]:
        """The state, and for a ready model the kind of API key it accepts (test or live)."""
        if self.root is None:
            return "unavailable", None
        try:
            item = model_manifest(self.root, job_id, self.hosts)
        except FileNotFoundError:
            if finished and datetime.now(timezone.utc) - finished >= timedelta(hours=1):
                return "unavailable", None
            return "pending", None
        except (OSError, ValueError, RuntimeError):
            return "unavailable", None
        if item["job_id"] != job_id:
            return "unavailable", None
        origin, mode = item["engine_url"], item.get("mode", "live")
        with self.lock:
            cached = self.cache.get(job_id)
            fresh = cached is not None and cached[0] == origin and cached[1] > time.monotonic()
        if fresh:
            return ("ready", mode) if cached[2] else ("unavailable", None)

        healthy = _healthy(origin)
        with self.lock:
            if len(self.cache) >= 256 and job_id not in self.cache:
                self.cache.pop(next(iter(self.cache)))
            self.cache[job_id] = (origin, time.monotonic() + 10, healthy)
        return ("ready", mode) if healthy else ("unavailable", None)


def customer_view(job: dict, events: list[dict], order: PaymentOrder | None, *, serving: Serving | None = None) -> dict[str, Any]:
    """The allow-listed view of one job. Every value is computed here; nothing is passed through from the Coordinator."""
    spec = job.get("spec") if isinstance(job.get("spec"), dict) else {}
    state = str(job.get("state", ""))
    steps_done, recoveries, final = 0, 0, None
    finished = None
    for event in events if isinstance(events, list) else []:
        kind, data = event.get("type"), event.get("data") if isinstance(event.get("data"), dict) else {}
        if kind == "job.state_changed" and data.get("to") == "SETTLED":
            finished = _when(event.get("ts")) or finished
        elif kind == "training.progress" and isinstance(data.get("step"), int):
            steps_done = max(steps_done, data["step"])
        elif kind == "checkpoint.accepted" and isinstance(data.get("step"), int):
            steps_done = max(steps_done, data["step"])
        elif kind == "recovery.step" and data.get("stage") == "RESUMED":
            recoveries += 1  # one recovery sends about eight steps; only RESUMED means the work moved
        elif kind == "quality.result" and data.get("is_final") and isinstance(data.get("accuracy"), (int, float)):
            final = data
    recipe = RECIPES.get(spec.get("recipe_id", ""))
    total = spec.get("total_logical_steps") if isinstance(spec.get("total_logical_steps"), int) else None
    quality = None
    if recipe is not None:
        quality = {"metric": recipe.metric, "floor": recipe.floor, "score": None, "passed": None}
        if final is not None:
            quality["score"] = round(float(final["accuracy"]), 4)
            quality["passed"] = str(final.get("verdict", "")).upper() in ("PASS", "ACCEPT", "ACCEPTED")
    job_id = str(job.get("job_id", ""))
    stage = STAGES.get(state, "starting")
    status = key_mode = None
    if stage == "passed":
        status, key_mode = serving.status(job_id, finished) if serving else ("unavailable", None)
    return {
        "job_id": job_id,
        "state": state,
        "stage": stage,
        "serving": status,
        "serving_key": key_mode,
        "recipe_id": recipe.recipe_id if recipe else None,
        "recipe_title": recipe.title if recipe else None,
        "base_model": (spec.get("model") or {}).get("id") if isinstance(spec.get("model"), dict) else None,
        "steps_done": min(steps_done, total) if total else steps_done,
        "total_steps": total,
        "moved_devices": recoveries,  # how many times the work moved to another device; never which ones
        "quality": quality,
        "model_ready": state in MODEL_READY,
        "finished_at": finished.isoformat() if finished else None,  # when it was paid out as passed
        "timing": job_timing(job, events),
        "payment": {"order_id": order.id, "status": order.status, "amount_paise": order.amount_paise} if order else None,
    }


def build_customer_jobs_router(engine: Engine, principal: Callable, coordinator: Callable[[], CoordinatorCall],
                               coordinator_url: Callable[[], tuple[str, str]], *, allowed_origins: list[str] | None = None,
                               live_interval: Callable[[], float] = lambda: LIVE_INTERVAL,
                               model_root: str = "", allowed_hosts: str = "") -> APIRouter:
    router = APIRouter(prefix="/v1")
    serving = Serving(model_root, allowed_hosts)
    origins = set(allowed_origins or [])
    watching: dict[str, int] = {}
    watching_lock = threading.Lock()

    def own(session: Session, who: Principal, job_id: str) -> JobOwner:
        owner = session.get(JobOwner, job_id)
        if owner is None:
            raise AccountError("NOT_FOUND", "No such job.", 404)
        accounts.require_role(session, who, owner.org_id, "owner", "admin", "member")  # another team's job looks missing
        return owner

    def read(path: str) -> Any:
        try:
            status, body = coordinator()("GET", path)
        except OSError:
            raise AccountError("UNAVAILABLE", "Training status isn't reachable right now. Try again in a minute.", 503) from None
        if status == 404:
            raise AccountError("NOT_FOUND", "No such job.", 404)
        if status >= 400:
            raise AccountError("UNAVAILABLE", "Training status isn't reachable right now. Try again in a minute.", 502)
        return body

    # Only what a customer sees of an order: its quote can be large.
    order_fields = load_only(PaymentOrder.id, PaymentOrder.job_id, PaymentOrder.status, PaymentOrder.amount_paise)

    def view(job_id: str, *, detail: bool = False, orders: dict[str, PaymentOrder] | None = None) -> dict[str, Any]:
        quoted = urllib.parse.quote(job_id, safe="")
        job, events = read(f"/jobs/{quoted}"), read(f"/jobs/{quoted}/timeline")
        if orders is not None:
            order = orders.get(job_id)
        else:
            with Session(engine) as session:
                order = session.scalar(select(PaymentOrder).options(order_fields).where(PaymentOrder.job_id == job_id))
        job = job if isinstance(job, dict) else {}
        result = customer_view(job, events if isinstance(events, list) else [], order,
                               serving=serving if detail and job.get("job_id") == job_id else None)
        if not detail:
            del result["serving"], result["serving_key"]
        return result

    def newest(org_id: str, who: Principal, look_at: int) -> Iterator[dict[str, Any]]:
        """The team's jobs, the last ordered first. One the Coordinator no longer has is left out."""
        with Session(engine) as session:
            accounts.require_role(session, who, org_id, "owner", "admin", "member")
            rows = session.execute(
                select(JobOwner.job_id, PaymentOrder).options(order_fields).outerjoin(PaymentOrder, PaymentOrder.job_id == JobOwner.job_id)
                .where(JobOwner.org_id == org_id).order_by(PaymentOrder.created_at.desc().nulls_last(), JobOwner.job_id).limit(look_at)).all()
        orders = {job_id: order for job_id, order in rows if order is not None}
        for job_id, _ in rows:
            try:
                yield view(job_id, orders=orders)
            except AccountError as exc:
                if exc.status != 404:
                    raise

    @router.get("/orgs/{org_id}/jobs", tags=["jobs"])
    def team_jobs(org_id: str, who: Principal = Depends(principal)) -> list[dict[str, Any]]:
        return list(newest(org_id, who, LISTED))

    @router.get("/jobs/{job_id}", tags=["jobs"])
    def one_job(job_id: str, who: Principal = Depends(principal)) -> dict[str, Any]:
        with Session(engine) as session:
            own(session, who, job_id)
        return view(job_id, detail=True)

    @router.get("/jobs/{job_id}/proof", tags=["jobs"])
    def job_proof(job_id: str, who: Principal = Depends(principal)) -> dict[str, Any]:
        """Hashes, and where they are on the chain. `none` before the job is paid out (and for a refunded one), `waiting` until its batch is
        written. It never says who trained the model: the split is only in it as a salted hash."""
        with Session(engine) as session:
            own(session, who, job_id)
        try:
            found = read(f"/jobs/{urllib.parse.quote(job_id, safe='')}/proof")
        except AccountError as exc:
            if exc.status == 404:
                return {"status": "none"}
            raise
        batch = found.get("batch") if isinstance(found, dict) else None
        if not isinstance(batch, dict):
            raise AccountError("UNAVAILABLE", "Training status isn't reachable right now. Try again in a minute.", 502)
        if batch.get("status") != "ANCHORED":
            return {"status": "waiting"}
        return {"status": "anchored", **{k: found[k] for k in ("record", "index", "tree_size", "path", "batch")}}

    def watcher(token: str | None, job_id: str) -> str:
        """The signed-in person, if they may see this job right now. Raises AccountError otherwise."""
        with Session(engine) as session:
            user_id = accounts.user_for_session(session, token)
            if user_id is None:
                raise AccountError("SIGN_IN_REQUIRED", "Sign in.", 401)
            own(session, Principal(via="session", user_id=user_id), job_id)
            return user_id

    def close_code(exc: AccountError) -> int:
        return CLOSE_SIGN_IN if exc.status == 401 else CLOSE_NOT_FOUND  # another team's job looks missing here too

    async def wait(socket: WebSocket, seconds: float) -> bool:
        """Sleep, but notice at once if the page goes away. Whatever the page sends is read and ignored. False: it left."""
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            try:
                message = await asyncio.wait_for(socket.receive(), left)
            except asyncio.TimeoutError:
                break
            if message["type"] == "websocket.disconnect":
                return False
        return True

    @router.websocket("/jobs/{job_id}/live")
    async def live(socket: WebSocket, job_id: str) -> None:
        """The same allow-listed view as `GET /v1/jobs/{id}`, sent when it changes. Session cookie only.

        A browser sends the cookie with a WebSocket from any site and CORS does not apply, so the Origin must be one of ours."""
        if socket.headers.get("origin") not in origins:
            await socket.close(CLOSE_BAD_ORIGIN)
            return
        token = socket.cookies.get(SESSION_COOKIE)
        await socket.accept()  # accepted first, so the page can read why it is closed
        try:
            user_id = await run_in_threadpool(watcher, token, job_id)
        except AccountError as exc:
            await socket.close(close_code(exc))
            return
        with watching_lock:
            if watching.get(user_id, 0) >= LIVE_PER_PERSON:
                over = True
            else:
                over, watching[user_id] = False, watching.get(user_id, 0) + 1
        if over:
            await socket.close(CLOSE_TOO_MANY)
            return
        try:
            sent, ends = None, time.monotonic() + LIVE_MAX_SECONDS
            while time.monotonic() < ends:
                try:
                    await run_in_threadpool(watcher, token, job_id)  # every time: a sign-out or a removal ends the stream
                except AccountError as exc:
                    await socket.close(close_code(exc))
                    return
                try:
                    message = {"type": "job", "job": await run_in_threadpool(view, job_id, detail=True)}
                except AccountError as exc:
                    if exc.status == 404:
                        await socket.close(CLOSE_NOT_FOUND)
                        return
                    message = {"type": "unavailable"}  # never the Coordinator's own words
                if message != sent:
                    await socket.send_json(message)
                    sent = message
                if message.get("job", {}).get("stage") in DONE_STAGES:
                    break
                if not await wait(socket, live_interval()):
                    return
            await socket.close(CLOSE_DONE)
        except (WebSocketDisconnect, RuntimeError):
            pass  # the page went away while we were sending
        finally:
            with watching_lock:
                watching[user_id] -= 1
                if not watching[user_id]:
                    del watching[user_id]

    @router.get("/orgs/{org_id}/models", tags=["models"])
    def team_models(org_id: str, who: Principal = Depends(principal)) -> list[dict[str, Any]]:
        """A model is a job whose final model passed its check. Its id is the job's id."""
        models = ({"model_id": j["job_id"], **j} for j in newest(org_id, who, LOOKED_AT) if j["model_ready"])
        return list(islice(models, LISTED))

    @router.get("/models/{model_id}/download", tags=["models"])
    def download(model_id: str, who: Principal = Depends(principal)) -> Response:
        """The trained model as a zip (weights, manifest and a script to try it), only once it has passed."""
        with Session(engine) as session:
            job_id = own(session, who, model_id).job_id  # the stored id, never the text from the address
        if not view(job_id)["model_ready"]:
            raise AccountError("NOT_READY", "This model hasn't passed its check yet, so there's nothing to download.", 409)
        base, token = coordinator_url()
        request = urllib.request.Request(base.rstrip("/") + f"/jobs/{urllib.parse.quote(job_id, safe='')}/model")
        forward_request_id(request)
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=120) as response:
                return model_response(response, f"ekido-model-{job_id[:8]}.zip", MAX_MODEL_BYTES)
        except urllib.error.HTTPError as error:
            if error.code == 410:
                raise AccountError("DATA_ERASED", "This job's data was deleted, so its model can no longer be downloaded.", 410) from None
            raise AccountError("NOT_READY" if error.code == 404 else "UNAVAILABLE", "The model file isn't available right now.", 409 if error.code == 404 else 502) from None
        except OSError:
            raise AccountError("UNAVAILABLE", "The model file isn't reachable right now. Try again in a minute.", 503) from None

    return router
