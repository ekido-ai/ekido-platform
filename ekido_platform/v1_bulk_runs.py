"""Bulk runs: a file of rows and a model in, the same file with an answer for each row out. Phones do the work.

The contract the website is built against is `docs/api/bulk-runs-v1.md` in ekido-devices; that repo's service hands the rows to phones, and this one
keeps the team's side: the upload, the price, the state and the results.

Rules kept here:
- **Only our own sample rows,** in a file with only the sample's column. So no customer text is stored here or sent to a phone.
- **Nothing is charged.** The price is shown; test mode.
- **Which phones did the work, or how many, is never shown.**
- The device service is asked when somebody looks at a run. If it is down, the last known state is shown.
- **A finished run gets a proof on the chain:** two hashes go to the Coordinator, which writes them with the jobs' proofs. Both are made again here
  first, from the rows and answers this team has, so a proof can't say anything else than what the customer got.
- **What a phone wrote is untrusted:** in the results file, an answer that a spreadsheet would run as a formula is made plain text.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Callable

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, delete, func, or_, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, defer, mapped_column

from . import accounts, bulk_samples
from .accounts import AccountError, Principal
from .models import Base, Timestamped, utcnow
from .request_id import forward_request_id
from .switches import refuse_if_paused, refuse_paused_team

log = logging.getLogger(__name__)

QUOTED, QUEUED, RUNNING, DONE, FAILED, CANCELLED = "quoted", "queued", "running", "done", "failed", "cancelled"
ACTIVE = (QUEUED, RUNNING)
MODEL_ID, MODEL_NAME = "sample-product-descriptions", "Product descriptions (sample)"
LABEL = "Writing product descriptions"  # what phone owners see
PAISE_PER_1000_ROWS = 500
PHONE_MILLI_PAISE_PER_ROW = 250  # what the device service pays a phone for a row; part of the terms
GST_PERCENT = 18
MAX_BYTES = 2_000_000
MAX_TOKENS = 128  # the same as when the checkers score this kind of answer
MAX_OPEN_RUNS = 10
QUOTE_HOURS = 24
PREVIEW = 20
LISTED = 50

# (method, path, JSON body) -> (status, parsed JSON); raises OSError when the service can't be reached. The Coordinator's calls look the same.
DevicesCall = Callable[[str, str, "dict | None"], "tuple[int, Any]"]


class BulkRun(Timestamped, Base):
    __tablename__ = "bulk_runs"
    org_id: Mapped[str] = mapped_column(String(36), ForeignKey("orgs.id"), index=True)
    model_id: Mapped[str] = mapped_column(String(64))
    file_name: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(16))
    rows_total: Mapped[int] = mapped_column(Integer)
    rows_done: Mapped[int] = mapped_column(Integer, default=0)
    price_paise: Mapped[int] = mapped_column(Integer)
    gst_paise: Mapped[int] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(String(300))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    running_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # when the first answer was seen; for the time left
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    model_sha256: Mapped[str | None] = mapped_column(String(64))  # the model file it was started with; part of its proof
    proof_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # when the Coordinator took the run's proof
    rows: Mapped[list] = mapped_column(JSON, deferred=True)
    answers: Mapped[list | None] = mapped_column(JSON, deferred=True)  # set when the run ends: one per row, null where there is none


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(max_length=64)
    file_name: str = Field(max_length=1000)
    csv: str


class SampleModel(BaseModel):
    """The model file phones download. Empty: bulk runs are switched off and no model is listed."""

    sha256: str = ""
    bytes: int = 0
    url: str = ""


def devices_client(base_url: str, token: str, timeout: float = 10.0) -> DevicesCall:
    """Calls the device service's internal routes. No redirects, so the token goes nowhere else."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    limit = 50_000_000

    def call(method: str, path: str, body: dict | None = None) -> tuple[int, Any]:
        if not base_url or not token:
            raise OSError("the device service is not configured")
        data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
        request = urllib.request.Request(base_url.rstrip("/") + path, method=method, data=data)
        forward_request_id(request)
        request.add_header("Content-Type", "application/json")
        request.add_header("X-Internal-Token", token)
        try:
            with opener.open(request, timeout=timeout) as response:
                status, raw = response.status, response.read(limit + 1)
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read(10_000)
        if len(raw) > limit:
            raise OSError("device service response too large")
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, None

    return call


def unavailable() -> AccountError:
    return AccountError("DEVICES_UNAVAILABLE", "The device service isn't answering. Nothing is lost; try again in a minute.", 503)


def read_rows(text: str) -> list[str]:
    """The rows of an uploaded file, all from our own sample."""
    if len(text.encode("utf-8", "replace")) > MAX_BYTES:
        raise AccountError("TOO_LARGE", "The file is larger than 2 MB.", 413)

    def invalid(detail: str) -> AccountError:
        return AccountError("ROWS_INVALID", detail, 422)

    column = bulk_samples.INPUT_COLUMN
    try:
        lines = [line for line in csv.reader(io.StringIO(text.removeprefix("\ufeff"), newline=""), strict=True) if line]
    except csv.Error:
        raise invalid("This isn't a valid CSV file.") from None
    if not lines or column not in lines[0]:
        raise invalid(f'The first line must have a column called "{column}".')
    if len(lines) == 1:
        raise invalid("The file has no rows.")
    if len(lines) - 1 > bulk_samples.MAX_ROWS:
        raise invalid(f"At most {bulk_samples.MAX_ROWS} rows in one file.")
    if lines[0] != [column] or any(len(line) != 1 or line[0] not in bulk_samples.known() for line in lines[1:]):
        raise AccountError("SAMPLE_DATA_ONLY", "For now a bulk run takes only rows from our sample file, without other columns.", 403)
    return [line[0] for line in lines[1:]]


def safe_cell(text: str) -> str:
    """Spreadsheets run a cell that starts like a formula. A quote in front makes it text."""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r")) else text


def results_csv(rows: list[str], answers: list[str | None]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow([bulk_samples.INPUT_COLUMN, "answer"])
    writer.writerows([row, safe_cell(answer or "")] for row, answer in zip(rows, answers, strict=True))
    return out.getvalue()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def terms_hash(run_id: str, model_sha256: str, prompts: list[str]) -> str:
    """The same text as `core/src/proof.rs` in ekido-devices."""
    head = ["ekido-bulk-terms/v1", run_id, model_sha256, str(MAX_TOKENS), str(PHONE_MILLI_PAISE_PER_ROW)]
    return _sha256("\n".join(head + [_sha256(p) for p in prompts]))


def verdict_hash(run_id: str, receipts: list[dict], answers: list[str]) -> str:
    """The same text as `core/src/proof.rs` in ekido-devices."""
    lines = [" ".join([r["device_id"], r["public_key"], r["piece_id"], str(r["time"]), r["nonce"], r["signature"], r["body_sha256"],
                       "accepted" if r["accepted"] else "rejected", str(r["milli_paise"])]) for r in receipts]
    return _sha256("\n".join(["ekido-bulk-verdict/v1", run_id, str(len(receipts)), *lines, *(_sha256(a) for a in answers)]))


def _iso(moment: datetime | None) -> str | None:
    return accounts._aware(moment).strftime("%Y-%m-%dT%H:%M:%SZ") if moment else None


def seconds_left(run: BulkRun, now: datetime) -> int | None:
    """From the speed so far. None until a twentieth is done, because before that it is a guess."""
    if run.status != RUNNING or run.running_since is None or run.rows_done * 20 < run.rows_total:
        return None
    spent = (now - accounts._aware(run.running_since)).total_seconds()
    return round(spent * (run.rows_total - run.rows_done) / run.rows_done) if spent >= 1 else None


def view(run: BulkRun, preview: list[dict]) -> dict[str, Any]:
    return {
        "run_id": run.id, "status": run.status, "model_id": run.model_id, "model_name": MODEL_NAME, "file_name": run.file_name,
        "rows_total": run.rows_total, "rows_done": run.rows_done, "rows_to_check": getattr(run, "rows_to_check", 0), "seconds_left": seconds_left(run, utcnow()),
        "price": {"rows_paise": run.price_paise, "gst_paise": run.gst_paise, "total_paise": run.price_paise + run.gst_paise, "charged": False},
        "preview": preview, "error": run.error,
        "created_at": _iso(run.created_at), "started_at": _iso(run.started_at), "finished_at": _iso(run.finished_at),
    }


def erase_bulk_runs(session: Session, org_id: str) -> None:
    session.execute(delete(BulkRun).where(BulkRun.org_id == org_id))


def build_bulk_router(engine: Engine, principal: Callable, devices: DevicesCall, model: SampleModel, coordinator: DevicesCall) -> APIRouter:
    router = APIRouter(prefix="/v1/orgs/{org_id}/bulk-runs", tags=["bulk runs"])
    switched_on = bool(model.sha256 and model.bytes and model.url)

    def db():
        with Session(engine) as session:
            yield session

    def member(org_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> Principal:
        if who.via != "session":
            raise AccountError("SIGN_IN_REQUIRED", "This needs a signed-in person, not an API key.", 403)
        accounts.require_role(session, who, org_id, *accounts.ROLES)
        return who

    def known_model(model_id: str) -> None:
        if not switched_on or model_id != MODEL_ID:
            raise AccountError("NOT_FOUND", "No such model.", 404)

    def own(session: Session, org_id: str, run_id: str) -> BulkRun:
        run = session.get(BulkRun, run_id)
        if run is None or run.org_id != org_id:
            raise AccountError("NOT_FOUND", "No such run.", 404)
        return run

    def ask(method: str, path: str, body: dict | None = None) -> Any:
        """A 404 can also mean a wrong token, so anything but 200 counts as unavailable, never as an answer about the run."""
        try:
            status, reply = devices(method, path, body)
        except OSError:
            log.warning("device service unreachable")
            raise unavailable() from None
        if status != 200 or not isinstance(reply, dict):
            log.warning("device service answered %s", status)
            raise unavailable()
        return reply

    def change(session: Session, run: BulkRun, before: tuple[str, ...], **values: Any) -> bool:
        """Only if the run is still in one of the `before` states, so two requests at once can't undo each other."""
        changed = session.execute(update(BulkRun).where(BulkRun.id == run.id, BulkRun.status.in_(before)).values(**values)).rowcount
        session.commit()
        session.refresh(run)
        return bool(changed)

    def settle(session: Session, run: BulkRun, seen: dict) -> None:
        """Takes over what the device service says. When a run ends, its answers are copied here once."""
        done, status = int(seen["rows_done"]), seen["status"]
        now = utcnow()
        values: dict[str, Any] = {"rows_done": max(done, run.rows_done)}
        if status == RUNNING:
            if done:
                values |= {"status": RUNNING, "running_since": run.running_since or now}
        elif status in (DONE, FAILED, CANCELLED):
            answers: list[str | None] = [None] * run.rows_total
            for item in ask("GET", f"/internal/runs/{run.id}/answers")["answers"]:
                answers[item["index"]] = item["answer"]
            if status == DONE and None in answers:
                raise unavailable()
            values |= {"status": status, "answers": answers, "error": seen.get("error"), "finished_at": now}
        change(session, run, ACTIVE, **values)
        # Only while someone looks, so it isn't stored: rows one device answered and another must repeat before they count.
        run.rows_to_check = int(seen.get("rows_to_check", 0)) if run.status == RUNNING else 0

    def refresh(session: Session, run: BulkRun) -> bool:
        """False if the device service couldn't be asked."""
        if run.status == QUOTED and accounts._aware(run.created_at) < utcnow() - timedelta(hours=QUOTE_HOURS):
            change(session, run, (QUOTED,), status=CANCELLED, error="This price was valid for 24 hours. Upload the file again.", finished_at=utcnow())
        if run.status in ACTIVE:
            try:
                settle(session, run, ask("GET", f"/internal/runs/{run.id}"))
            except AccountError:
                return False
        return True

    def hand_over(session: Session, run: BulkRun) -> None:
        """Gives a finished run's proof to the Coordinator, once. If that fails, the next look at the run tries again; the run itself is fine."""
        if run.status != DONE or run.proof_sent_at is not None:
            return
        try:
            proof = ask("GET", f"/internal/runs/{run.id}/proof")
            prompts = [bulk_samples.prompt(row) for row in run.rows]
            if (proof["terms_hash"], proof["verdict_hash"]) != (terms_hash(run.id, run.model_sha256, prompts), verdict_hash(run.id, proof["receipts"], run.answers)):
                log.error("the proof of run %s doesn't match what the customer got; it was not sent", run.id)
                return
            status, _ = coordinator("PUT", f"/bulk-proofs/{run.id}", {k: proof[k] for k in ("terms_hash", "verdict_hash", "milli_paise")})
        except (AccountError, OSError, KeyError, TypeError):
            log.warning("the proof of run %s could not be handed over yet", run.id)
            return
        if status == 200:
            change(session, run, (DONE,), proof_sent_at=utcnow())
        else:
            log.warning("the Coordinator answered %s to the proof of run %s", status, run.id)

    def preview(run: BulkRun) -> list[dict]:
        if not run.rows_done:
            return []
        if run.answers is not None:
            found = [(i, a) for i, a in enumerate(run.answers) if a is not None][:PREVIEW]
        else:
            try:
                found = [(item["index"], item["answer"]) for item in ask("GET", f"/internal/runs/{run.id}/answers?limit={PREVIEW}")["answers"]]
            except AccountError:
                return []
        return [{"row": i + 1, "input": run.rows[i], "answer": answer} for i, answer in found]

    @router.get("/models")
    def models(_: Principal = Depends(member)) -> dict[str, Any]:
        item = {"model_id": MODEL_ID, "name": MODEL_NAME, "input_column": bulk_samples.INPUT_COLUMN,
                "price_paise_per_1000_rows": PAISE_PER_1000_ROWS, "max_rows": bulk_samples.MAX_ROWS}
        return {"models": [item] if switched_on else []}

    @router.get("/sample.csv")
    def sample(model_id: str, _: Principal = Depends(member)) -> Response:
        known_model(model_id)
        return Response(bulk_samples.sample_csv(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="ekido-sample.csv"'})

    @router.post("", status_code=201)
    def upload(org_id: str, body: Upload, _: Principal = Depends(member), session: Session = Depends(db)) -> dict[str, Any]:
        known_model(body.model_id)
        rows = read_rows(body.csv)
        fresh = utcnow() - timedelta(hours=QUOTE_HOURS)
        waiting = session.scalar(select(func.count()).select_from(BulkRun).where(
            BulkRun.org_id == org_id, BulkRun.status.in_((QUOTED, *ACTIVE)), or_(BulkRun.status != QUOTED, BulkRun.created_at >= fresh)))
        if waiting >= MAX_OPEN_RUNS:
            raise AccountError("RATE_LIMITED", f"Your team has {MAX_OPEN_RUNS} open runs. Finish or cancel one first.", 429)
        name = "".join(c for c in body.file_name if c.isprintable()).strip()[:120] or "rows.csv"
        price = -(-len(rows) * PAISE_PER_1000_ROWS // 1000)
        run = BulkRun(org_id=org_id, model_id=MODEL_ID, file_name=name, status=QUOTED, rows_total=len(rows), rows_done=0,
                      price_paise=price, gst_paise=(price * GST_PERCENT + 50) // 100, rows=rows)
        session.add(run)
        session.commit()
        return view(run, [])

    @router.get("")
    def listed(org_id: str, _: Principal = Depends(member), session: Session = Depends(db)) -> dict[str, Any]:
        runs = list(session.scalars(select(BulkRun).options(defer(BulkRun.rows), defer(BulkRun.answers)).where(BulkRun.org_id == org_id)
                                    .order_by(BulkRun.created_at.desc(), BulkRun.id).limit(LISTED)))
        reachable = True
        for run in runs:
            if reachable or run.status == QUOTED:
                reachable = refresh(session, run) and reachable  # one failure is enough: don't wait for each run
        return {"runs": [view(run, []) for run in runs]}

    @router.get("/{run_id}")
    def one(org_id: str, run_id: str, _: Principal = Depends(member), session: Session = Depends(db)) -> dict[str, Any]:
        run = own(session, org_id, run_id)
        reachable = refresh(session, run)
        hand_over(session, run)
        return view(run, preview(run) if reachable else [])

    @router.get("/{run_id}/proof")
    def proof(org_id: str, run_id: str, _: Principal = Depends(member), session: Session = Depends(db)) -> dict[str, Any]:
        """Hashes, and where they are on the chain. `waiting` until the batch with this run is written."""
        run = own(session, org_id, run_id)
        refresh(session, run)
        if run.status != DONE:
            raise AccountError("NOT_READY", "A run has a proof when it is done.", 409)
        hand_over(session, run)
        if run.proof_sent_at is None:
            return {"status": "waiting"}
        try:
            status, found = coordinator("GET", f"/bulk-proofs/{run.id}", None)
        except OSError:
            raise AccountError("UNAVAILABLE", "Try again in a minute.", 503) from None
        if status != 200 or not isinstance(found, dict):
            raise AccountError("UNAVAILABLE", "Try again in a minute.", 503)
        if found["batch"]["status"] != "ANCHORED":
            return {"status": "waiting"}
        return {"status": "anchored", **{k: found[k] for k in ("record", "index", "tree_size", "path", "batch")}}

    @router.post("/{run_id}/start")
    def start(org_id: str, run_id: str, _: Principal = Depends(member), session: Session = Depends(db)) -> dict[str, Any]:
        run = own(session, org_id, run_id)
        refresh(session, run)
        if run.status == QUOTED:
            refuse_paused_team(session, org_id)
            refuse_if_paused(session, "bulk_runs")
            ask("POST", "/internal/runs", {"run_id": run.id, "label": LABEL, "model": model.model_dump(), "max_tokens": MAX_TOKENS,
                                           "prompts": [bulk_samples.prompt(row) for row in run.rows]})
            if not change(session, run, (QUOTED,), status=QUEUED, started_at=utcnow(), model_sha256=model.sha256) and run.status == CANCELLED:
                ask("POST", f"/internal/runs/{run.id}/cancel")  # cancelled while it was being started
        if run.status not in ACTIVE:
            raise AccountError("NOT_READY", "This run has already ended.", 409)
        return view(run, [])

    def stop(session: Session, run: BulkRun) -> None:
        if run.status == QUOTED and change(session, run, (QUOTED,), status=CANCELLED, finished_at=utcnow()):
            return
        if run.status in ACTIVE:
            settle(session, run, ask("POST", f"/internal/runs/{run.id}/cancel"))
            if run.status == CANCELLED:
                return
        raise AccountError("NOT_READY", "This run has already ended.", 409)

    router.stop_run = stop  # the admin area stops a run the same way

    @router.post("/{run_id}/cancel")
    def cancel(org_id: str, run_id: str, _: Principal = Depends(member), session: Session = Depends(db)) -> dict[str, Any]:
        run = own(session, org_id, run_id)
        stop(session, run)
        return view(run, preview(run))

    @router.get("/{run_id}/results.csv")
    def results(org_id: str, run_id: str, _: Principal = Depends(member), session: Session = Depends(db)) -> Response:
        run = own(session, org_id, run_id)
        refresh(session, run)
        if run.status != DONE:
            raise AccountError("NOT_READY", "The results are ready when the run is done.", 409)
        return Response(results_csv(run.rows, run.answers), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="ekido-results.csv"', "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    return router
