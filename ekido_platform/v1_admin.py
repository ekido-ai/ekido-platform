"""The owner's admin area (ticket C26): teams, jobs, payments and provider identities, plus cancel, with every change
written to an audit log.

Only a signed-in person whose email is in ADMIN_EMAILS gets in, and only after using their passkey; a change needs the passkey
again, for that exact change (admin_lock.py). Everyone else, API keys included, gets 404, so the routes don't announce themselves. Jobs, providers and settlements live in the Coordinator: this service reads them
server-side (same host, or with COORDINATOR_TOKEN), so the operator token never reaches a browser. Provider identities
are visible only through these routes.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta
from typing import Any, Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict
from sqlalchemy import JSON, DateTime, String, func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from . import accounts
from .accounts import AccountError, ApiKey, Org, OrgMember, UserEmail, WebSession, _aware
from .admin_lock import Visitor
from .models import Base, utcnow
from .request_id import forward_request_id
from .switches import SWITCHES, PausedPart
from .v1_admin_lock import Guard, write_action

# (status, parsed JSON body); raises OSError when the Coordinator can't be reached.
CoordinatorCall = Callable[[str, str], tuple[int, Any]]


class AssistantSwitch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


class Pause(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    paused: bool


class PlansVisibility(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    visible: bool


class AdminAction(Base):
    """One change made from the admin area: who, when, what and on what."""

    __tablename__ = "admin_actions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    user_id: Mapped[str] = mapped_column(String(36))
    email: Mapped[str] = mapped_column(String(320))
    action: Mapped[str] = mapped_column(String(40))
    target: Mapped[str] = mapped_column(String(120))
    outcome: Mapped[str] = mapped_column(String(16))
    detail: Mapped[dict] = mapped_column(JSON, default=dict)


def coordinator_client(base_url: str, token: str, timeout: float = 10.0) -> CoordinatorCall:
    """Calls the Coordinator's operator API. No redirects are followed; responses are capped at 2 MB."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def call(method: str, path: str) -> tuple[int, Any]:
        request = urllib.request.Request(base_url.rstrip("/") + path, method=method, data=b"" if method == "POST" else None)
        forward_request_id(request)
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with opener.open(request, timeout=timeout) as response:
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


def build_admin_router(engine: Engine, guard: Guard, coordinator: CoordinatorCall, payment_rail: Callable[[], Any] = lambda: None, *,
                       devices: Callable, stop_run: Callable, forget_callers: Callable[[], None]) -> APIRouter:
    """`payment_rail` returns the Razorpay rail (or None when payments aren't configured); it's read per request."""
    router = APIRouter(prefix="/v1/admin")
    admin, change = guard.inside, guard.confirmed  # `change` for every route that changes something; a test checks that none is missed

    def db():
        with Session(engine) as session:
            yield session

    def read(path: str) -> Any:
        try:
            status, body = coordinator("GET", path)
        except OSError:
            raise AccountError("COORDINATOR_UNAVAILABLE", "The Coordinator didn't answer.", 503) from None
        if status == 404:
            raise AccountError("NOT_FOUND", "Not found.", 404)
        if status >= 400:
            raise AccountError("COORDINATOR_ERROR", f"The Coordinator refused ({status}).", 502)
        return body

    log = write_action

    @router.get("/orgs")
    def orgs(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        members = dict(session.execute(select(OrgMember.org_id, func.count()).group_by(OrgMember.org_id)).all())
        keys = dict(session.execute(select(ApiKey.org_id, func.count()).where(ApiKey.revoked_at.is_(None)).group_by(ApiKey.org_id)).all())
        return [{"org_id": o.id, "name": o.name, "members": members.get(o.id, 0), "active_keys": keys.get(o.id, 0), "paused": o.paused_at is not None,
                 "created_at": o.created_at.isoformat() if o.created_at else None}
                for o in session.scalars(select(Org).order_by(Org.created_at.desc()))]

    @router.get("/orgs/{org_id}")
    def org(org_id: str, who: Visitor = Depends(admin), session: Session = Depends(db)) -> dict[str, Any]:
        if session.get(Org, org_id) is None:
            raise AccountError("NOT_FOUND", "Not found.", 404)
        return {**accounts.org_view(session, org_id), "paused": session.get(Org, org_id).paused_at is not None, "api_keys": accounts.list_api_keys(session, org_id)}

    @router.get("/jobs")
    def jobs(who: Visitor = Depends(admin)) -> Any:
        return read("/jobs?limit=100")

    @router.get("/jobs/{job_id}")
    def job(job_id: str, who: Visitor = Depends(admin)) -> Any:
        quoted = urllib.parse.quote(job_id, safe="")
        return {"job": read(f"/jobs/{quoted}"), "checkpoints": read(f"/jobs/{quoted}/checkpoints")}

    @router.get("/providers")
    def providers(who: Visitor = Depends(admin)) -> Any:
        return read("/providers")

    @router.get("/payments")
    def payments(who: Visitor = Depends(admin)) -> Any:
        return read("/settlements")

    @router.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str, who: Visitor = Depends(change), session: Session = Depends(db)) -> Any:
        quoted = urllib.parse.quote(job_id, safe="")
        try:
            status, body = coordinator("POST", f"/jobs/{quoted}/cancel")
        except OSError:
            log(session, who, "job.cancel", job_id, "unreachable", {})
            raise AccountError("COORDINATOR_UNAVAILABLE", "The Coordinator didn't answer; nothing was cancelled.", 503) from None
        outcome = "done" if status < 400 else "refused"
        log(session, who, "job.cancel", job_id, outcome, {"status": status, "state": body.get("state") if isinstance(body, dict) else None})
        if status == 404:
            raise AccountError("NOT_FOUND", "No such job.", 404)
        if status >= 400:
            detail = body.get("detail") if isinstance(body, dict) else None
            raise AccountError("CANCEL_REFUSED", str(detail or f"The Coordinator refused ({status})."), 409)
        return body

    @router.get("/orders")
    def orders(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        """Paid and unpaid orders, newest first, with the team's name."""
        from .payments import PaymentOrder

        rows = session.execute(select(PaymentOrder.id, PaymentOrder.org_id, PaymentOrder.amount_paise, PaymentOrder.currency,
                                      PaymentOrder.status, PaymentOrder.job_id, PaymentOrder.created_at, Org.name)
                               .outerjoin(Org, Org.id == PaymentOrder.org_id).order_by(PaymentOrder.created_at.desc()).limit(200))
        return [{"order_id": o.id, "org_id": o.org_id, "team": o.name, "amount_paise": o.amount_paise, "currency": o.currency,
                 "status": o.status, "job_id": o.job_id, "created_at": o.created_at.isoformat() if o.created_at else None} for o in rows]

    @router.post("/orders/{order_id}/refund")
    def refund(order_id: str, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        """Refund a paid order in full (test mode: the rail refuses live keys). Only an order still held can be refunded;
        every attempt, refused or not, is written to the audit log."""
        from .payments import PaymentError, PaymentOrder

        rail = payment_rail()
        if rail is None:
            log(session, who, "order.refund", order_id, "unavailable", {})
            raise AccountError("PAYMENTS_UNAVAILABLE", "Payments aren't set up on this server, so nothing was refunded.", 503)
        if session.get(PaymentOrder, order_id) is None:
            raise AccountError("NOT_FOUND", "No such order.", 404)
        try:
            order = rail.refund(session, order_id, "refunded from the admin area")
        except PaymentError as exc:
            session.rollback()
            if exc.status >= 500:  # Razorpay unreachable or answered strangely: the order stays held, try again
                log(session, who, "order.refund", order_id, "unreachable", {"code": exc.code})
                raise AccountError("GATEWAY_UNAVAILABLE", "Razorpay didn't answer; nothing was refunded. Try again.", 503) from None
            log(session, who, "order.refund", order_id, "refused", {"code": exc.code})
            raise AccountError("REFUND_REFUSED", exc.detail, 409) from None
        except OSError:
            session.rollback()
            log(session, who, "order.refund", order_id, "unreachable", {})
            raise AccountError("GATEWAY_UNAVAILABLE", "Razorpay didn't answer; nothing was refunded. Try again.", 503) from None
        log(session, who, "order.refund", order_id, "done", {"amount_paise": order.amount_paise, "status": order.status})
        return {"order_id": order.id, "status": order.status, "amount_paise": order.amount_paise}

    @router.get("/assistant/teams")
    def assistant_teams(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        """Every team and whether the assistant is switched on for it (off by default)."""
        from .v1_assistant import AssistantTeam

        rows = session.execute(select(Org.id, Org.name, AssistantTeam.enabled).outerjoin(AssistantTeam, AssistantTeam.org_id == Org.id)
                               .order_by(Org.created_at.desc()).limit(500))
        return [{"org_id": o.id, "team": o.name, "enabled": bool(o.enabled)} for o in rows]

    @router.put("/assistant/teams/{org_id}")
    def assistant_switch(org_id: str, body: AssistantSwitch, who: Visitor = Depends(change),
                         session: Session = Depends(db)) -> dict[str, Any]:
        """Switch the assistant on or off for one team. Every change is written to the audit log."""
        from .v1_assistant import AssistantTeam

        if session.get(Org, org_id) is None:
            raise AccountError("NOT_FOUND", "No such team.", 404)
        row = session.get(AssistantTeam, org_id)
        before = bool(row.enabled) if row is not None else False
        if row is None:
            session.add(AssistantTeam(org_id=org_id, enabled=body.enabled, updated_at=utcnow()))
        else:
            row.enabled, row.updated_at = body.enabled, utcnow()
        session.commit()
        log(session, who, "assistant.switch", org_id, "done", {"from": before, "to": body.enabled})
        return {"org_id": org_id, "enabled": body.enabled}

    @router.get("/assistant/unsupported")
    def assistant_unsupported(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        """What people asked for that Ekido cannot train yet: the day and the kind of request and a count, never the text."""
        from .v1_assistant import AssistantUnsupported

        rows = session.scalars(select(AssistantUnsupported).order_by(AssistantUnsupported.day.desc(), AssistantUnsupported.kind).limit(200))
        return [{"day": r.day.isoformat(), "kind": r.kind, "count": r.count} for r in rows]

    def ask_devices(method: str, path: str, body: dict | None = None) -> Any:
        try:
            status, reply = devices(method, path, body)
        except OSError:
            raise AccountError("DEVICES_UNAVAILABLE", "The phone service didn't answer.", 503) from None
        if status >= 400:
            raise AccountError("DEVICES_UNAVAILABLE", f"The phone service refused ({status}).", 502)
        return reply

    @router.get("/overview")
    def overview(who: Visitor = Depends(admin), session: Session = Depends(db)) -> dict[str, Any]:
        """The numbers on the first screen, all from this service's own tables."""
        from .payments import PaymentOrder
        from .v1_bulk_runs import ACTIVE, BulkRun

        orders = {status: (count, int(paise or 0)) for status, count, paise in session.execute(
            select(PaymentOrder.status, func.count(), func.sum(PaymentOrder.amount_paise)).group_by(PaymentOrder.status))}
        refused = session.scalar(select(func.count()).select_from(AdminAction).where(AdminAction.outcome == "refused", AdminAction.at > utcnow() - timedelta(days=1)))
        return {"people": session.scalar(select(func.count()).select_from(UserEmail)), "teams": session.scalar(select(func.count()).select_from(Org)),
                "teams_paused": session.scalar(select(func.count()).select_from(Org).where(Org.paused_at.is_not(None))),
                "orders": {status: {"count": count, "amount_paise": paise} for status, (count, paise) in orders.items()},
                "bulk_runs_active": session.scalar(select(func.count()).select_from(BulkRun).where(BulkRun.status.in_(ACTIVE))),
                "paused": sorted(session.scalars(select(PausedPart.name))), "refused_today": refused}

    @router.put("/orgs/{org_id}/pause")
    def pause_team(org_id: str, body: Pause, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        """A paused team's API keys stop and it can start nothing new. What it already paid for still finishes."""
        org = session.get(Org, org_id)
        if org is None:
            raise AccountError("NOT_FOUND", "No such team.", 404)
        before, org.paused_at = org.paused_at is not None, (org.paused_at or utcnow()) if body.paused else None
        session.commit()
        forget_callers()
        log(session, who, "team.pause", org_id, "done", {"from": before, "to": body.paused})
        return {"org_id": org_id, "paused": body.paused}

    @router.delete("/orgs/{org_id}/api-keys/{key_id}")
    def revoke_key(org_id: str, key_id: str, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        key = session.get(ApiKey, key_id)
        if key is None or key.org_id != org_id:
            raise AccountError("NOT_FOUND", "No such key.", 404)
        key.revoked_at = key.revoked_at or utcnow()
        session.commit()
        forget_callers()
        log(session, who, "key.revoke", key_id, "done", {"team": org_id})
        return {"key_id": key_id, "revoked": True}

    @router.get("/people")
    def people(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        now = utcnow()
        live = {user: (count, last) for user, count, last in session.execute(
            select(WebSession.user_id, func.count(), func.max(WebSession.created_at)).where(WebSession.revoked_at.is_(None), WebSession.expires_at > now).group_by(WebSession.user_id))}
        teams: dict[str, list[str]] = {}
        for user, name in session.execute(select(OrgMember.user_id, Org.name).join(Org, Org.id == OrgMember.org_id).order_by(Org.created_at)):
            teams.setdefault(user, []).append(name)
        rows = session.scalars(select(UserEmail).order_by(UserEmail.created_at.desc()).limit(500))
        return [{"user_id": r.user_id, "email": r.email, "teams": teams.get(r.user_id, []), "sessions": live.get(r.user_id, (0, None))[0],
                 "last_sign_in": _aware(live[r.user_id][1]).isoformat() if r.user_id in live else None,
                 "joined_at": _aware(r.created_at).isoformat() if r.created_at else None} for r in rows]

    @router.post("/people/{user_id}/sign-out")
    def sign_out(user_id: str, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        """Ends every web session of one person, on every device. They can sign in again with their email."""
        if session.scalar(select(UserEmail.id).where(UserEmail.user_id == user_id)) is None:
            raise AccountError("NOT_FOUND", "No such person.", 404)
        ended = session.execute(update(WebSession).where(WebSession.user_id == user_id, WebSession.revoked_at.is_(None)).values(revoked_at=utcnow())).rowcount
        session.commit()
        forget_callers()
        log(session, who, "person.sign_out", user_id, "done", {"sessions": ended})
        return {"user_id": user_id, "sessions_ended": ended}

    @router.get("/switches")
    def switches(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        since = {p.name: _aware(p.since).isoformat() for p in session.scalars(select(PausedPart))}
        return [{"name": name, "paused": name in since, "since": since.get(name)} for name in SWITCHES]

    @router.put("/switches/{name}")
    def switch(name: str, body: Pause, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        if name not in SWITCHES:
            raise AccountError("NOT_FOUND", "No such switch.", 404)
        row = session.get(PausedPart, name)
        before = row is not None
        if body.paused and row is None:
            session.add(PausedPart(name=name))
        elif not body.paused and row is not None:
            session.delete(row)
        session.commit()
        log(session, who, "switch", name, "done", {"paused": {"from": before, "to": body.paused}})
        return {"name": name, "paused": body.paused}

    @router.get("/plans/visibility")
    def plans_visibility(who: Visitor = Depends(admin), session: Session = Depends(db)) -> dict[str, Any]:
        """Whether the /plans page is visible to customers (default off)."""
        from .switches import SiteSwitch

        row = session.get(SiteSwitch, "plans_visible")
        return {
            "visible": bool(row.enabled) if row is not None else False,
            "updated_at": _aware(row.updated_at).isoformat() if row is not None and row.updated_at else None,
        }

    @router.put("/plans/visibility")
    def set_plans_visibility(body: PlansVisibility, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        """Show or hide the /plans page for customers. Every change is written to the audit log."""
        from .switches import set_switch

        before = set_switch(session, "plans_visible", body.visible)
        log(session, who, "plans.visibility", "plans_visible", "done", {"from": before, "to": body.visible})
        return {"visible": body.visible}

    @router.get("/phones")
    def phones(who: Visitor = Depends(admin)) -> list[dict[str, Any]]:
        return ask_devices("GET", "/internal/devices")["devices"]

    @router.post("/phones/invites")
    def invite_phone(who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        """A code that lets one phone join. It is shown once and never written to the log."""
        made = ask_devices("POST", "/internal/invites")
        log(session, who, "phone.invite", "", "done", {"expires_in_hours": made["expires_in_hours"]})
        return {"invite": made["invite"], "expires_in_hours": made["expires_in_hours"]}

    @router.post("/phones/{device_id}/block")
    def block_phone(device_id: uuid.UUID, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        """For good: a blocked phone needs a new invite. What it held goes to other phones; what was accepted stays paid."""
        ask_devices("POST", f"/internal/devices/{device_id}/block")
        log(session, who, "phone.block", str(device_id), "done", {})
        return {"device_id": str(device_id), "blocked": True}

    @router.get("/bulk-runs")
    def bulk_runs(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        from .v1_bulk_runs import BulkRun

        rows = session.execute(select(BulkRun.id, BulkRun.org_id, BulkRun.status, BulkRun.rows_total, BulkRun.rows_done, BulkRun.price_paise, BulkRun.gst_paise,
                                      BulkRun.created_at, BulkRun.proof_sent_at, Org.name).outerjoin(Org, Org.id == BulkRun.org_id)
                               .order_by(BulkRun.created_at.desc()).limit(200))
        return [{"run_id": r.id, "org_id": r.org_id, "team": r.name, "status": r.status, "rows_total": r.rows_total, "rows_done": r.rows_done,
                 "amount_paise": r.price_paise + r.gst_paise, "has_proof": r.proof_sent_at is not None, "created_at": _aware(r.created_at).isoformat()} for r in rows]

    @router.post("/bulk-runs/{run_id}/stop")
    def stop_bulk_run(run_id: str, who: Visitor = Depends(change), session: Session = Depends(db)) -> dict[str, Any]:
        from .v1_bulk_runs import BulkRun

        run = session.get(BulkRun, run_id)
        if run is None:
            raise AccountError("NOT_FOUND", "No such run.", 404)
        try:
            stop_run(session, run)
        except AccountError as exc:
            log(session, who, "bulk_run.stop", run_id, "refused" if exc.status < 500 else "unreachable", {"code": exc.code})
            raise
        log(session, who, "bulk_run.stop", run_id, "done", {"rows_done": run.rows_done})
        return {"run_id": run_id, "status": run.status}

    @router.get("/audit")
    def audit(who: Visitor = Depends(admin), session: Session = Depends(db)) -> list[dict[str, Any]]:
        rows = session.scalars(select(AdminAction).order_by(AdminAction.at.desc()).limit(200))
        return [{"id": r.id, "at": r.at.isoformat(), "email": r.email, "action": r.action, "target": r.target,
                 "outcome": r.outcome, "detail": r.detail} for r in rows]

    return router
