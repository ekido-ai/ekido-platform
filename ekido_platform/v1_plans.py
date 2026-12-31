"""Customer HTTP routes for plans and Razorpay subscriptions (`plans.py`).

- `GET /v1/config`: public read-only site config (`plans_visible`, default false).
- `GET /v1/plans`: public catalogue of plans and fixed per-job tier prices (flagged `prices_provisional` and `plans_visible`).
- `GET /v1/orgs/{org_id}/plan`: member+ view of the team's effective plan and subscription state.
- `POST /v1/orgs/{org_id}/plan/subscribe`: owner/admin starts a `starter` or `business` subscription.
- `POST /v1/orgs/{org_id}/plan/change`: owner/admin switches an active subscription to the other paid plan.
- `POST /v1/orgs/{org_id}/plan/cancel`: owner/admin cancels an active subscription at the end of the billing period.

When subscriptions are not configured on the server (`plans` is None and no test-mode payment rail is set), write routes
fail closed with `503 PAYMENTS_UNAVAILABLE`. When a test-mode payment rail is configured without pre-created Razorpay plan
ids, plans are created lazily in test mode and stored in the database.
"""

from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from . import accounts
from .accounts import AccountError, Principal
from .payments import PaymentError
from .plans import PAID, PLANS, PRICES_PROVISIONAL, TIERS, PlansService, tier_price_paise
from .switches import is_switch_enabled


class PlanChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan: str = Field(min_length=1, max_length=16)


def _plan_view(plan_id: str) -> dict[str, Any]:
    plan = PLANS[plan_id]
    return {
        "id": plan.id,
        "name": plan.name,
        "monthly_price_paise": plan.monthly_price_paise,
        "monthly_total_paise": plan.monthly_total_paise,
        "jobs_included": plan.jobs_included,
        "jobs_scope": plan.jobs_scope,
        "requests_included": plan.requests_included,
        "requests_scope": plan.requests_scope,
        "tiers": list(plan.tiers),
        "seats": plan.seats,
        "priority": plan.priority,
    }


def build_plans_router(
    engine: Engine,
    principal: Callable,
    plans_service: Callable[[], PlansService | None],
    *,
    payment_rail: Callable[[], Any] = lambda: None,
    configured_plan_ids: dict[str, str] | None = None,
    admin_emails: list[str] | tuple[str, ...] = (),
) -> APIRouter:
    router = APIRouter(prefix="/v1")
    lazy_cache: dict[int, tuple[Any, PlansService]] = {}
    initial_ids = {k: v for k, v in (configured_plan_ids or {}).items() if v}

    def db():
        with Session(engine) as session:
            yield session

    def resolve_service() -> PlansService | None:
        service = plans_service()
        if service is not None:
            return service
        rail = payment_rail()
        if rail is None or getattr(rail.gateway, "test_mode", False) is not True:
            return None
        cached = lazy_cache.get(id(rail.gateway))
        if cached is not None and cached[0] is rail.gateway:
            return cached[1]
        service = PlansService(rail.gateway, initial_ids, allow_lazy_create=True)
        if rail.on_subscription_event is None:
            rail.on_subscription_event = service.sync_subscription
        lazy_cache.clear()
        lazy_cache[id(rail.gateway)] = (rail.gateway, service)
        return service

    allowed_admins = {accounts.normalise_email(e) for e in admin_emails if e.strip()}

    def refuse_if_hidden(session: Session, who: Principal) -> None:
        # While the plans page is hidden (placeholder prices), only people on the admin list may start or change a plan.
        if is_switch_enabled(session, "plans_visible"):
            return
        email = None
        if who.via == "session" and who.user_id:
            email = session.scalar(select(accounts.UserEmail.email).where(accounts.UserEmail.user_id == who.user_id))
        if email is None or accounts.normalise_email(email) not in allowed_admins:
            raise AccountError("PLANS_NOT_OPEN", "Plans aren't open yet. Nothing was charged.", 403)

    def require_service() -> PlansService:
        service = resolve_service()
        if service is None:
            raise AccountError("PAYMENTS_UNAVAILABLE", "Plans and subscriptions aren't configured on this server yet.", 503)
        return service

    @router.get("/config", tags=["config"])
    def public_config(session: Session = Depends(db)) -> dict[str, Any]:
        return {"plans_visible": is_switch_enabled(session, "plans_visible")}

    @router.get("/plans", tags=["billing"])
    def catalogue(session: Session = Depends(db)) -> dict[str, Any]:
        return {
            "currency": "INR",
            "prices_provisional": PRICES_PROVISIONAL,
            "plans_visible": is_switch_enabled(session, "plans_visible"),
            "plans": [_plan_view(pid) for pid in ("free", *PAID)],
            "job_tiers": [tier_price_paise(tier) for tier in TIERS],
        }

    @router.get("/orgs/{org_id}/plan", tags=["billing"])
    def status(org_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin", "member")
        service = resolve_service()
        if service is None:
            return {
                "plan": "free",
                "subscription_status": None,
                "period_end": None,
                "cancel_at_period_end": False,
                "prices_provisional": PRICES_PROVISIONAL,
            }
        return service.status(session, org_id)

    @router.post("/orgs/{org_id}/plan/subscribe", status_code=201, tags=["billing"])
    def subscribe(org_id: str, body: PlanChoice, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        refuse_if_hidden(session, who)
        service = require_service()
        try:
            return service.subscribe(session, org_id, body.plan)
        except PaymentError as exc:
            raise AccountError(exc.code, exc.detail, exc.status) from None

    @router.post("/orgs/{org_id}/plan/change", tags=["billing"])
    def change(org_id: str, body: PlanChoice, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        refuse_if_hidden(session, who)
        service = require_service()
        try:
            return service.change_plan(session, org_id, body.plan)
        except PaymentError as exc:
            raise AccountError(exc.code, exc.detail, exc.status) from None

    @router.post("/orgs/{org_id}/plan/cancel", tags=["billing"])
    def cancel(org_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
        service = require_service()
        try:
            return service.cancel(session, org_id)
        except PaymentError as exc:
            raise AccountError(exc.code, exc.detail, exc.status) from None

    return router
