"""Customer HTTP routes for plans and Razorpay subscriptions (`plans.py`).

- `GET /v1/plans`: public catalogue of plans and fixed per-job tier prices (flagged `prices_provisional`).
- `GET /v1/orgs/{org_id}/plan`: member+ view of the team's effective plan and subscription state.
- `POST /v1/orgs/{org_id}/plan/subscribe`: owner/admin starts a `starter` or `business` subscription.
- `POST /v1/orgs/{org_id}/plan/change`: owner/admin switches an active subscription to the other paid plan.
- `POST /v1/orgs/{org_id}/plan/cancel`: owner/admin cancels an active subscription at the end of the billing period.

When subscriptions are not configured on the server (`plans` is None), write routes fail closed with `503 PAYMENTS_UNAVAILABLE`.
"""

from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from . import accounts
from .accounts import AccountError, Principal
from .payments import PaymentError
from .plans import PAID, PLANS, PRICES_PROVISIONAL, TIERS, PlansService, tier_price_paise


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


def build_plans_router(engine: Engine, principal: Callable, plans_service: Callable[[], PlansService | None]) -> APIRouter:
    router = APIRouter(prefix="/v1")

    def db():
        with Session(engine) as session:
            yield session

    def require_service() -> PlansService:
        service = plans_service()
        if service is None:
            raise AccountError("PAYMENTS_UNAVAILABLE", "Plans and subscriptions aren't configured on this server yet.", 503)
        return service

    @router.get("/plans", tags=["billing"])
    def catalogue() -> dict[str, Any]:
        return {
            "currency": "INR",
            "prices_provisional": PRICES_PROVISIONAL,
            "plans": [_plan_view(pid) for pid in ("free", *PAID)],
            "job_tiers": [tier_price_paise(tier) for tier in TIERS],
        }

    @router.get("/orgs/{org_id}/plan", tags=["billing"])
    def status(org_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin", "member")
        service = plans_service()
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
        service = require_service()
        try:
            return service.subscribe(session, org_id, body.plan)
        except PaymentError as exc:
            raise AccountError(exc.code, exc.detail, exc.status) from None

    @router.post("/orgs/{org_id}/plan/change", tags=["billing"])
    def change(org_id: str, body: PlanChoice, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin")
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
