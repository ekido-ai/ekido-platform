"""The Platform API service: everything a customer touches. Runs on 127.0.0.1:8010 behind Caddy, which sends it
`/sepolia/v1/*` (the public contract in docs/api/v1.yaml). The Coordinator keeps training, devices and settlement;
this service calls it over localhost when it needs a job started or read.

    uvicorn ekido_platform.main:create_app --factory --host 127.0.0.1 --port 8010
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from .accounts import AccountError
from .data_lock import make_wrapper
from .models import Base
from .request_id import RequestApp
from .trusted_proxies import parse_proxies
from .v1_accounts import LogEmail, NoEmail, SesEmail, SmtpEmail, build_router, error

log = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    trusted_proxies: str = ""

    database_url: str = "sqlite://"
    pool_size: int = Field(default=5, gt=0)
    max_overflow: int = Field(default=10, ge=0)
    pool_timeout: float = Field(default=30, gt=0)
    pool_pre_ping: bool = True
    data_key_wrap: str = Field(default="", repr=False)
    kms_key_id: str = "alias/ekido-data"
    kms_region: str = "ap-south-1"
    local_wrap_identity: str = Field(default="", repr=False)
    # Where sign-in links point, and how they're sent: "none", "log" (development only), "ses" or "smtp".
    site_url: str = "http://localhost:3100"
    email_sender: str = "none"
    email_from: str = ""
    email_region: str = ""
    # EMAIL_SENDER=smtp: a STARTTLS server such as smtp.gmail.com:587. SMTP_PASSWORD comes from the environment only.
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    session_cookie_secure: bool = True
    cors_origins: list[str] = ["http://localhost:3100", "http://127.0.0.1:3100"]
    # The Coordinator, reached over localhost. Its operator token is only needed when the two run on different hosts.
    coordinator_url: str = "http://127.0.0.1:8003"
    coordinator_token: str = ""
    inference_allowed_engine_hosts: str = ""
    inference_models_root: str = ""
    inference_internal_token: str = ""
    inference_rate_per_minute: int = 60
    # The tasks for which Ekido may write more examples from a few (docs: distill-gen-v1.md in ekido-core), as recipe ids with commas.
    # Empty (default) switches it off: no quote can ask for it. A task belongs here only after it has passed our own test.
    few_examples_recipes: str = ""
    # The tasks for which customers may choose the 1.5B model, as recipe ids with commas. Empty (default): 0.5B only. Turn a task on only
    # when enough provider devices are set up to check 1.5B models (the coordinator's VERIFIER_PROVIDERS).
    large_model_recipes: str = ""
    # Operator-managed evidence and per-model manifests; empty disables savings reports.
    savings_evidence_root: str = ""
    assistant_engine_url: str = ""
    # Qwen3Guard's engine (loopback). Required: without it the assistant answers 503.
    assistant_guard_url: str = ""
    assistant_state_secret: str = ""
    # True: every team may use the assistant unless an operator switched that team off. False (default): only teams switched on.
    assistant_open_to_all: bool = False
    # Messages one person may send the assistant per window (seconds). The defaults are the product's limit; raise them only to
    # run the evaluation sets, which send more than 20 messages in ten minutes.
    assistant_rate_limit: int = Field(default=20, ge=1, le=100_000)
    assistant_rate_window: int = Field(default=600, ge=1, le=86_400)
    assistant_refusal_limit: int = Field(default=5, ge=1, le=100_000)  # refusals per person per hour before the assistant pauses
    # Emails allowed into the owner's admin area (ticket C26). Empty keeps it closed to everyone.
    admin_emails: list[str] = []
    # Sign-in emails one visitor (address) can ask for in ten minutes, whatever addresses they go to.
    sign_in_emails_per_visitor: int = Field(default=20, ge=1, le=100_000)
    # Deletion receipt checks one visitor (address) can make in ten minutes.
    deletion_status_checks_per_visitor: int = Field(default=20, ge=1, le=100_000)
    # Razorpay, test mode only (ticket C7). The key id is public; the secret and the webhook secret come from the environment
    # (AWS SSM on the servers) and are never in the repo. With any of the three empty, the webhook answers 503.
    razorpay_key_id: str = ""
    razorpay_key_secret: str = ""
    razorpay_webhook_secret: str = ""
    # The Razorpay plan ids for Starter and Business (created in the test-mode dashboard; ids are not secrets).
    razorpay_plan_starter: str = ""
    razorpay_plan_business: str = ""
    # Invoices (C8): who issues them, and whether they are still "TEST INVOICE: not a tax invoice" (until the company has a GSTIN).
    seller_name: str = "Ekido (test)"
    seller_gstin: str = ""
    invoice_test_mode: bool = True
    # Shared secret for the Coordinator-only routes under /internal (erasure tasks, settle and refund). Empty keeps them closed (404).
    internal_token: str = ""
    # Optional Valkey (or Redis) on this machine, for example redis://127.0.0.1:6379/0 (ticket #142). Empty: no cache. Never the
    # source of truth: if it is down, everything still works from Postgres.
    valkey_url: str = ""
    # Bulk runs on phones: the device service (ekido-devices) and the model file phones download. With the model empty, no model is listed.
    devices_url: str = "http://127.0.0.1:8030"
    devices_token: str = Field(default="", repr=False)
    bulk_model_sha256: str = ""
    bulk_model_bytes: int = 0
    bulk_model_url: str = ""


def create_engine_for(database_url: str, settings: Settings | None = None) -> Engine:
    if database_url in ("sqlite://", "sqlite:///:memory:"):
        return create_engine(database_url, poolclass=StaticPool, connect_args={"check_same_thread": False})
    settings = settings or Settings(_env_file=None)
    return create_engine(database_url, pool_size=settings.pool_size, max_overflow=settings.max_overflow,
                         pool_timeout=settings.pool_timeout, pool_pre_ping=settings.pool_pre_ping)


def create_app(settings: Settings | None = None, engine: Engine | None = None, *, assistant_transport=None) -> FastAPI:
    settings = settings or Settings()
    wrapper = make_wrapper(settings)
    proxies = parse_proxies(settings.trusted_proxies)
    engine = engine or create_engine_for(settings.database_url, settings)
    # SQLite (tests): create the tables. Postgres: the schema belongs to the migrations in apps/platform/alembic,
    # which the service unit runs before it starts.
    from . import admin_lock, switches  # noqa: F401  (tables, as below)
    from . import payments, plans, privacy, v1_admin, v1_assistant, v1_bulk_runs, v1_datasets, v1_distill, v1_invoices, v1_my_devices  # noqa: F401  (register their tables before create_all)

    if engine.dialect.name == "sqlite":
        Base.metadata.create_all(engine)

    app = RequestApp(title="Ekido Platform API", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"], allow_credentials=True)
    app.state.engine = engine
    app.state.settings = settings

    if settings.email_sender == "ses":
        sender = SesEmail(settings.email_from, region=settings.email_region or None)
    elif settings.email_sender == "smtp":
        sender = SmtpEmail(settings.smtp_host, settings.smtp_port, settings.smtp_user, settings.smtp_password, settings.email_from)
    else:
        sender = {"log": LogEmail}.get(settings.email_sender, NoEmail)()
    from .cache import Cache

    cache = app.state.cache = Cache.from_url(settings.valkey_url)
    from .v1_assistant import SharedRateLimit
    from .v1_datasets import client_address

    email_limiter = SharedRateLimit(cache, settings.sign_in_emails_per_visitor, 600)
    router, principal = build_router(engine, sender=sender, site_url=settings.site_url, allowed_origins=settings.cors_origins, cookie_secure=settings.session_cookie_secure, cache=cache,
                                     emails_allowed=lambda request: email_limiter.allow("email:" + client_address(request, proxies)))
    app.include_router(router)
    app.state.principal = principal

    from .v1_inference_authority import build_inference_authority
    app.include_router(build_inference_authority(engine, settings.inference_models_root,
                                                  settings.inference_internal_token, settings.inference_rate_per_minute,
                                                  settings.inference_allowed_engine_hosts))
    from .v1_savings import build_savings_router
    app.include_router(build_savings_router(engine, principal, settings.savings_evidence_root))
    from .v1_accounts import COOKIE
    from .v1_admin_lock import build_admin_lock

    lock_router, guard = build_admin_lock(engine, principal, settings.admin_emails, settings.site_url, sender.send_notice, COOKIE)
    app.include_router(lock_router)
    app.include_router(v1_admin.build_admin_router(engine, guard,
                                                   v1_admin.coordinator_client(settings.coordinator_url, settings.coordinator_token),
                                                   payment_rail=lambda: getattr(app.state, "payment_rail", None),
                                                   devices=lambda *a: app.state.devices_call(*a),
                                                   stop_run=lambda *a: app.state.stop_bulk_run(*a), forget_callers=cache.forget_callers))

    from .v1_assistant import SharedRefusalBreaker, build_assistant_router
    app.include_router(build_assistant_router(engine, principal, settings.assistant_engine_url,
        settings.assistant_state_secret, guard_url=settings.assistant_guard_url, transport=assistant_transport,
        open_to_all=settings.assistant_open_to_all,
        limiter=SharedRateLimit(cache, settings.assistant_rate_limit, settings.assistant_rate_window),
        breaker=SharedRefusalBreaker(cache, settings.assistant_refusal_limit)))

    from .payments import RazorpayHttpGateway, RazorpayRail
    from .v1_payments import build_payments_router
    rail = None
    if settings.razorpay_key_id and settings.razorpay_key_secret and settings.razorpay_webhook_secret:
        rail = RazorpayRail(RazorpayHttpGateway(settings.razorpay_key_id, settings.razorpay_key_secret), settings.razorpay_webhook_secret)
    if rail is not None:
        rail.cache = cache
    app.state.payment_rail = rail
    app.state.plans = None
    configured_plan_ids = {k: v for k, v in (("starter", settings.razorpay_plan_starter), ("business", settings.razorpay_plan_business)) if v}
    if rail is not None and settings.razorpay_plan_starter and settings.razorpay_plan_business:
        from .plans import PlansService

        app.state.plans = PlansService(rail.gateway, configured_plan_ids)
        rail.on_subscription_event = app.state.plans.sync_subscription
    elif rail is not None and getattr(rail.gateway, "test_mode", False):
        from .plans import PlansService

        lazy_plans = PlansService(rail.gateway, configured_plan_ids, allow_lazy_create=True)
        rail.on_subscription_event = lazy_plans.sync_subscription
    app.include_router(build_payments_router(engine, rail))
    from .v1_plans import build_plans_router

    app.include_router(build_plans_router(
        engine,
        principal,
        lambda: getattr(app.state, "plans", None),
        payment_rail=lambda: getattr(app.state, "payment_rail", None),
        configured_plan_ids=configured_plan_ids,
        admin_emails=settings.admin_emails,
    ))

    from .invoices import Party
    from .v1_invoices import build_invoices_router
    from .v1_internal import build_internal_router
    from .v1_privacy import build_privacy_router

    app.include_router(build_internal_router(engine, settings.internal_token, rail, wrapper=wrapper))
    from .v1_jobs import build_jobs_router, coordinator_poster

    app.state.coordinator_post = coordinator_poster(settings.coordinator_url, settings.coordinator_token)  # tests replace this
    app.include_router(build_jobs_router(engine, principal, lambda *a: app.state.coordinator_post(*a), wrapper=wrapper))
    from .v1_distill import build_distill_router

    # Ticket 154 (Platform half): few examples, generated rows, the customer approves before training.
    app.include_router(build_distill_router(engine, principal, lambda *a: app.state.coordinator_post(*a), lambda: getattr(app.state, "payment_rail", None), wrapper=wrapper))
    from .v1_customer_jobs import build_customer_jobs_router

    # Ticket C12: the customer's own jobs and models, allow-listed so no device identity ever reaches them.
    app.state.coordinator_get = v1_admin.coordinator_client(settings.coordinator_url, settings.coordinator_token)  # tests replace this
    app.include_router(build_customer_jobs_router(engine, principal, lambda: app.state.coordinator_get,
                                                  lambda: (settings.coordinator_url, settings.coordinator_token),
                                                  model_root=settings.inference_models_root, allowed_hosts=settings.inference_allowed_engine_hosts,
                                                  allowed_origins=settings.cors_origins, live_interval=lambda: getattr(app.state, "live_interval", 5.0)))
    from .v1_datasets import build_datasets_router

    # Ticket C9: recipes, datasets, quotes and orders. The rail and key id are read per request (tests set the rail).
    few_examples = frozenset(name.strip() for name in settings.few_examples_recipes.split(",") if name.strip())
    large_models = frozenset(name.strip() for name in settings.large_model_recipes.split(",") if name.strip())
    app.include_router(build_datasets_router(engine, principal, wrapper=wrapper, proxies=proxies, few_examples=few_examples, large_models=large_models, payment_rail=lambda: getattr(app.state, "payment_rail", None),
                                             razorpay_key_id=lambda: settings.razorpay_key_id if getattr(app.state, "payment_rail", None) else ""))

    app.state.devices_call = v1_bulk_runs.devices_client(settings.devices_url, settings.devices_token)  # tests replace this
    bulk_router = v1_bulk_runs.build_bulk_router(engine, principal, lambda *a: app.state.devices_call(*a), v1_bulk_runs.SampleModel(
        sha256=settings.bulk_model_sha256, bytes=settings.bulk_model_bytes, url=settings.bulk_model_url), lambda *a: app.state.coordinator_post(*a))
    app.state.stop_bulk_run = bulk_router.stop_run
    app.include_router(bulk_router)
    app.include_router(v1_my_devices.build_my_devices_router(engine, principal, lambda *a: app.state.devices_call(*a), lambda *a: app.state.coordinator_get(*a)))

    app.include_router(build_invoices_router(engine, principal, seller=Party(settings.seller_name, (), settings.seller_gstin or None), test_mode=settings.invoice_test_mode))

    def export_payments(session, user_id, org_ids):
        from sqlalchemy import select

        from sqlalchemy.orm import defer

        rows = session.scalars(select(payments.PaymentOrder).options(defer(payments.PaymentOrder.quote)).where(payments.PaymentOrder.org_id.in_(org_ids or [""])).order_by(payments.PaymentOrder.created_at))
        return [{"order_id": o.id, "team": o.org_id, "amount_paise": o.amount_paise, "currency": o.currency, "status": o.status, "terms_hash": o.terms_hash, "created_at": o.created_at.isoformat()} for o in rows]

    def export_plans(session, user_id, org_ids):
        from sqlalchemy import select

        rows = session.scalars(select(plans.TeamPlan).where(plans.TeamPlan.org_id.in_(org_ids or [""])))
        return [{"team": r.org_id, "plan": r.plan, "status": r.status, "period_end": r.period_end.isoformat() if r.period_end else None} for r in rows]

    def export_bulk_runs(session, user_id, org_ids):
        from sqlalchemy import select

        rows = session.scalars(select(v1_bulk_runs.BulkRun).where(v1_bulk_runs.BulkRun.org_id.in_(org_ids or [""])).order_by(v1_bulk_runs.BulkRun.created_at))
        return [{"run_id": r.id, "team": r.org_id, "file_name": r.file_name, "status": r.status, "rows": r.rows_total, "created_at": r.created_at.isoformat()} for r in rows]

    def erase_plans(session, org_id):
        """An erased team stops being billed: its subscription is cancelled at the end of the paid period, and its plan rows go.
        Payment orders and invoices stay (the law requires it) and hold no names or emails."""
        from sqlalchemy import delete, select

        row = session.scalar(select(plans.TeamPlan).where(plans.TeamPlan.org_id == org_id))
        active_rail = getattr(app.state, "payment_rail", None)
        if row is not None and row.status == plans.ACTIVE and row.subscription_id:
            if app.state.plans is not None:
                app.state.plans.gateway.cancel_subscription(row.subscription_id, at_cycle_end=True)
            elif active_rail is not None and getattr(active_rail.gateway, "test_mode", False):
                active_rail.gateway.cancel_subscription(row.subscription_id, at_cycle_end=True)
        session.execute(delete(plans.PlanUsage).where(plans.PlanUsage.org_id == org_id))
        session.execute(delete(plans.TeamPlan).where(plans.TeamPlan.org_id == org_id))

    deletion_status_limiter = SharedRateLimit(cache, settings.deletion_status_checks_per_visitor, 600)
    app.include_router(build_privacy_router(engine, principal, on_erased=cache.forget_callers, exporters={"payments": export_payments, "plans": export_plans, "bulk_runs": export_bulk_runs, "devices": v1_my_devices.export_devices}, org_erasers=[erase_plans, v1_distill.erase_distillations, v1_bulk_runs.erase_bulk_runs],
                                            job_checks=[privacy.refuse_while_jobs_run(lambda: app.state.coordinator_get)],
                                            status_allowed=lambda request: deletion_status_limiter.allow("deletion_status:" + client_address(request, proxies))))
    @app.exception_handler(AccountError)
    async def account_refused(_: Request, exc: AccountError):
        return error(exc)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "platform"}

    @app.get("/readyz")
    def readyz() -> Any:
        from fastapi.responses import JSONResponse

        try:
            with engine.connect() as connection:
                connection.execute(text("select 1"))
        except Exception:
            log.exception("database check failed")
            return JSONResponse({"ok": False, "checks": {"database": {"ok": False, "detail": "unreachable"}}}, status_code=503)
        return {"ok": True, "checks": {"database": {"ok": True, "detail": engine.dialect.name}}}

    return app
