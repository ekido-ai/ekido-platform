"""The first half of the customer journey (ticket C9): recipes, datasets, quotes and orders (contract tags recipes and billing).

1. `GET /v1/recipes` lists the ready-made recipes from `ekido_core.recipes`, with their columns and quality floor in plain words.
2. `POST /v1/orgs/{org_id}/datasets` takes rows the browser has already cleaned of personal details. It checks them against the
   recipe, writes one canonical `dataset.jsonl` (every row carries its `split`), and keeps it with its SHA-256. Only counts of
   what the browser removed are stored, never the values. The bytes go to the Coordinator only when a paid job starts.
3. `POST /v1/orgs/{org_id}/quotes` prices a stored dataset with `ekido_core.quotes.make_quote` and keeps the quote.
4. `POST /v1/quotes/{quote_id}/orders` makes the Razorpay order (test mode) the browser pays with Checkout.
5. `recipe_job` turns a paid quote and its dataset into the exact `llm-lora/v1` spec and quality policy, so a customer never
   sends a training spec: what runs is what the quote priced.

A team sees only its own datasets and quotes; anything else looks missing (404), not forbidden.
"""

from __future__ import annotations

import ipaddress
import io
import json
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime
from typing import Any, Callable

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, DateTime, ForeignKey, Integer, LargeBinary, String, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, Session, mapped_column

from ekido_core import distill_contract
from ekido_core.canonical import document_hash
from ekido_core.job_spec import LLM_BASES, MODEL_REVISIONS, spec_problems
from ekido_core.quotes import QuoteError, make_quote, verify_quote
from ekido_core.recipes import RECIPES, eval_set_hash, eval_version_document, quote_scoring, recipe

from . import accounts, data_lock
from .accounts import AccountError, Principal
from .models import Base, Timestamped, utcnow
from .switches import refuse_if_paused, refuse_paused_team
from .trusted_proxies import Networks, proxy_client

MAX_TRAIN_ROWS, MIN_TEST_ROWS, MAX_TEST_ROWS = 20_000, 20, 5_000
MIN_SEED_ROWS = 30
MAX_CELL_CHARS = 8_000
MAX_DATASET_BYTES = 20 * 1024 * 1024
PROBLEMS_SHOWN = 50


class Dataset(Timestamped, Base):
    """Cleaned rows for one recipe, as the exact bytes a provider trains on."""

    __tablename__ = "datasets"
    org_id: Mapped[str] = mapped_column(String(36), ForeignKey("orgs.id"), index=True)
    recipe_id: Mapped[str] = mapped_column(String(64))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    bytes: Mapped[int] = mapped_column(Integer)
    train_rows: Mapped[int] = mapped_column(Integer)
    test_rows: Mapped[int] = mapped_column(Integer)
    redactions: Mapped[dict] = mapped_column(JSON, default=dict)  # counts per kind, never values
    content: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    wrapped_key: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)


class Quote(Base):
    """A priced, hashed offer for one dataset. The terms hash is what gets paid for and later anchored."""

    __tablename__ = "quotes"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(36), ForeignKey("orgs.id"), index=True)
    dataset_id: Mapped[str] = mapped_column(String(36), ForeignKey("datasets.id"))
    terms_hash: Mapped[str] = mapped_column(String(64), unique=True)
    quote: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class NewDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe_id: str = Field(max_length=64)
    train: list[dict[str, str]] = Field(max_length=MAX_TRAIN_ROWS)
    test: list[dict[str, str]] = Field(max_length=MAX_TEST_ROWS)
    redactions: dict[str, int] = Field(default_factory=dict, max_length=32)


class NewQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(max_length=36)
    recipe_id: str | None = Field(default=None, max_length=64)  # the API contract's JobProposal sends it; it must match the dataset
    base_model: str = Field(default=LLM_BASES[0], max_length=100)
    hosting_requests_per_month: int = Field(default=0, ge=0, le=10_000_000)
    distill: bool = False  # ask for generated examples as well (the one quote then covers both steps)


# The API contract names models in short form (qwen2.5-1.5b-instruct); quotes and job specs use the full id.
SHORT_MODEL = {model: model.rsplit("/", 1)[-1].lower() for model in LLM_BASES}
FULL_MODEL = {short: model for model, short in SHORT_MODEL.items()}
SMALL_MODEL = LLM_BASES[0]


def full_model_id(name: str) -> str:
    """The full model id for a short or full name; unknown names pass through for make_quote to refuse."""
    return FULL_MODEL.get(name.lower(), name)


def base_models_for(recipe_id: str, large_models: frozenset[str]) -> list[str]:
    """The models a customer may choose for this recipe, short form. Bigger ones only where turned on."""
    return [SHORT_MODEL[m] for m in LLM_BASES if m == SMALL_MODEL or recipe_id in large_models]


def recipe_view(r, few_examples: frozenset[str] = frozenset(), large_models: frozenset[str] = frozenset()) -> dict[str, Any]:
    source, target = r.columns
    offered = r.recipe_id in few_examples
    view: dict[str, Any] = {"recipe_id": r.recipe_id, "title": r.title, "task": r.task, "columns": {"input": source, "answer": target},
                            "labels": list(r.labels), "metric": r.metric, "floor": r.floor, "quality_terms": r.plain_words(100).replace("100 ", ""),
                            "few_examples": offered, "base_models": base_models_for(r.recipe_id, large_models)}
    if offered:
        view["few_examples_limits"] = {"min_train_rows": MIN_SEED_ROWS, "max_train_rows": distill_contract.MAX_SEED_ROWS,
                                       "min_test_rows": MIN_TEST_ROWS}
    return view


# An estimate asks for no sign-in, so it is cheap and answers every caller the same: it prices two row counts, stores nothing and signs
# nothing. It names only what a customer is shown on a real quote's face; the fee split and the provider budget stay out.
ESTIMATE_FIELDS = ("currency", "training_paise", "gst_paise", "total_paise", "eta_minutes", "quality_terms", "refund_policy", "prices_provisional")
ESTIMATE_LIMIT, ESTIMATE_WINDOW = 60, 600  # requests per address per ten minutes


def bucket_of(address: str) -> str:
    """What the limit counts. An IPv6 address counts as its /64 (one customer or attacker usually owns the whole /64, so rotating through
    it must not give a fresh allowance each time); an IPv4 address, or anything that does not parse, counts as itself."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return address[:64]
    if ip.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def client_address(request: Request, proxies: Networks = ()) -> str:
    """The caller's limit bucket. Local Caddy appends the client address last."""
    peer = request.client.host if request.client else "unknown"
    if peer in ("127.0.0.1", "::1"):
        forwarded = request.headers.get("x-forwarded-for", "")
        last = forwarded.split(",")[-1].strip()
        if last:
            return bucket_of(last)
    elif proxies:
        peer = proxy_client(peer, request.headers.raw, proxies)
    return bucket_of(peer)


class EstimateLimiter:
    """At most `limit` estimates per bucket per `window` seconds, in this process. The table is bounded, and when it is full the
    bucket seen longest ago is dropped to make room: a new visitor is never refused because other addresses filled the table (a route
    that needs no sign-in must not be switched off for everyone by one person with many addresses)."""

    def __init__(self, limit: int = 60, window: int = 600, max_buckets: int = 10_000):
        self.limit, self.window, self.max_buckets = limit, window, max_buckets
        self.seen: OrderedDict[str, deque] = OrderedDict()
        self.lock = threading.Lock()

    def allow(self, bucket: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            times = self.seen.get(bucket)
            if times is None:
                while len(self.seen) >= self.max_buckets:
                    self.seen.popitem(last=False)
                times = self.seen[bucket] = deque()
            else:
                self.seen.move_to_end(bucket)
            while times and now - times[0] > self.window:
                times.popleft()
            if len(times) >= self.limit:
                return False
            times.append(now)
            return True


def estimate_view(recipe_id: str, train_rows: int, test_rows: int, distill: bool = False) -> dict[str, Any]:
    """What a quote would roughly cost for this many examples, for a visitor who has not signed in. Raises QuoteError for a bad count.
    With `distill`, the price includes the generated examples that a short training set is topped up with, as a real quote does."""
    quote = make_quote(recipe_id=recipe_id, base_model=LLM_BASES[0], train_rows=train_rows, test_rows=test_rows, dataset_sha256="0" * 64,
                       distill=distill)
    return {"recipe_id": recipe_id, "train_rows": train_rows, "test_rows": test_rows, "estimate": True, "distill": distill,
            "generated_rows": quote["plan"]["generated_rows"], **{field: quote[field] for field in ESTIMATE_FIELDS}}


def row_problems(recipe_id: str, train: list[dict], test: list[dict]) -> list[str]:
    """Every reason the rows don't fit the recipe, so the customer can fix them all at once."""
    r = recipe(recipe_id)
    columns = set(r.columns)
    problems: list[str] = []
    if not train:
        problems.append("train needs at least 1 row")
    if len(test) < MIN_TEST_ROWS:
        problems.append(f"test needs at least {MIN_TEST_ROWS} rows, so the quality check means something")
    for split, rows in (("train", train), ("test", test)):
        for index, row in enumerate(rows, start=1):
            if set(row) != columns:
                problems.append(f"{split} row {index}: needs exactly the columns {', '.join(r.columns)}")
                continue
            for column in r.columns:
                value = row[column].strip()
                if not value:
                    problems.append(f"{split} row {index}: {column} is empty")
                elif len(value) > MAX_CELL_CHARS:
                    problems.append(f"{split} row {index}: {column} is longer than {MAX_CELL_CHARS} characters")
            if r.labels and row[r.columns[1]].strip().lower() not in r.labels:
                problems.append(f"{split} row {index}: {r.columns[1]} must be one of {', '.join(r.labels)}")
    seen = {row[r.columns[0]].strip().casefold() for row in train if set(row) == columns}
    leaked = sum(1 for row in test if set(row) == columns and row[r.columns[0]].strip().casefold() in seen)
    if leaked:
        problems.append(f"{leaked} test rows also appear in train; the check must use examples the model never saw")
    return problems


def json_line(row: dict) -> str:
    """One row on one line. JSON may hold U+0085, U+2028 and U+2029 as they are, but `str.splitlines` breaks a line at them, and devices and
    checkers read these files with it. So they are written as escapes: the same text, and one line for every reader."""
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    for character in "\x85\u2028\u2029":
        line = line.replace(character, f"\\u{ord(character):04x}")
    return line


def dataset_bytes(recipe_id: str, train: list[dict], test: list[dict]) -> bytes:
    """One JSONL line per row with its split, keys sorted and values trimmed: the same rows always give the same bytes."""
    r = recipe(recipe_id)
    clean = lambda row: {column: row[column].strip() for column in r.columns}
    data = io.BytesIO()
    for split, rows in (("train", train), ("test", test)):
        for row in rows:
            data.write(json_line({"split": split, **clean(row)}).encode("utf-8"))
            data.write(b"\n")
    return data.getvalue() or b"\n"


def split_rows(content: bytes, split: str) -> list[dict]:
    rows = [json.loads(line) for line in content.decode("utf-8").split("\n") if line.strip()]
    return [row for row in rows if row.get("split") == split]


def recipe_job(quote: dict, dataset: Dataset, content: bytes) -> tuple[dict, dict]:
    """The llm-lora/v1 spec and quality policy for a paid quote: exactly the plan that was priced, never more."""
    if dataset.sha256 != quote["dataset_sha256"] or dataset.recipe_id != quote["recipe_id"]:
        raise AccountError("QUOTE_MISMATCH", "This quote is for different data.", 409)
    plan = quote["plan"]  # exactly what was priced
    if plan["generated_rows"]:
        raise AccountError("DISTILL_UNAVAILABLE", "Generated examples are not available yet; quote without them.", 422)
    r = recipe(quote["recipe_id"])
    steps = plan["total_logical_steps"]
    spec = {
        "schema_version": 1,
        "template": "llm-lora/v1",
        "recipe_id": r.recipe_id,
        "model": {"id": quote["base_model"], "revision": MODEL_REVISIONS[quote["base_model"]]},
        "dataset": {"sha256": dataset.sha256, "bytes": dataset.bytes, "train_rows": dataset.train_rows, "test_rows": dataset.test_rows},
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
        "max_seq_length": plan["max_seq_length"],
        "logical_batch_size": plan["logical_batch_size"],
        "total_logical_steps": steps,
        "checkpoint_every_steps": max(10, steps // 4),
        "seed": int(dataset.sha256[:8], 16) % 1_000_000,
        "optimizer": {"name": "adamw", "lr": 2e-4, "weight_decay": 0.0, "betas": [0.9, 0.999], "eps": 1e-8, "max_grad_norm": 1.0},
        "lr_schedule": {"name": "linear_warmup_linear_decay", "warmup_steps": min(10, max(1, steps // 10))},
    }
    problems = spec_problems(spec)
    if problems:
        raise AccountError("SPEC_INVALID", "The training job could not be built: " + "; ".join(problems), 500)
    policy = {
        "schema_version": 1,
        "metric": "accuracy",
        "min_absolute": r.floor,
        "non_inferiority_margin": 0.02,
        "confidence": 0.95,
        "bootstrap_resamples": 2000,
        "eval_set_hash": eval_set_hash(r.recipe_id, split_rows(content, "test")),
        # Which scoring rule judged it: the recipe's own definition, hashed.
        # The rule the quote promised: a quote made before the fact check existed keeps its old hash and its old rule (ekido-core#150).
        "eval_version_hash": document_hash(eval_version_document(r.recipe_id, quote_scoring(quote))),
    }
    return spec, policy


def build_datasets_router(engine: Engine, principal: Callable, payment_rail: Callable[[], Any] = lambda: None,
                          razorpay_key_id: Callable[[], str] = lambda: "", proxies: Networks = (), *, few_examples: frozenset[str] = frozenset(), wrapper: data_lock.IdentityWrapper | None,
                          large_models: frozenset[str] = frozenset()) -> APIRouter:
    router = APIRouter(prefix="/v1")

    def db():
        with Session(engine) as session:
            yield session

    @router.get("/recipes", tags=["recipes"])
    def recipes() -> list[dict[str, Any]]:
        return [recipe_view(r, few_examples, large_models) for r in RECIPES.values()]

    @router.get("/recipes/{recipe_id}", tags=["recipes"])
    def one_recipe(recipe_id: str) -> dict[str, Any]:
        if recipe_id not in RECIPES:
            raise AccountError("NOT_FOUND", "No such recipe.", 404)
        return recipe_view(RECIPES[recipe_id], few_examples, large_models)

    estimate_limiter = EstimateLimiter(ESTIMATE_LIMIT, ESTIMATE_WINDOW)

    @router.get("/recipes/{recipe_id}/estimate", tags=["recipes"])
    def recipe_estimate(recipe_id: str, request: Request, train_rows: int = Query(ge=1, le=MAX_TRAIN_ROWS),
                        test_rows: int = Query(ge=MIN_TEST_ROWS, le=MAX_TEST_ROWS), distill: bool = False) -> dict[str, Any]:
        """A rough price and the quality terms for a recipe, before anyone signs in. Not a quote: nothing is stored, signed or reserved,
        and the real price is the quote made after the examples are uploaded."""
        if recipe_id not in RECIPES:
            raise AccountError("NOT_FOUND", "No such recipe.", 404)
        if not estimate_limiter.allow(client_address(request, proxies)):
            raise AccountError("RATE_LIMITED", "Too many price estimates. Try again in a few minutes.", 429)
        try:
            return estimate_view(recipe_id, train_rows, test_rows, distill)
        except QuoteError as exc:
            raise AccountError("ESTIMATE_REFUSED", str(exc), 422) from None

    @router.post("/orgs/{org_id}/datasets", status_code=201, tags=["recipes"])
    def new_dataset(org_id: str, body: NewDataset, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin", "member")
        session.close()
        if body.recipe_id not in RECIPES:
            raise AccountError("NOT_FOUND", "No such recipe.", 404)
        problems = row_problems(body.recipe_id, body.train, body.test)
        if problems:
            shown = problems[:PROBLEMS_SHOWN]
            more = f" (and {len(problems) - len(shown)} more)" if len(problems) > len(shown) else ""
            raise AccountError("ROWS_INVALID", f"{len(problems)} problems with these rows{more}: " + "; ".join(shown), 422)
        content = dataset_bytes(body.recipe_id, body.train, body.test)
        if len(content) > MAX_DATASET_BYTES:
            raise AccountError("TOO_LARGE", "These rows are larger than 20 MB; use fewer or shorter examples.", 413)
        redactions = {kind[:32]: count for kind, count in body.redactions.items() if 0 <= count <= 10_000_000}
        dataset = Dataset(org_id=org_id, recipe_id=body.recipe_id, train_rows=len(body.train), test_rows=len(body.test), redactions=redactions)
        data_lock.store_dataset(dataset, content, wrapper)
        session.add(dataset)
        session.commit()
        return {"dataset_id": dataset.id, "recipe_id": dataset.recipe_id, "sha256": dataset.sha256, "bytes": dataset.bytes,
                "train_rows": dataset.train_rows, "test_rows": dataset.test_rows, "redactions": dataset.redactions}

    @router.post("/orgs/{org_id}/quotes", status_code=201, tags=["billing"])
    def new_quote(org_id: str, body: NewQuote, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        accounts.require_role(session, who, org_id, "owner", "admin", "member")
        refuse_paused_team(session, org_id)
        dataset = session.get(Dataset, body.dataset_id)
        if dataset is None or dataset.org_id != org_id:
            raise AccountError("NOT_FOUND", "No such dataset.", 404)
        if body.recipe_id is not None and body.recipe_id != dataset.recipe_id:
            raise AccountError("RECIPE_MISMATCH", "This dataset was uploaded for another task.", 422)
        base_model = full_model_id(body.base_model)
        if base_model in LLM_BASES and base_model != SMALL_MODEL and dataset.recipe_id not in large_models:
            raise AccountError("MODEL_UNAVAILABLE", "The bigger model isn't offered for this task yet.", 409)
        if body.distill:  # refused here, before anyone pays for something that cannot start
            if dataset.recipe_id not in few_examples:
                raise AccountError("FEW_EXAMPLES_UNAVAILABLE", "Ekido can't write more examples for this task yet.", 409)
            if dataset.train_rows < MIN_SEED_ROWS:
                raise AccountError("TOO_FEW_SEEDS", f"Ekido writes more examples from at least {MIN_SEED_ROWS} training rows. "
                                   "Add more examples to ask for them.", 422)
            if dataset.train_rows > distill_contract.MAX_SEED_ROWS:
                raise AccountError("TOO_MANY_SEEDS", f"Ekido writes more examples from at most {distill_contract.MAX_SEED_ROWS} training rows. "
                                   "With this many, train on your own rows.", 422)
        try:
            quote = make_quote(recipe_id=dataset.recipe_id, base_model=base_model, train_rows=dataset.train_rows, test_rows=dataset.test_rows,
                               dataset_sha256=dataset.sha256, distill=body.distill, hosting_requests_per_month=body.hosting_requests_per_month)
        except QuoteError as exc:
            raise AccountError("QUOTE_REFUSED", str(exc), 422) from None
        # The terms hash is unique and a quote is stamped to the second, so asking twice for the same data in one second (a double click)
        # gives the same terms: return the quote that already exists instead of failing on the unique constraint.
        existing = session.scalar(select(Quote).where(Quote.terms_hash == quote["terms_hash"]))
        if existing is not None:
            if existing.org_id != org_id:
                raise AccountError("TRY_AGAIN", "Please ask for the quote again in a moment.", 409)  # never hand back another team's quote
            return {"quote_id": existing.id, "dataset_id": existing.dataset_id, **existing.quote}
        row = Quote(id=str(uuid.uuid4()), org_id=org_id, dataset_id=dataset.id, terms_hash=quote["terms_hash"], quote=quote)
        session.add(row)
        session.commit()
        return {"quote_id": row.id, "dataset_id": dataset.id, **quote}

    @router.post("/quotes/{quote_id}/orders", status_code=201, tags=["billing"])
    def new_order(quote_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        row = session.get(Quote, quote_id)
        if row is None:
            raise AccountError("NOT_FOUND", "No such quote.", 404)
        accounts.require_role(session, who, row.org_id, "owner", "admin")  # another team's quote looks missing
        refuse_paused_team(session, row.org_id)
        refuse_if_paused(session, "orders")
        try:
            verify_quote(row.quote)
        except QuoteError as exc:
            raise AccountError("QUOTE_EXPIRED", f"{exc}. Ask for a new quote.", 410) from None
        rail, key_id = payment_rail(), razorpay_key_id()
        if rail is None or not key_id:
            raise AccountError("PAYMENTS_UNAVAILABLE", "Payments aren't set up on this server yet.", 503)
        from .payments import PaymentError

        try:
            order = rail.create_order(session, org_id=row.org_id, quote_id=row.id, quote=row.quote)
        except PaymentError as exc:
            raise AccountError(exc.code, exc.detail, exc.status) from None
        return {"order_id": order.id, "gateway_order_id": order.gateway_order_id, "key_id": key_id,
                "amount_paise": order.amount_paise, "currency": order.currency, "status": order.status}

    @router.get("/orders/{order_id}", tags=["billing"])
    def order_status(order_id: str, who: Principal = Depends(principal), session: Session = Depends(db)) -> dict[str, Any]:
        """Polled by the browser after Checkout until Razorpay's webhook marks the order paid (HELD)."""
        from .payments import EXPIRED_QUOTE, PaymentOrder, expired_capture, expiry_detail

        order = session.get(PaymentOrder, order_id)
        if order is None:
            raise AccountError("NOT_FOUND", "No such order.", 404)
        accounts.require_role(session, who, order.org_id, "owner", "admin", "member")
        if expired_capture(session, order):
            return {"order_id": order.id, "status": order.status, "job_id": None, "error": EXPIRED_QUOTE, "detail": expiry_detail(order)}
        return {"order_id": order.id, "status": order.status, "job_id": order.job_id if order.job_id and not order.job_id.startswith("claim-") else None}

    return router
