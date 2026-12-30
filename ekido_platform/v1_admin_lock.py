"""The routes that open and shut the admin area, and the checks the admin routes use (admin_lock.py explains the rules).

- `guard.visitor`: signed in, by email session, with an email from ADMIN_EMAILS. Everyone else gets 404, API keys included.
- `guard.inside`: a visitor whose admin area is open. Every admin route that reads needs this.
- `guard.confirmed`: inside, and the passkey was used just now for exactly this request. Every admin route that changes something.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from . import accounts
from .accounts import AccountError, Principal, UserEmail, _aware
from .admin_lock import CONFIRM, OPEN, Lock, Visitor, check_setup_code, passkeys, request_hash
from .models import utcnow

log = logging.getLogger(__name__)
CONFIRM_HEADER = "x-ekido-confirm"
MAX_CONFIRM = 8_000
Notify = Callable[[str, str, str], None]  # (address, subject, text)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SetupStart(Strict):
    setup_code: str = Field(default="", max_length=60)


class Answer(Strict):
    challenge_id: str = Field(max_length=36)
    credential: dict


class NewPasskey(Answer):
    setup_code: str = Field(default="", max_length=60)
    name: str = Field(default="", max_length=60)


class Planned(Strict):
    """The request that is about to be made: its method, its path from /v1 on, and its body as text."""

    method: str = Field(pattern="^(POST|PUT|DELETE)$")
    path: str = Field(pattern=r"^/v1/admin/[A-Za-z0-9_./%-]{1,300}$")
    body: str = Field(default="", max_length=20_000)


@dataclass(frozen=True)
class Guard:
    visitor: Callable
    inside: Callable
    confirmed: Callable


def write_action(session: Session, who: Visitor, action: str, target: str, outcome: str, detail: dict) -> None:
    from .v1_admin import AdminAction

    session.add(AdminAction(id=str(uuid.uuid4()), at=utcnow(), user_id=who.user_id, email=who.email, action=action, target=target[:120], outcome=outcome, detail=detail))
    session.commit()


def build_admin_lock(engine: Engine, principal: Callable, admin_emails: list[str], site_url: str, notify: Notify, cookie: str) -> tuple[APIRouter, Guard]:
    router = APIRouter(prefix="/v1/admin/lock")
    lock = Lock(site_url)
    allowed = {accounts.normalise_email(e) for e in admin_emails if e.strip()}

    def db():
        with Session(engine) as session:
            yield session

    def visitor(request: Request, who: Principal = Depends(principal), session: Session = Depends(db)) -> Visitor:
        email = None
        if who.via == "session" and who.user_id:
            email = session.scalar(select(UserEmail.email).where(UserEmail.user_id == who.user_id))
        if not allowed or email is None or accounts.normalise_email(email) not in allowed:
            raise AccountError("NOT_FOUND", "Not found.", 404)
        # The session is read from the database here, not from the cache: a session that was just ended must not get in.
        token = request.cookies.get(cookie)
        if accounts.user_for_session(session, token) != who.user_id:
            raise AccountError("SIGN_IN_REQUIRED", "Sign in again.", 401)
        session.close()
        return Visitor(user_id=who.user_id, email=email, session_hash=accounts._hash(token))

    def inside(who: Visitor = Depends(visitor), session: Session = Depends(db)) -> Visitor:
        if not lock.is_open(session, who):
            raise AccountError("ADMIN_LOCKED", "Open the admin area with your passkey.", 403)
        session.close()
        return who

    async def raw_body(request: Request) -> bytes:
        return await request.body()

    def confirmed(request: Request, body: bytes = Depends(raw_body), who: Visitor = Depends(inside), session: Session = Depends(db)) -> Visitor:
        needed = AccountError("CONFIRM_NEEDED", "Confirm this with your passkey.", 403)
        header = request.headers.get(CONFIRM_HEADER, "")
        if not header or len(header) > MAX_CONFIRM:
            raise needed
        try:
            given = json.loads(header)
            challenge_id, credential = given["challenge_id"], given["credential"]
        except (ValueError, KeyError, TypeError):
            raise needed from None
        if not isinstance(challenge_id, str) or not isinstance(credential, dict):
            raise needed
        lock.check(session, who, challenge_id, credential, CONFIRM, request_hash(request.method, request.url.path, body))
        session.close()
        return who

    def tell(tasks: BackgroundTasks, who: Visitor, what: str) -> None:
        """An email to the same person. After the answer is sent, and never in its way."""
        def send() -> None:
            try:
                notify(who.email, "Ekido admin: " + what, f"{what}.\n\nTime: {utcnow():%d %b %Y, %H:%M} UTC\n\n"
                       "If this wasn't you, sign out everywhere and tell the team at once: someone may be in your mailbox.")
            except Exception as error:
                log.warning("admin notice not sent: %s", error.__class__.__name__)
        tasks.add_task(send)

    def shown(key: Any) -> dict[str, Any]:
        return {"id": key.id, "name": key.name, "created_at": _aware(key.created_at).isoformat(), "last_used_at": _aware(key.last_used_at).isoformat() if key.last_used_at else None}

    @router.get("")
    def state(who: Visitor = Depends(visitor), session: Session = Depends(db)) -> dict[str, Any]:
        """What the door looks like: `open`, `shut` (a passkey opens it) or `new` (no passkey yet)."""
        known = passkeys(session, who.user_id)
        is_open = bool(known) and lock.is_open(session, who, touch=False)
        return {"state": "open" if is_open else "shut" if known else "new", "email": who.email, "passkeys": [shown(k) for k in known] if is_open else []}

    def may_add(session: Session, who: Visitor, setup_code: str, tasks: BackgroundTasks) -> Any:
        """The setup code's row. Someone who is already inside confirms with a passkey instead, on /passkeys."""
        try:
            return check_setup_code(session, who.email, setup_code)
        except AccountError:
            write_action(session, who, "passkey.add", "", "refused", {"why": "setup code"})
            raise

    @router.post("/setup/options")
    def setup_options(body: SetupStart, tasks: BackgroundTasks, who: Visitor = Depends(visitor), session: Session = Depends(db)) -> dict[str, Any]:
        may_add(session, who, body.setup_code, tasks)
        return lock.register_options(session, who)

    @router.post("/setup")
    def setup(body: NewPasskey, tasks: BackgroundTasks, who: Visitor = Depends(visitor), session: Session = Depends(db)) -> dict[str, Any]:
        code = may_add(session, who, body.setup_code, tasks)
        key = lock.register(session, who, body.challenge_id, body.credential, body.name)
        code.used_at = utcnow()
        session.commit()
        write_action(session, who, "passkey.add", key.id, "done", {"name": key.name, "with": "setup code"})
        lock.open(session, who, key)
        tell(tasks, who, f"a passkey was added ({key.name})")
        return {"state": "open"}

    @router.post("/open/options")
    def open_options(who: Visitor = Depends(visitor), session: Session = Depends(db)) -> dict[str, Any]:
        return lock.ask_options(session, who, OPEN)

    @router.post("/open")
    def open_it(body: Answer, tasks: BackgroundTasks, who: Visitor = Depends(visitor), session: Session = Depends(db)) -> dict[str, Any]:
        try:
            key = lock.check(session, who, body.challenge_id, body.credential, OPEN)
        except AccountError:
            write_action(session, who, "admin.open", "", "refused", {})
            raise
        lock.open(session, who, key)
        write_action(session, who, "admin.open", key.id, "done", {"name": key.name})
        return {"state": "open"}

    @router.post("/shut")
    def shut(who: Visitor = Depends(visitor), session: Session = Depends(db)) -> dict[str, Any]:
        lock.shut(session, who.session_hash)
        return {"state": "shut"}

    @router.post("/confirm/options")
    def confirm_options(body: Planned, who: Visitor = Depends(inside), session: Session = Depends(db)) -> dict[str, Any]:
        return lock.ask_options(session, who, CONFIRM, request_hash(body.method, body.path, body.body.encode()))

    # One more passkey, for a second device: confirmed with one that works, so no setup code is needed.
    @router.post("/passkeys/options")
    def another_options(who: Visitor = Depends(confirmed), session: Session = Depends(db)) -> dict[str, Any]:
        return lock.register_options(session, who)

    @router.post("/passkeys")
    def another(body: NewPasskey, tasks: BackgroundTasks, who: Visitor = Depends(inside), session: Session = Depends(db)) -> dict[str, Any]:
        # Only a challenge from /passkeys/options or /setup/options fits, and both asked for proof before giving one.
        key = lock.register(session, who, body.challenge_id, body.credential, body.name)
        write_action(session, who, "passkey.add", key.id, "done", {"name": key.name, "with": "another passkey"})
        tell(tasks, who, f"a passkey was added ({key.name})")
        return shown(key)

    @router.delete("/passkeys/{passkey_id}")
    def remove(passkey_id: str, tasks: BackgroundTasks, who: Visitor = Depends(confirmed), session: Session = Depends(db)) -> dict[str, Any]:
        key = lock.remove(session, who, passkey_id)
        write_action(session, who, "passkey.remove", key.id, "done", {"name": key.name})
        tell(tasks, who, f"a passkey was removed ({key.name})")
        return {"removed": key.id}

    return router, Guard(visitor=visitor, inside=inside, confirmed=confirmed)
