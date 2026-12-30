"""One page for everything a person earns with: `/v1/me/devices` (ekido-internal #213, #215).

Two services know devices, and neither knows people. The device service knows a phone or PC that answers rows, by its Ed25519 key. The
Coordinator knows a computer that trains, by its wallet. Here a signed-in person says "this one is mine", and the device itself signs that
for this one account. So nobody can claim a device they don't hold, and a copied signature is no use to another account.

Nothing about the money is kept here. What a device earned, and the proof of it on the chain, is asked from the service that counted it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from ekido_core.signing import verify_document
from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from sqlalchemy import ForeignKey, String, UniqueConstraint, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from .accounts import AccountError, Principal
from .models import Base, Timestamped, utcnow

LINK_KIND = "ekido.device_link.v1"
LINK_PATH = "/v1/me/devices"
MAX_AGE_SECONDS = 300
MAX_DEVICES = 20
PIECES, TRAINING = "pieces", "training"
ONLINE_SECONDS = 180  # a waiting device asks for work at least every two minutes
INDIA = timezone(timedelta(hours=5, minutes=30))

Ask = Callable[..., tuple[int, Any]]


class UserDevice(Timestamped, Base):
    __tablename__ = "user_devices"
    __table_args__ = (UniqueConstraint("kind", "ref"),)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    kind: Mapped[str] = mapped_column(String(12))
    ref: Mapped[str] = mapped_column(String(64))  # the device service's id, or the wallet in lowercase


class Link(BaseModel):
    """Either a device's own signature (device_id, time, nonce, signature), or a wallet's (document, signature)."""

    model_config = ConfigDict(extra="forbid")
    signature: str = Field(min_length=1, max_length=200)
    device_id: uuid.UUID | None = None
    time: StrictInt | None = None
    nonce: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{32}$")
    document: dict[str, Any] | None = None


def signed_text(user_id: str, at: int, nonce: str) -> str:
    """The same text a device signs for every request (ekido-devices, core/src/signing.rs), with the account's id as the body."""
    return f"ekido-devices/v1\nPOST\n{LINK_PATH}\n{at}\n{nonce}\n{hashlib.sha256(user_id.encode()).hexdigest()}"


def _refused() -> AccountError:
    return AccountError("DEVICE_NOT_PROVEN", "This device didn't sign for your account. Try again from the app on that device.", 403)


def _signed_by(public_key: str, text: str, signature: str) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key, validate=True)).verify(base64.b64decode(signature, validate=True), text.encode())
        return True
    except (InvalidSignature, ValueError, binascii.Error):
        return False


def _down() -> AccountError:
    return AccountError("DEVICES_UNAVAILABLE", "The device service isn't answering. Try again in a minute.", 503)


def build_my_devices_router(engine: Engine, principal: Callable, devices: Ask, coordinator: Ask) -> APIRouter:
    router = APIRouter(prefix="/v1")

    def db():
        with Session(engine) as session:
            yield session

    def signed_in(who: Principal = Depends(principal)) -> Principal:
        if who.via != "session":
            raise AccountError("SIGN_IN_REQUIRED", "This needs a signed-in person, not an API key.", 403)
        return who

    def look_up(kind: str, ref: str) -> dict | None:
        """What the service that counts says about one device. None: it doesn't know it (any more)."""
        try:
            status, found = devices("GET", f"/internal/devices/{ref}") if kind == PIECES else coordinator("GET", f"/providers/{ref}/earnings")
        except OSError:
            raise _down() from None
        if status == 404:
            return None
        if status != 200 or not isinstance(found, dict):
            raise _down()
        return found

    def proven(body: Link, user_id: str) -> tuple[str, str]:
        now = time.time()
        if body.document is not None and body.device_id is None:
            doc = body.document
            wallet, at = doc.get("wallet"), doc.get("ts")
            if (set(doc) != {"kind", "user_id", "wallet", "ts"} or doc["kind"] != LINK_KIND or doc["user_id"] != user_id or type(at) is not int
                    or abs(now - at) > MAX_AGE_SECONDS or not isinstance(wallet, str) or not re.fullmatch(r"0x[0-9a-fA-F]{40}", wallet)
                    or not verify_document(doc, body.signature, wallet)):
                raise _refused()
            if look_up(TRAINING, wallet.lower()) is None:
                raise AccountError("DEVICE_UNKNOWN", "This computer hasn't joined Ekido yet. Start earning on it first.", 404)
            return TRAINING, wallet.lower()
        if body.document is not None or body.device_id is None or body.time is None or body.nonce is None:
            raise AccountError("INVALID_REQUEST", "Send device_id, time and nonce, or a signed document.", 422)
        found = look_up(PIECES, str(body.device_id))
        # The same answer for an unknown device and a wrong signature: an id can't be tried out here.
        if found is None or abs(now - body.time) > MAX_AGE_SECONDS or not _signed_by(found["public_key"], signed_text(user_id, body.time, body.nonce), body.signature):
            raise _refused()
        return PIECES, str(body.device_id)

    def view(row: UserDevice) -> tuple[dict[str, Any], bool]:
        shown = {"id": row.id, "kind": row.kind, "linked_at": _aware(row.created_at).isoformat(), "name": None, "platform": None, "state": "unknown",
                 "today_milli_paise": None, "total_milli_paise": None, "done": None, "proofs": []}
        try:
            found = look_up(row.kind, row.ref)
        except AccountError:
            return shown, False  # one service being down must not hide the other devices
        if found is None:
            return shown, False
        complete = found.get("complete", True)
        if row.kind == PIECES:
            earned = found["earned"]
            state = "blocked" if found["blocked"] else "online" if found["seconds_since_seen"] < ONLINE_SECONDS else "offline"
            return {**shown, "name": found["hardware"], "platform": found["platform"], "state": state, "today_milli_paise": earned["today"]["milli_paise"],
                    "total_milli_paise": earned["total"]["milli_paise"], "done": earned["total"]["rows"]}, complete
        today = datetime.now(INDIA).date()
        jobs = found["jobs"]
        return {**shown, "name": found["gpu_model"] or found["name"], "platform": "computer", "state": "online" if found["status"].lower() == "online" else "offline",
                "today_milli_paise": 1000 * sum(j["earned_paise"] for j in jobs if datetime.fromisoformat(j.get("settled_at") or j["at"]).astimezone(INDIA).date() == today),
                "total_milli_paise": 1000 * found["total_paise"], "done": len(jobs),
                "proofs": [{"job_id": j["job_id"], "earned_paise": j["earned_paise"], **j["proof"]} for j in jobs[:10]]}, complete

    @router.get("/me/devices")
    def my_devices(response: Response, who: Principal = Depends(signed_in), session: Session = Depends(db)) -> dict[str, Any]:
        rows = session.scalars(select(UserDevice).where(UserDevice.user_id == who.user_id).order_by(UserDevice.created_at)).all()
        session.expunge_all()
        session.close()  # the services are asked without holding a database connection
        answers = [view(row) for row in rows]
        shown = [device for device, _ in answers]
        known = [d for d in shown if d["total_milli_paise"] is not None]
        response.headers["Cache-Control"] = "no-store"
        return {"devices": shown, "today_milli_paise": sum(d["today_milli_paise"] for d in known), "total_milli_paise": sum(d["total_milli_paise"] for d in known),
                "complete": all(complete for _, complete in answers)}

    @router.post("/me/devices", status_code=201)
    def link(body: Link, who: Principal = Depends(signed_in), session: Session = Depends(db)) -> dict[str, Any]:
        """Doing it twice changes nothing. A device that belongs to another account moves: whoever holds it now has just proven it."""
        kind, ref = proven(body, who.user_id)
        row = session.scalar(select(UserDevice).where(UserDevice.kind == kind, UserDevice.ref == ref).with_for_update())
        if row is None or row.user_id != who.user_id:
            if session.scalar(select(func.count()).select_from(UserDevice).where(UserDevice.user_id == who.user_id)) >= MAX_DEVICES:
                raise AccountError("TOO_MANY_DEVICES", f"You have {MAX_DEVICES} devices here. Remove one first.", 409)
            if row is None:
                row = UserDevice(user_id=who.user_id, kind=kind, ref=ref)
                session.add(row)
            else:
                row.user_id = who.user_id
                row.created_at = utcnow()
            try:
                session.commit()
            except IntegrityError:  # the same device sent this twice at once
                session.rollback()
                raise AccountError("TRY_AGAIN", "Try that once more.", 409) from None
        device, _ = view(row)
        return device

    @router.delete("/me/devices/{link_id}", status_code=204)
    def unlink(link_id: str, who: Principal = Depends(signed_in), session: Session = Depends(db)) -> Response:
        """Takes it off this account only. The device goes on working and keeps what it earned."""
        row = session.get(UserDevice, link_id)
        if row is None or row.user_id != who.user_id:
            raise AccountError("NOT_FOUND", "No such device.", 404)
        session.delete(row)
        session.commit()
        return Response(status_code=204)

    return router


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def export_devices(session: Session, user_id: str, org_ids: list[str]) -> list[dict]:
    rows = session.scalars(select(UserDevice).where(UserDevice.user_id == user_id).order_by(UserDevice.created_at))
    return [{"kind": r.kind, "device": r.ref, "linked_at": _aware(r.created_at).isoformat()} for r in rows]
