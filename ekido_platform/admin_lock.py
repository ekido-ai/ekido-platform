"""The lock on the admin area. Being signed in with an email from ADMIN_EMAILS only shows the door; this opens it.

1. A passkey (WebAuthn) opens it: a key that stays on the person's own device and is used with a fingerprint, a face or the
   device's PIN. It works only on our own site, so a copy of the site gets nothing, and there is no password or code to steal.
2. The first passkey needs a setup code, which only someone with access to the server can make (admin_setup_code.py). So a stolen
   mailbox is not enough. Another passkey can also be added by using one that already works.
3. It stays open for a short time, only for the web session that opened it.
4. A change (a refund, a stop, a pause) needs the passkey again. What is signed names the exact request, so it can't be used for
   another one, or twice.

Nothing here works around a missing library or setting: without them the admin area stays shut.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import urlsplit

from sqlalchemy import DateTime, Integer, LargeBinary, String, delete, func, select, update
from sqlalchemy.orm import Mapped, Session, mapped_column

from .accounts import AccountError, _aware, _hash
from .models import Base, Timestamped, utcnow

OPEN_FOR = timedelta(hours=4)  # at most, then the passkey is asked for again
IDLE_FOR = timedelta(minutes=15)
CHALLENGE_TTL = timedelta(minutes=3)
CHALLENGES_PER_HOUR = 120  # for one person
SETUP_CODE_TTL = timedelta(minutes=15)
SETUP_TRIES = 5
MAX_PASSKEYS = 10
SETUP_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # nothing that is easy to mix up
REGISTER, OPEN, CONFIRM = "register", "open", "confirm"


class AdminPasskey(Timestamped, Base):
    __tablename__ = "admin_passkeys"
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    name: Mapped[str] = mapped_column(String(60))
    credential_id: Mapped[str] = mapped_column(String(1400), unique=True)  # base64url
    public_key: Mapped[bytes] = mapped_column(LargeBinary)
    sign_count: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    removed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AdminChallenge(Timestamped, Base):
    """One question for a passkey. Used once, by the web session it was made for, for the purpose it was made for."""

    __tablename__ = "admin_challenges"
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    session_hash: Mapped[str] = mapped_column(String(64))
    purpose: Mapped[str] = mapped_column(String(16))
    bound_to: Mapped[str] = mapped_column(String(64), default="")  # for a change: the hash of the exact request
    challenge: Mapped[str] = mapped_column(String(128))  # base64url
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AdminOpen(Timestamped, Base):
    """The admin area is open for this web session."""

    __tablename__ = "admin_opens"
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    session_hash: Mapped[str] = mapped_column(String(64), index=True)
    passkey_id: Mapped[str] = mapped_column(String(36))
    seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AdminSetupCode(Timestamped, Base):
    __tablename__ = "admin_setup_codes"
    email: Mapped[str] = mapped_column(String(320), index=True)
    code_hash: Mapped[str] = mapped_column(String(64))
    tries: Mapped[int] = mapped_column(Integer, default=0)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


@dataclass(frozen=True)
class Visitor:
    """A signed-in person whose email is on the admin list, and the web session they came with."""

    user_id: str
    email: str
    session_hash: str


def library():
    """The WebAuthn library, loaded only here: if it is missing the rest of the Platform still runs, and admin stays shut."""
    try:
        import webauthn
    except ImportError:
        raise AccountError("ADMIN_UNAVAILABLE", "The admin area isn't set up on this server.", 503) from None
    return webauthn


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _raw(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def request_hash(method: str, path: str, body: bytes) -> str:
    """Names one exact request. The body counts by its bytes: what was confirmed is what runs."""
    return hashlib.sha256(json.dumps([method.upper(), path, hashlib.sha256(body).hexdigest()]).encode()).hexdigest()


# ------------------------------------------------------------------ setup codes


def make_setup_code(session: Session, email: str, now: datetime | None = None) -> str:
    """A code for one new passkey. Only the server's own command calls this; no web route does. Older codes stop working."""
    now = now or utcnow()
    session.execute(update(AdminSetupCode).where(AdminSetupCode.email == email, AdminSetupCode.used_at.is_(None)).values(used_at=now))
    code = "-".join("".join(secrets.choice(SETUP_ALPHABET) for _ in range(5)) for _ in range(4))
    session.add(AdminSetupCode(email=email, code_hash=_hash(f"{email}:{code}"), expires_at=now + SETUP_CODE_TTL, created_at=now))
    session.commit()
    return code


def check_setup_code(session: Session, email: str, code: str, now: datetime | None = None) -> AdminSetupCode:
    """The code's row if it is right. Reserve a try before comparing, and keep it only for a mistake."""
    now = now or utcnow()
    wrong = AccountError("SETUP_CODE_WRONG", "This setup code is wrong or has expired. Make a new one on the server.", 403)
    row = session.scalar(select(AdminSetupCode).where(AdminSetupCode.email == email).order_by(AdminSetupCode.created_at.desc()).limit(1))
    if row is None or row.used_at is not None or _aware(row.expires_at) <= now:
        raise wrong
    counted = session.execute(update(AdminSetupCode).where(AdminSetupCode.id == row.id, AdminSetupCode.used_at.is_(None),
                                                          AdminSetupCode.tries < SETUP_TRIES).values(tries=AdminSetupCode.tries + 1))
    typed = "".join(c for c in (code or "").upper() if c.isalnum())
    typed = "-".join(typed[i:i + 5] for i in range(0, len(typed), 5))
    if counted.rowcount != 1 or not secrets.compare_digest(row.code_hash, _hash(f"{email}:{typed}")):
        session.commit()
        raise wrong
    session.rollback()
    return row


# ------------------------------------------------------------------ passkeys


def passkeys(session: Session, user_id: str) -> list[AdminPasskey]:
    return list(session.scalars(select(AdminPasskey).where(AdminPasskey.user_id == user_id, AdminPasskey.removed_at.is_(None)).order_by(AdminPasskey.created_at)))


class Lock:
    """`site_url` decides which site the passkeys belong to."""

    def __init__(self, site_url: str) -> None:
        parts = urlsplit(site_url)
        self.origin = f"{parts.scheme}://{parts.netloc}"
        self.rp_id = parts.hostname or ""

    def _ask(self, session: Session, who: Visitor, purpose: str, bound_to: str = "") -> AdminChallenge:
        now = utcnow()
        session.execute(delete(AdminChallenge).where(AdminChallenge.created_at < now - timedelta(days=1)))
        recent = session.scalar(select(func.count()).select_from(AdminChallenge).where(AdminChallenge.user_id == who.user_id, AdminChallenge.created_at > now - timedelta(hours=1)))
        if recent >= CHALLENGES_PER_HOUR:
            raise AccountError("RATE_LIMITED", "Too many tries. Wait an hour.", 429)
        row = AdminChallenge(user_id=who.user_id, session_hash=who.session_hash, purpose=purpose, bound_to=bound_to,
                             challenge=_b64(secrets.token_bytes(32)), expires_at=now + CHALLENGE_TTL, created_at=now)
        session.add(row)
        session.commit()
        return row

    def _use(self, session: Session, who: Visitor, challenge_id: str, purpose: str, bound_to: str = "") -> bytes:
        """The challenge, once. It is spent before the answer is checked, so a wrong answer can't be tried again."""
        now = utcnow()
        row = session.get(AdminChallenge, challenge_id)
        fits = (row is not None and row.used_at is None and _aware(row.expires_at) > now and row.user_id == who.user_id
                and row.session_hash == who.session_hash and row.purpose == purpose and secrets.compare_digest(row.bound_to, bound_to))
        if not fits:
            raise AccountError("PASSKEY_EXPIRED", "That took too long, or it was for something else. Try again.", 403)
        spent = session.execute(update(AdminChallenge).where(AdminChallenge.id == row.id, AdminChallenge.used_at.is_(None)).values(used_at=now)).rowcount
        session.commit()
        if spent != 1:
            raise AccountError("PASSKEY_EXPIRED", "That was already used. Try again.", 403)
        return _raw(row.challenge)

    # -------------------------------------------------------------- a new passkey

    def register_options(self, session: Session, who: Visitor) -> dict:
        webauthn = library()
        from webauthn.helpers.cose import COSEAlgorithmIdentifier
        from webauthn.helpers.structs import (AuthenticatorSelectionCriteria, PublicKeyCredentialDescriptor, ResidentKeyRequirement,
                                              UserVerificationRequirement)

        known = passkeys(session, who.user_id)
        if len(known) >= MAX_PASSKEYS:
            raise AccountError("TOO_MANY_PASSKEYS", f"You have {MAX_PASSKEYS} passkeys. Remove one first.", 409)
        row = self._ask(session, who, REGISTER)
        options = webauthn.generate_registration_options(
            rp_id=self.rp_id, rp_name="Ekido admin", user_id=uuid.UUID(who.user_id).bytes if len(who.user_id) == 36 else who.user_id.encode()[:64],
            # P-256, then RSA. The library's own list starts with P-384: Windows makes such a key, and then the laptop's security chip
            # can't sign with it ("TPM 2.0: Structure is wrong size", seen on live on 30 December).
            supported_pub_key_algs=[COSEAlgorithmIdentifier.ECDSA_SHA_256, COSEAlgorithmIdentifier.RSASSA_PKCS1_v1_5_SHA_256],
            user_name=who.email, challenge=_raw(row.challenge), exclude_credentials=[PublicKeyCredentialDescriptor(id=_raw(k.credential_id)) for k in known],
            authenticator_selection=AuthenticatorSelectionCriteria(resident_key=ResidentKeyRequirement.PREFERRED,
                                                                   user_verification=UserVerificationRequirement.REQUIRED))
        return {"challenge_id": row.id, "options": json.loads(webauthn.options_to_json(options))}

    def register(self, session: Session, who: Visitor, challenge_id: str, credential: dict, name: str) -> AdminPasskey:
        webauthn = library()
        challenge = self._use(session, who, challenge_id, REGISTER)
        try:
            found = webauthn.verify_registration_response(credential=credential, expected_challenge=challenge, expected_rp_id=self.rp_id,
                                                          expected_origin=self.origin, require_user_verification=True)
        except Exception as error:  # the library raises many kinds; each one means no
            raise AccountError("PASSKEY_REFUSED", "This passkey was not accepted.", 403) from error
        credential_id = _b64(found.credential_id)
        if session.scalar(select(AdminPasskey.id).where(AdminPasskey.credential_id == credential_id)) is not None:
            raise AccountError("PASSKEY_KNOWN", "This passkey was added before.", 409)
        shown = "".join(c for c in name if c.isprintable()).strip()[:60] or "Passkey"
        row = AdminPasskey(user_id=who.user_id, name=shown, credential_id=credential_id, public_key=found.credential_public_key, sign_count=found.sign_count)
        session.add(row)
        session.commit()
        return row

    # -------------------------------------------------------------- using one

    def ask_options(self, session: Session, who: Visitor, purpose: str, bound_to: str = "") -> dict:
        webauthn = library()
        from webauthn.helpers.structs import PublicKeyCredentialDescriptor, UserVerificationRequirement

        known = passkeys(session, who.user_id)
        if not known:
            raise AccountError("PASSKEY_NEEDED", "Add a passkey first.", 403)
        row = self._ask(session, who, purpose, bound_to)
        options = webauthn.generate_authentication_options(rp_id=self.rp_id, challenge=_raw(row.challenge),
                                                           allow_credentials=[PublicKeyCredentialDescriptor(id=_raw(k.credential_id)) for k in known],
                                                           user_verification=UserVerificationRequirement.REQUIRED)
        return {"challenge_id": row.id, "options": json.loads(webauthn.options_to_json(options))}

    def check(self, session: Session, who: Visitor, challenge_id: str, credential: dict, purpose: str, bound_to: str = "") -> AdminPasskey:
        webauthn = library()
        challenge = self._use(session, who, challenge_id, purpose, bound_to)
        refused = AccountError("PASSKEY_REFUSED", "This passkey was not accepted.", 403)
        named = credential.get("id") if isinstance(credential, dict) else None
        key = next((k for k in passkeys(session, who.user_id) if k.credential_id == named), None)
        if key is None:
            raise refused
        try:
            found = webauthn.verify_authentication_response(credential=credential, expected_challenge=challenge, expected_rp_id=self.rp_id,
                                                            expected_origin=self.origin, credential_public_key=key.public_key,
                                                            credential_current_sign_count=key.sign_count, require_user_verification=True)
        except Exception as error:
            raise refused from error
        key.sign_count, key.last_used_at = found.new_sign_count, utcnow()
        session.commit()
        return key

    # -------------------------------------------------------------- open and shut

    def open(self, session: Session, who: Visitor, key: AdminPasskey) -> datetime:
        now = utcnow()
        self.shut(session, who.session_hash)
        session.add(AdminOpen(user_id=who.user_id, session_hash=who.session_hash, passkey_id=key.id, seen_at=now, expires_at=now + OPEN_FOR, created_at=now))
        session.commit()
        return now + OPEN_FOR

    def shut(self, session: Session, session_hash: str) -> None:
        session.execute(update(AdminOpen).where(AdminOpen.session_hash == session_hash, AdminOpen.closed_at.is_(None)).values(closed_at=utcnow()))
        session.commit()

    def is_open(self, session: Session, who: Visitor, *, touch: bool = True) -> bool:
        now = utcnow()
        row = session.scalar(select(AdminOpen).where(AdminOpen.session_hash == who.session_hash, AdminOpen.user_id == who.user_id, AdminOpen.closed_at.is_(None))
                             .order_by(AdminOpen.created_at.desc()).limit(1))
        if row is None or _aware(row.expires_at) <= now or _aware(row.seen_at) + IDLE_FOR <= now:
            return False
        key = session.get(AdminPasskey, row.passkey_id)
        if key is None or key.removed_at is not None:  # removing a passkey shuts what it opened
            return False
        if touch and _aware(row.seen_at) + timedelta(seconds=30) < now:
            row.seen_at = now
            session.commit()
        return True

    def remove(self, session: Session, who: Visitor, passkey_id: str) -> AdminPasskey:
        known = passkeys(session, who.user_id)
        key = next((k for k in known if k.id == passkey_id), None)
        if key is None:
            raise AccountError("NOT_FOUND", "No such passkey.", 404)
        if len(known) == 1:
            raise AccountError("LAST_PASSKEY", "This is your only passkey. Add another one first.", 409)
        key.removed_at = utcnow()
        session.commit()
        return key
