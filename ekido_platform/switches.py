"""Emergency switches: what the whole service stops taking on, and teams that are paused. Only the admin area changes them.

Nothing that was already paid for is stopped by a switch: a paid job still runs, is checked, and is settled or refunded.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, String
from sqlalchemy.orm import Mapped, Session, mapped_column

from .accounts import AccountError, Org
from .models import Base, utcnow

SWITCHES = ("orders", "bulk_runs", "sign_ups", "model_answers")
SITE_SWITCHES = ("plans_visible",)


class PausedPart(Base):
    """A part of the service that is paused. No row: it is running."""

    __tablename__ = "paused_parts"
    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    since: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SiteSwitch(Base):
    """A site-wide switch that defaults to off until turned on in the admin area."""

    __tablename__ = "site_switches"
    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def is_switch_enabled(session: Session, name: str) -> bool:
    row = session.get(SiteSwitch, name)
    return bool(row.enabled) if row is not None else False


def set_switch(session: Session, name: str, enabled: bool) -> bool:
    """Persist a site-wide switch and return its previous value."""
    row = session.get(SiteSwitch, name)
    before = bool(row.enabled) if row is not None else False
    if row is None:
        session.add(SiteSwitch(name=name, enabled=enabled, updated_at=utcnow()))
    else:
        row.enabled, row.updated_at = enabled, utcnow()
    session.commit()
    return before


def refuse_if_paused(session: Session, name: str) -> None:
    if session.get(PausedPart, name) is not None:
        raise AccountError("PAUSED", "Ekido has paused this for now. Nothing was started or charged. Please try again later.", 503)


def refuse_paused_team(session: Session, org_id: str) -> None:
    org = session.get(Org, org_id)
    if org is not None and org.paused_at is not None:
        raise AccountError("TEAM_PAUSED", "This team is paused. Write to Ekido to sort it out.", 403)
