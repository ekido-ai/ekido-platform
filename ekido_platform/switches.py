"""Emergency switches: what the whole service stops taking on, and teams that are paused. Only the admin area changes them.

Nothing that was already paid for is stopped by a switch: a paid job still runs, is checked, and is settled or refunded.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, Session, mapped_column

from .accounts import AccountError, Org
from .models import Base, utcnow

SWITCHES = ("orders", "bulk_runs", "sign_ups", "model_answers")


class PausedPart(Base):
    """A part of the service that is paused. No row: it is running."""

    __tablename__ = "paused_parts"
    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    since: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def refuse_if_paused(session: Session, name: str) -> None:
    if session.get(PausedPart, name) is not None:
        raise AccountError("PAUSED", "Ekido has paused this for now. Nothing was started or charged. Please try again later.", 503)


def refuse_paused_team(session: Session, org_id: str) -> None:
    org = session.get(Org, org_id)
    if org is not None and org.paused_at is not None:
        raise AccountError("TEAM_PAUSED", "This team is paused. Write to Ekido to sort it out.", 403)
