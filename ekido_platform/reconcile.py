"""Compares Razorpay's payments with our orders and ledger, and finishes late-payment refunds that were missed. A timer runs it every hour:

    python -m ekido_platform.reconcile [--days 7]

It prints the report as one line of JSON (order and payment ids only, nothing about the customer). It exits with 1 when something doesn't
match or Razorpay can't be reached, so the run counts as failed and the server's monitor reports it. Safe to run at any time and to repeat.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from sqlalchemy.orm import Session

from .main import Settings, create_engine_for
from .payments import PaymentError, RazorpayHttpGateway, RazorpayRail

SETTLING_SECONDS = 600  # a payment this new may still be waiting for its webhook, which is not a difference


def run(rail: RazorpayRail, engine, *, days: int, now: int | None = None) -> dict:
    now = int(time.time()) if now is None else now
    with Session(engine) as session:
        return rail.reconcile(session, from_ts=now - days * 86400, to_ts=now - SETTLING_SECONDS).as_dict()


def main(argv: list[str] | None = None, *, settings: Settings | None = None, gateway=None) -> int:
    parser = argparse.ArgumentParser(description="Compare Razorpay's payments with our orders and ledger.")
    parser.add_argument("--days", type=int, default=7, choices=range(1, 91), metavar="1-90", help="how many days back to look")
    days = parser.parse_args(argv).days
    settings = settings or Settings()
    if not (settings.razorpay_key_id and settings.razorpay_key_secret and settings.razorpay_webhook_secret):
        print(json.dumps({"ok": True, "skipped": "payments are not set up on this server"}))
        return 0
    engine = create_engine_for(settings.database_url, settings)
    try:
        gateway = gateway or RazorpayHttpGateway(settings.razorpay_key_id, settings.razorpay_key_secret)
        report = run(RazorpayRail(gateway, settings.razorpay_webhook_secret), engine, days=days)
    except PaymentError as exc:
        report = {"ok": False, "error": exc.code}
    finally:
        engine.dispose()
    print(json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
