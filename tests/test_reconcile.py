"""The hourly reconciliation run: what it prints, when it fails, and that one stuck refund doesn't hold up the rest."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from ekido_core.quotes import make_quote

from ekido_platform import reconcile
from ekido_platform.main import Settings
from ekido_platform.models import Base as Tables
from ekido_platform.payments import CREATED, HELD, REFUNDED, PaymentError, PaymentOrder, RazorpayRail

from tests.test_payments import BASE, ORG, SECRET, FakeGateway


class ReconcileRunTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.url = "sqlite:///" + os.path.join(folder.name, "platform.db").replace("\\", "/")
        self.engine = create_engine(self.url)
        self.addCleanup(self.engine.dispose)
        Tables.metadata.create_all(self.engine)
        self.gateway = FakeGateway()
        self.settings = Settings(_env_file=None, database_url=self.url, razorpay_key_id="rzp_test_x", razorpay_key_secret="s",
                                 razorpay_webhook_secret=SECRET)

    def payment(self, number, *, late):
        """An order whose payment Razorpay captured an hour ago, but whose webhook never reached us."""
        quote = make_quote(recipe_id="review-sentiment", base_model=BASE, train_rows=100 + number, test_rows=60,
                           dataset_sha256=f"{number:064x}", distill=False)
        hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
        with Session(self.engine) as session:
            order = RazorpayRail(self.gateway, SECRET).create_order(session, org_id=ORG, quote_id=f"q-{number}", quote=quote)
            if late:
                order.quote = {**order.quote, "expires_at": (hour_ago - timedelta(hours=1)).isoformat()}
            session.commit()
            order_id, gateway_order = order.id, order.gateway_order_id
        paid = self.gateway.pay(gateway_order)
        self.gateway.payments[paid].update(created_at=int(hour_ago.timestamp()), captured_at=int(hour_ago.timestamp()))
        return order_id, paid

    def go(self, *argv, settings=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = reconcile.main(list(argv), settings=settings or self.settings, gateway=self.gateway)
        return code, json.loads(out.getvalue())

    def status(self, order_id):
        with Session(self.engine) as session:
            return session.scalar(select(PaymentOrder.status).where(PaymentOrder.id == order_id))

    def test_a_missed_late_payment_is_refunded_once(self):
        order, _ = self.payment(1, late=True)
        self.assertEqual(self.go()[0], 0)
        self.assertEqual(self.status(order), REFUNDED)
        code, report = self.go()
        self.assertEqual((code, report["ok"], report["checked"]), (0, True, 1))
        self.assertEqual(self.gateway.calls.count("refund_payment"), 1)

    def test_one_stuck_refund_does_not_stop_the_next(self):
        stuck, paid = self.payment(1, late=True)
        self.gateway.payments[paid]["amount_refunded"] = 100  # partly refunded by hand: a person has to settle it
        fine, _ = self.payment(2, late=True)
        code, report = self.go()
        self.assertEqual(code, 1)
        self.assertEqual(report["refund_failed"], [stuck])
        self.assertEqual(self.status(fine), REFUNDED)

    def test_a_missed_payment_that_was_on_time_is_reported_not_changed(self):
        order, _ = self.payment(1, late=False)
        code, report = self.go()
        self.assertEqual((code, report["not_held"]), (1, [order]))
        self.assertEqual(self.status(order), CREATED)
        self.assertNotIn("refund_payment", self.gateway.calls)

    def test_an_unreachable_razorpay_fails_the_run(self):
        def down(**_):
            raise PaymentError("GATEWAY_UNREACHABLE", "Razorpay could not be reached", 502)

        self.gateway.list_payments = down
        self.assertEqual(self.go(), (1, {"ok": False, "error": "GATEWAY_UNREACHABLE"}))

    def test_a_payment_from_the_last_minutes_is_left_for_its_webhook(self):
        asked = {}
        self.gateway.list_payments = lambda **window: asked.update(window) or []
        now = 1_800_000_000
        reconcile.run(RazorpayRail(self.gateway, SECRET), self.engine, days=2, now=now)
        self.assertEqual(asked, {"from_ts": now - 2 * 86400, "to_ts": now - 600})

    def test_a_server_without_payments_has_nothing_to_do(self):
        code, report = self.go(settings=Settings(_env_file=None, database_url=self.url, razorpay_key_id="", razorpay_key_secret="",
                                                 razorpay_webhook_secret=""))
        self.assertEqual((code, report["ok"]), (0, True))
        self.assertIn("skipped", report)


if __name__ == "__main__":
    unittest.main()
