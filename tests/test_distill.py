"""Ticket #154 (Platform half): generated examples, reviewed by the customer, then training. A fake Coordinator and a fake Razorpay."""

import hashlib
import json
import os
import re
import tempfile
import unittest
from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_core import distill_contract
from ekido_platform import v1_distill
from ekido_platform.accounts import JobOwner
from ekido_platform.main import Settings, create_app
from ekido_platform.payments import PaymentOrder
from ekido_platform.v1_datasets import Dataset, Quote, split_rows
from ekido_platform.v1_distill import Distillation, sweep_stuck_generations

TOKEN = "internal-token"
H = {"X-Internal-Token": TOKEN}
LABELS = ("complaint", "order", "question", "refund", "other")


class FakeRazorpay:
    def __init__(self):
        self.payments, self.refunds, self.refund_fails = {}, [], False

    def fetch_payment(self, payment_id):
        return dict(self.payments[payment_id])

    def refund_payment(self, payment_id, amount_paise, *, receipt):
        if self.refund_fails:
            from ekido_platform.payments import PaymentError

            raise PaymentError("GATEWAY_UNREACHABLE", "Razorpay could not be reached", 502)
        self.refunds.append((payment_id, amount_paise))
        self.payments[payment_id]["amount_refunded"] = amount_paise
        return {"id": f"rfnd_{len(self.refunds)}", "amount": amount_paise}


class FakeCoordinator:
    def __init__(self):
        self.calls, self.down, self.refuse = [], False, set()
        self.n = 0
        self.slow_start, self.cancel_status, self.state, self.start_status = False, 200, "ASSIGNED", 200

    def __call__(self, method, path, body):
        self.calls.append((method, path, body))
        if self.down:
            raise OSError("down")
        if path in self.refuse:
            return 422, {"detail": "no device can run this"}
        if method == "PUT" and path.startswith("/datasets/"):
            return 201, {"sha256": path.rsplit("/", 1)[-1]}
        if method == "POST" and path.endswith("/cancel"):
            if self.cancel_status is None:
                raise OSError("cancel timed out")
            return self.cancel_status, {}
        if method == "GET" and path.startswith("/jobs/"):
            if self.state is None:
                raise OSError("state unavailable")
            return 200, {"state": self.state}
        if method == "POST" and path.endswith("/activate"):
            if self.slow_start:
                raise TimeoutError("activation took too long")
            return self.start_status, ({"job_id": path.split("/")[2], "state": "ASSIGNED"} if self.start_status == 200 else {"detail": "not funded"})
        self.n += 1
        if path in ("/distillations", "/jobs"):
            return 201, {"job_id": f"{'gen' if path == '/distillations' else 'train'}-{self.n}"}
        return 200, {"state": "ASSIGNED"}

    def posted(self, path):
        return [c for c in self.calls if c[1] == path]


class FakeJobs:
    """Answers GET /jobs/<id> for the deletion check."""

    def __call__(self, method, path):
        return 404, None


def seeds(n=30):
    return [{"text": f"seed ticket number {i} parcel nahi aaya", "label": LABELS[i % 5]} for i in range(n)]


def held_out(n=20):
    return [{"text": f"held back test ticket {i} paisa wapas", "label": LABELS[i % 5]} for i in range(n)]


def generated(n=970, offset=0):
    return [{"text": f"generated ticket {offset + i} delivery late hai", "label": LABELS[i % 5]} for i in range(n)]


def jsonl(rows):
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"


class Base(unittest.TestCase):
    OFFERED = "ticket-sorter-hinglish, review-sentiment"
    LARGE = ""

    def setUp(self):
        tmp = tempfile.mkdtemp()
        self.app = create_app(Settings(database_url=f"sqlite:///{os.path.join(tmp, 'p.db')}", _env_file=None, email_sender="log", site_url="https://ekido.example",
                                       cors_origins=["https://ekido.example"], session_cookie_secure=False, internal_token=TOKEN, few_examples_recipes=self.OFFERED, large_model_recipes=self.LARGE,
                                       razorpay_key_id="rzp_test_abc", razorpay_key_secret="s", razorpay_webhook_secret="w"))
        self.engine = self.app.state.engine
        self.razorpay = FakeRazorpay()
        self.app.state.payment_rail.gateway = self.razorpay
        self.coordinator = FakeCoordinator()
        self.app.state.coordinator_post = self.coordinator
        self.app.state.coordinator_get = FakeJobs()
        self.clients = {}
        self.org = self.org_for("asha@example.com")

    def client(self, email):
        if email not in self.clients:
            c = TestClient(self.app)
            with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
                c.post("/v1/auth/email/start", json={"email": email})
            token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
            self.assertEqual(c.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)
            self.clients[email] = c
        return self.clients[email]

    def org_for(self, email, name="Asha Traders"):
        return self.client(email).post("/v1/orgs", json={"name": name}).json()["org_id"]

    def paid_order(self, org=None, distill=True, email="asha@example.com", n_seeds=30, variant=""):
        """A dataset of seeds and tests, a quote (with or without generated examples) and a paid (HELD) order for it."""
        org = org or self.org
        c = self.client(email)
        dataset = c.post(f"/v1/orgs/{org}/datasets", json={"recipe_id": "ticket-sorter-hinglish", "train": [{**s, "text": s["text"] + variant} for s in seeds(n_seeds)], "test": held_out()})
        self.assertEqual(dataset.status_code, 201, dataset.text)
        quote = c.post(f"/v1/orgs/{org}/quotes", json={"dataset_id": dataset.json()["dataset_id"], "distill": distill})
        self.assertEqual(quote.status_code, 201, quote.text)
        with Session(self.engine) as s:
            q = s.get(Quote, quote.json()["quote_id"])
            n = s.scalar(select(PaymentOrder.id).limit(1))
            pid = f"pay_{q.id[:8]}"
            order = PaymentOrder(org_id=org, quote_id=q.id, terms_hash=q.terms_hash, amount_paise=q.quote["total_paise"], currency="INR", gateway_order_id=f"order_{q.id[:8]}",
                                 gateway_payment_id=pid, status="HELD", quote=q.quote)
            s.add(order)
            s.commit()
            self.razorpay.payments[pid] = {"id": pid, "order_id": order.gateway_order_id, "amount": order.amount_paise, "currency": "INR", "amount_refunded": 0}
            return order.id, q.quote

    def start(self, order_id, org=None, email="asha@example.com"):
        return self.client(email).post(f"/v1/orgs/{org or self.org}/distillations", json={"order_id": order_id})

    def report(self, did, rows=None, passed=True, reasons=()):
        rows = generated() if rows is None else rows
        return self.client("asha@example.com").post(f"/internal/distillations/{did}/generated", headers=H,
                                                     json={"rows_jsonl": jsonl(rows), "passed": passed, "reasons": list(reasons)})

    def row(self, did):
        with Session(self.engine) as s:
            r = s.get(Distillation, did)
            s.expunge(r)
            return r

    def order_status(self, order_id):
        with Session(self.engine) as s:
            return s.get(PaymentOrder, order_id).status

    def in_review(self, **kw):
        order_id, quote = self.paid_order(**kw)
        did = self.start(order_id).json()["distillation_id"]
        self.assertEqual(self.report(did).status_code, 200)
        self.assertEqual(self.row(did).state, "REVIEW")
        return order_id, did, quote

    def url(self, did, tail=""):
        return f"/v1/orgs/{self.org}/distillations/{did}{tail}"


class Starting(Base):
    def test_a_paid_distillation_order_starts_the_generation_job_with_the_spec_the_plan_names(self):
        order_id, quote = self.paid_order()
        r = self.start(order_id)
        self.assertEqual((r.status_code, r.json()["state"]), (201, "GENERATING"))
        (method, path, body), = self.coordinator.posted("/distillations")
        spec = body["spec"]
        self.assertEqual(distill_contract.spec_problems(spec), [])  # exactly the published contract
        self.assertEqual((spec["template"], spec["recipe_id"], spec["seeds"]["rows"], spec["attempt"]), ("distill-gen/v1", "ticket-sorter-hinglish", 30, 0))
        self.assertGreaterEqual(spec["per_seed"] * spec["seeds"]["rows"], min(quote["plan"]["generated_rows"], 600))
        seeds = body["seeds_jsonl"].encode("utf-8")
        self.assertEqual((spec["seeds"]["sha256"], spec["seeds"]["bytes"]), (hashlib.sha256(seeds).hexdigest(), len(seeds)))
        self.assertEqual(len(spec["test_input_sha256"]), 20)
        self.assertNotIn("held back test ticket", json.dumps(body))  # only hashes of the test inputs leave, never the text
        self.assertEqual(body["distillation_id"], r.json()["distillation_id"])

    def test_one_quote_covers_both_steps(self):
        _, quote = self.paid_order()
        self.assertTrue(quote["distill"])
        self.assertGreater(quote["distillation_paise"], 0)
        self.assertGreater(quote["training_paise"], 0)
        self.assertGreaterEqual(quote["plan"]["generated_rows"], 600)  # 20 for each of the 30 seeds; core before v0.4.8 quotes 970

    def test_asking_for_the_same_quote_twice_in_one_second_returns_the_same_quote_and_never_another_teams(self):
        from unittest.mock import patch

        c = self.client("asha@example.com")
        dataset = c.post(f"/v1/orgs/{self.org}/datasets", json={"recipe_id": "ticket-sorter-hinglish", "train": seeds(), "test": held_out()}).json()["dataset_id"]
        first = c.post(f"/v1/orgs/{self.org}/quotes", json={"dataset_id": dataset, "distill": True})
        self.assertEqual(first.status_code, 201)
        fixed = {k: v for k, v in first.json().items() if k not in ("quote_id", "dataset_id")}
        with patch("ekido_platform.v1_datasets.make_quote", return_value=fixed):  # the same second: the same terms
            again = c.post(f"/v1/orgs/{self.org}/quotes", json={"dataset_id": dataset, "distill": True})
            self.assertEqual((again.status_code, again.json()["quote_id"]), (201, first.json()["quote_id"]))
            other = self.org_for("ravi@example.com", "Ravi")
            theirs = self.client("ravi@example.com").post(f"/v1/orgs/{other}/datasets", json={"recipe_id": "ticket-sorter-hinglish", "train": seeds(), "test": held_out()}).json()["dataset_id"]
            refused = self.client("ravi@example.com").post(f"/v1/orgs/{other}/quotes", json={"dataset_id": theirs, "distill": True})
            self.assertEqual((refused.status_code, refused.json()["error"]), (409, "TRY_AGAIN"))

    def test_a_second_start_for_the_same_order_is_refused(self):
        order_id, _ = self.paid_order()
        self.assertEqual(self.start(order_id).status_code, 201)
        again = self.start(order_id)
        self.assertEqual((again.status_code, again.json()["error"]), (409, "ALREADY_STARTED"))
        self.assertEqual(len(self.coordinator.posted("/distillations")), 1)

    def test_only_a_paid_order_whose_quote_asked_for_it_and_that_is_the_teams_own_can_start(self):
        plain, _ = self.paid_order(distill=False, variant=" a")
        self.assertEqual(self.start(plain).json()["error"], "NOT_A_DISTILLATION")
        order_id, _ = self.paid_order(variant=" b")
        with Session(self.engine) as s:
            s.get(PaymentOrder, order_id).status = "CREATED"
            s.commit()
        self.assertEqual((self.start(order_id).status_code, self.start(order_id).json()["error"]), (409, "NOT_PAID"))
        other = self.org_for("ravi@example.com", "Ravi")
        paid, _ = self.paid_order(variant=" c")
        self.assertEqual(self.start(paid, org=other, email="ravi@example.com").status_code, 404)  # his team, her order
        self.assertEqual(self.coordinator.calls, [])

    def test_lost_reply_reuses_the_same_generation(self):
        order_id, _ = self.paid_order()
        requests = []

        def lost_reply(method, path, body):
            requests.append(body)
            with Session(self.engine) as s:
                self.assertIsNotNone(s.get(Distillation, body["distillation_id"]))
            if len(requests) == 1:
                raise TimeoutError()
            return 200, {"job_id": "original"}

        self.app.state.coordinator_post = lost_reply
        self.assertEqual(self.start(order_id).status_code, 503)
        self.assertEqual((self.order_status(order_id), self.razorpay.refunds), ("HELD", []))
        retry = self.start(order_id)
        self.assertEqual(retry.status_code, 201)
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(self.row(retry.json()["distillation_id"]).generation_job_id, "original")

    def test_stale_generation_reports_change_nothing(self):
        order_id, did, _ = self.in_review()
        old = self.row(did).generation_job_id
        client = self.client("asha@example.com")
        self.assertEqual(client.post(self.url(did, "/regenerate")).status_code, 200)
        url = f"/internal/distillations/{did}/"
        body = {"rows_jsonl": jsonl(generated(3)), "passed": True}
        for route, data in [("generated", body), ("failed", {})]:
            answer = client.post(url + route, headers=H, json={**data, "generation_job_id": old})
            self.assertEqual((answer.status_code, answer.json()["error"]), (409, "STALE_GENERATION"))
            self.assertEqual((self.row(did).state, self.order_status(order_id)), ("GENERATING", "HELD"))
        body["generation_job_id"] = self.row(did).generation_job_id
        self.assertEqual(client.post(url + "generated", headers=H, json=body).status_code, 200)

    def test_a_final_no_from_the_coordinator_gives_the_money_back_at_once(self):
        order_id, quote = self.paid_order()
        self.coordinator.refuse.add("/distillations")
        r = self.start(order_id)
        self.assertEqual((r.status_code, r.json()["state"]), (201, "FAILED"))
        self.assertIn("no device can run this", r.json()["reason"])
        self.assertEqual((self.order_status(order_id), [amount for _, amount in self.razorpay.refunds]), ("REFUNDED", [quote["total_paise"]]))
        self.coordinator.refuse.clear()
        self.assertEqual(self.start(order_id).status_code, 409)  # a refunded order starts nothing
        self.assertEqual(len(self.razorpay.refunds), 1)

    def test_when_that_refund_fails_the_sweep_pays_it_back_later(self):
        order_id, _ = self.paid_order()
        self.coordinator.refuse.add("/distillations")
        self.razorpay.refund_fails = True
        self.assertGreaterEqual(self.start(order_id).status_code, 500)
        self.assertEqual(self.order_status(order_id), "HELD")
        self.razorpay.refund_fails = False
        with Session(self.engine) as s:
            sweep_stuck_generations(s, self.app.state.payment_rail, older_than=timedelta(hours=6))
        self.assertEqual((self.order_status(order_id), len(self.razorpay.refunds)), ("REFUNDED", 1))

    def test_the_team_finds_its_sets_again_and_nobody_else_does(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        listed = self.client("asha@example.com").get(f"/v1/orgs/{self.org}/distillations")
        self.assertEqual([(d["distillation_id"], d["state"], d["recipe_id"]) for d in listed.json()], [(did, "GENERATING", "ticket-sorter-hinglish")])
        self.assertNotIn("sample", listed.json()[0])
        shown = self.client("asha@example.com").get(self.url(did)).json()
        self.assertEqual(shown["recipe_id"], "ticket-sorter-hinglish")
        self.assertEqual(shown["created_at"], listed.json()[0]["created_at"])
        self.assertEqual(shown["columns"], {"input": "text", "answer": "label"})
        self.assertNotIn("refund", shown)
        self.assertEqual(self.client("ravi@example.com").get(f"/v1/orgs/{self.org}/distillations").status_code, 404)

    def test_only_owners_and_admins_start(self):
        order_id, _ = self.paid_order()
        self.assertEqual(TestClient(self.app).post(f"/v1/orgs/{self.org}/distillations", json={"order_id": order_id}).status_code, 401)


class WhenGenerationEnds(Base):
    def test_rows_that_pass_go_to_review_with_twenty_random_generated_rows_and_never_a_test_row(self):
        order_id, did, _ = self.in_review()
        row = self.row(did)
        self.assertEqual((row.generated_rows, len(row.sample), len(set(row.sample))), (970, 20, 20))
        self.assertTrue(all(0 <= i < 970 for i in row.sample))
        shown = self.client("asha@example.com").get(self.url(did)).json()
        self.assertEqual(len(shown["sample"]), 20)
        self.assertEqual((shown["recipe_id"], shown["columns"]), ("ticket-sorter-hinglish", {"input": "text", "answer": "label"}))
        self.assertIn("created_at", shown)
        self.assertNotIn("refund", shown)
        self.assertTrue(all(x["text"].startswith("generated ticket") for x in shown["sample"]))  # never a seed or a test row
        self.assertFalse(any("held back test ticket" in x["text"] for x in shown["sample"]))
        self.assertEqual(self.order_status(order_id), "HELD")  # nothing refunded

    def test_a_row_with_a_rare_line_break_inside_its_text_is_one_row(self):
        """Text copied from web pages can hold U+2028. `str.splitlines` breaks a row there, and a good job would be refunded."""
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        rows = generated()
        rows[0]["text"] = "generated ticket with\u2028a break\x85and\u2029more"
        self.assertEqual(self.report(did, rows).status_code, 200)
        self.assertEqual((self.row(did).state, self.row(did).generated_rows), ("REVIEW", len(rows)))
        self.assertEqual(self.client("asha@example.com").get(self.url(did)).status_code, 200)

    def test_two_samples_differ(self):
        samples = set()
        for _ in range(4):
            self.setUp()
            _, did, _ = self.in_review()
            samples.add(tuple(self.row(did).sample))
        self.assertGreater(len(samples), 1)

    def test_a_failed_verdict_refunds_the_order_in_full_once_even_when_reported_twice(self):
        order_id, quote = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        for _ in range(2):
            self.assertEqual(self.report(did, passed=False, reasons=["TEST_OVERLAP", "BAD_LABEL"]).status_code, 200)
        self.assertEqual(self.row(did).state, "FAILED")
        self.assertIn("TEST_OVERLAP", self.row(did).reason)
        with Session(self.engine) as s:
            paid_with = s.get(PaymentOrder, order_id).gateway_payment_id
        self.assertEqual((self.order_status(order_id), self.razorpay.refunds), ("REFUNDED", [(paid_with, quote["total_paise"])]))  # the full amount, once

    def test_the_platform_checks_the_rows_itself_and_does_not_rely_on_the_verdict(self):
        bad = {
            "a generated row equal to a test example": generated(5) + [{"text": "HELD BACK   test ticket 3 paisa wapas", "label": "refund"}],
            "wrong columns": [{"text": "only a text column"}],
            "an empty label": [{"text": "something new here", "label": " "}],
            "no rows": [],
        }
        for label, rows in bad.items():
            with self.subTest(label):
                self.setUp()
                order_id, _ = self.paid_order()
                did = self.start(order_id).json()["distillation_id"]
                self.assertEqual(self.report(did, rows=rows, passed=True).status_code, 200)  # the verdict said pass
                self.assertEqual(self.row(did).state, "FAILED")
                self.assertEqual(self.order_status(order_id), "REFUNDED")

    def test_a_file_that_is_not_json_lines_fails_and_refunds(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        r = self.client("asha@example.com").post(f"/internal/distillations/{did}/generated", headers=H, json={"rows_jsonl": "{oops", "passed": True})
        self.assertEqual(r.status_code, 200)
        self.assertEqual((self.row(did).state, self.order_status(order_id)), ("FAILED", "REFUNDED"))

    def test_a_job_that_failed_refunds_too(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        r = self.client("asha@example.com").post(f"/internal/distillations/{did}/failed", headers=H, json={"reason": "no device in time"})
        self.assertEqual((r.status_code, r.json()["state"]), (200, "FAILED"))
        self.assertEqual(self.order_status(order_id), "REFUNDED")

    def test_a_refund_that_failed_is_retried_by_the_next_report_and_never_doubled(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        self.razorpay.refund_fails = True
        self.assertGreaterEqual(self.report(did, passed=False).status_code, 500)
        self.assertEqual((self.row(did).state, self.order_status(order_id)), ("FAILED", "HELD"))  # recorded as failed, money not yet back
        self.razorpay.refund_fails = False
        self.assertEqual(self.report(did, passed=False).status_code, 200)
        self.assertEqual(self.order_status(order_id), "REFUNDED")
        self.assertEqual(len(self.razorpay.refunds), 1)

    def test_a_late_report_after_the_state_moved_on_changes_nothing(self):
        _, did, _ = self.in_review()
        before = self.row(did).sample
        self.assertEqual(self.report(did, rows=generated(50, offset=5000)).status_code, 200)
        self.assertEqual((self.row(did).state, self.row(did).generated_rows, self.row(did).sample), ("REVIEW", 970, before))

    def test_the_internal_routes_are_closed_without_the_token(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        c = self.client("asha@example.com")
        self.assertEqual(c.post(f"/internal/distillations/{did}/generated", json={"rows_jsonl": "", "passed": True}).status_code, 404)
        self.assertEqual(c.post(f"/internal/distillations/{did}/failed", json={}, headers={"X-Internal-Token": "wrong"}).status_code, 404)


class Sweeping(Base):
    def age(self, did, minutes):
        from datetime import datetime, timedelta, timezone

        with Session(self.engine) as s:
            s.get(Distillation, did).generating_since = datetime.now(timezone.utc) - timedelta(minutes=minutes)
            s.commit()

    def sweep(self, body=None, headers=H):
        return self.client("asha@example.com").post("/internal/distillations/sweep", headers=headers, **({"json": body} if body is not None else {}))

    def test_a_generation_that_never_reported_is_failed_and_refunded_after_six_hours_and_not_before(self):
        order_id, quote = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        self.age(did, 300)  # 5 hours: still within the default
        self.assertEqual(self.sweep().json(), {"failed": 0, "refund_errors": 0})
        self.assertEqual((self.row(did).state, self.order_status(order_id)), ("GENERATING", "HELD"))
        self.age(did, 361)
        self.assertEqual(self.sweep().json(), {"failed": 1, "refund_errors": 0})
        self.assertEqual((self.row(did).state, self.order_status(order_id)), ("FAILED", "REFUNDED"))
        self.assertIn("too long", self.row(did).reason)
        self.assertEqual([amount for _, amount in self.razorpay.refunds], [quote["total_paise"]])
        self.assertEqual(self.sweep().json(), {"failed": 0, "refund_errors": 0})  # running it again does nothing and refunds nothing more
        self.assertEqual(len(self.razorpay.refunds), 1)

    def test_only_generating_ones_are_touched_and_the_window_can_be_chosen(self):
        _, review, _ = self.in_review()  # waiting for the customer, not for the Coordinator
        order_id, _ = self.paid_order(variant=" other")
        slow = self.start(order_id).json()["distillation_id"]
        self.age(slow, 120)
        self.assertEqual(self.sweep({"older_than_minutes": 60}).json(), {"failed": 1, "refund_errors": 0})
        self.assertEqual((self.row(review).state, self.row(slow).state), ("REVIEW", "FAILED"))

    def test_a_regeneration_restarts_the_clock(self):
        _, did, _ = self.in_review()
        self.client("asha@example.com").post(self.url(did, "/regenerate"))
        self.assertEqual(self.sweep().json(), {"failed": 0, "refund_errors": 0})  # just restarted, however old the first generation was

    def test_a_refund_that_failed_is_retried_by_the_next_sweep(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        self.age(did, 400)
        self.razorpay.refund_fails = True
        first = self.sweep()
        self.assertEqual((first.status_code, first.json()), (200, {"failed": 1, "refund_errors": 1}))  # the timer is told, and carries on
        self.assertEqual((self.row(did).state, self.order_status(order_id)), ("FAILED", "HELD"))
        self.razorpay.refund_fails = False
        self.assertEqual(self.sweep().json(), {"failed": 0, "refund_errors": 0})
        self.assertEqual((self.order_status(order_id), len(self.razorpay.refunds)), ("REFUNDED", 1))

    def test_one_refund_that_fails_does_not_stop_the_others(self):
        ids = []
        for variant in (" a", " b"):
            order_id, _ = self.paid_order(variant=variant)
            did = self.start(order_id).json()["distillation_id"]
            self.age(did, 400)
            ids.append((order_id, did))
        self.razorpay.refund_fails = True
        self.assertEqual(self.sweep().json(), {"failed": 2, "refund_errors": 2})
        self.razorpay.refund_fails = False
        self.assertEqual(self.sweep().json(), {"failed": 0, "refund_errors": 0})
        self.assertEqual([self.order_status(o) for o, _ in ids], ["REFUNDED", "REFUNDED"])

    def test_the_sweep_is_closed_without_the_token_and_refuses_absurd_windows(self):
        self.assertEqual(self.sweep(headers={}).status_code, 404)
        self.assertEqual(self.sweep({"older_than_minutes": 1}).status_code, 422)
        self.assertEqual(self.sweep({"older_than_minutes": 10**7}).status_code, 422)
        self.assertEqual(self.sweep({"surprise": 1}).status_code, 422)


class Review(Base):
    def test_only_rows_in_the_sample_can_be_marked_wrong_and_only_while_in_review(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        outside = next(i for i in range(970) if i not in self.row(did).sample)
        self.assertEqual(c.post(self.url(did, "/remove"), json={"indices": [outside]}).status_code, 422)
        inside = self.row(did).sample[:2]
        r = c.post(self.url(did, "/remove"), json={"indices": inside})
        self.assertEqual((r.status_code, r.json()["removed"]), (200, 2))
        self.assertEqual([x["index"] for x in r.json()["sample"] if x["removed"]], sorted(inside))
        self.assertEqual(c.post(self.url(did, "/remove"), json={"indices": []}).status_code, 422)

    def test_a_quarter_of_the_sample_removed_is_fine_more_than_that_suggests_regenerating(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        sample = self.row(did).sample
        five = c.post(self.url(did, "/remove"), json={"indices": sample[:5]}).json()
        self.assertEqual((five["removed"], five["suggest_regenerate"]), (5, False))  # exactly a quarter
        six = c.post(self.url(did, "/remove"), json={"indices": sample[:6]}).json()
        self.assertEqual((six["removed"], six["suggest_regenerate"]), (6, True))

    def test_regenerating_is_allowed_once_and_makes_a_new_generation_with_a_new_seed(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        r = c.post(self.url(did, "/regenerate"))
        self.assertEqual((r.status_code, r.json()["state"], r.json()["regenerations_left"]), (200, "GENERATING", 0))
        first, second = [call[2]["spec"] for call in self.coordinator.posted("/distillations")]
        self.assertEqual((first["attempt"], second["attempt"]), (0, 1))
        self.assertNotEqual(first["generation_seed"], second["generation_seed"])
        self.assertIsNone(self.row(did).generated)  # the old rows are gone
        self.assertEqual(self.report(did, rows=generated(970, offset=9000)).status_code, 200)
        again = c.post(self.url(did, "/regenerate"))
        self.assertEqual((again.status_code, again.json()["error"]), (409, "NO_REGENERATIONS_LEFT"))

    def test_a_regeneration_the_coordinator_refuses_changes_nothing(self):
        _, did, _ = self.in_review()
        self.coordinator.refuse.add("/distillations")
        r = self.client("asha@example.com").post(self.url(did, "/regenerate"))
        self.assertEqual(r.status_code, 422)
        row = self.row(did)
        self.assertEqual((row.state, row.regenerations, row.generated_rows), ("REVIEW", 0, 970))

    def test_nothing_can_be_reviewed_before_the_rows_arrive(self):
        order_id, _ = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        c = self.client("asha@example.com")
        for tail in ("/remove", "/regenerate", "/approve", "/reject"):
            body = {"indices": [1]} if tail == "/remove" else None
            r = c.post(self.url(did, tail), json=body) if body else c.post(self.url(did, tail))
            self.assertEqual((tail, r.status_code), (tail, 409))

    def test_another_team_sees_nothing(self):
        _, did, _ = self.in_review()
        other = self.org_for("ravi@example.com", "Ravi")
        c = self.client("ravi@example.com")
        sample_idx = self.row(did).sample[0]
        for call in (
            c.get(f"/v1/orgs/{other}/distillations/{did}"),
            c.post(f"/v1/orgs/{other}/distillations/{did}/remove", json={"indices": [sample_idx]}),
            c.post(f"/v1/orgs/{other}/distillations/{did}/restore", json={"indices": [sample_idx]}),
            c.post(f"/v1/orgs/{other}/distillations/{did}/approve"),
            c.post(f"/v1/orgs/{other}/distillations/{did}/reject"),
        ):
            self.assertEqual(call.status_code, 404)
        self.assertEqual(c.get(f"/v1/orgs/{self.org}/distillations/{did}").status_code, 404)  # not a member of her team: it looks missing, not forbidden
        self.assertEqual(c.post(self.url(did, "/restore"), json={"indices": [sample_idx]}).status_code, 404)

    def invite_member(self, email="member@example.com"):
        owner = self.client("asha@example.com")
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING"):
            invited = owner.post(f"/v1/orgs/{self.org}/members", json={"email": email, "role": "member"})
        self.assertEqual(invited.status_code, 202, invited.text)
        return self.client(email)

    def test_restoring_a_removed_row_works_is_safe_twice_and_puts_it_back_in_training(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        sample = self.row(did).sample
        c.post(self.url(did, "/remove"), json={"indices": sample[:6]})
        r = c.post(self.url(did, "/restore"), json={"indices": [sample[0]]})
        self.assertEqual((r.status_code, r.json()["removed"], r.json()["suggest_regenerate"]), (200, 5, False))
        by_index = {x["index"]: x["removed"] for x in r.json()["sample"]}
        self.assertIs(by_index[sample[0]], False)
        self.assertTrue(all(by_index[i] for i in sample[1:6]))
        # Calling restore twice on the same row is safe and changes nothing more.
        again = c.post(self.url(did, "/restore"), json={"indices": [sample[0]]})
        self.assertEqual((again.status_code, again.json()["removed"]), (200, 5))
        # Calling restore on a row that was never removed (but is in the sample) is also safe.
        untouched = c.post(self.url(did, "/restore"), json={"indices": [sample[10]]})
        self.assertEqual((untouched.status_code, untouched.json()["removed"]), (200, 5))
        # Approving includes the restored row and still omits the remaining removed ones.
        gen_rows = [json.loads(line) for line in self.row(did).generated.decode().splitlines()]
        approved = c.post(self.url(did, "/approve"))
        self.assertEqual(approved.status_code, 201, approved.text)
        with Session(self.engine) as s:
            combined = s.get(Dataset, self.row(did).training_dataset_id)
            train_texts = {x["text"] for x in split_rows(combined.content, "train")}
            self.assertEqual(len(split_rows(combined.content, "train")), 30 + 970 - 5)
            self.assertIn(gen_rows[sample[0]]["text"], train_texts)
            self.assertTrue(all(gen_rows[i]["text"] not in train_texts for i in sample[1:6]))

    def test_restore_checks_sample_state_and_member_rights(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        sample = self.row(did).sample
        outside = next(i for i in range(970) if i not in sample)
        r_out = c.post(self.url(did, "/restore"), json={"indices": [outside]})
        self.assertEqual((r_out.status_code, r_out.json()["error"]), (422, "NOT_IN_SAMPLE"))
        self.assertEqual(c.post(self.url(did, "/restore"), json={"indices": []}).status_code, 422)
        member = self.invite_member()
        self.assertEqual(member.get(self.url(did)).status_code, 200)  # members can still read
        self.assertEqual((member.post(self.url(did, "/remove"), json={"indices": [sample[0]]}).status_code), 403)
        self.assertEqual((member.post(self.url(did, "/restore"), json={"indices": [sample[0]]}).status_code), 403)
        # Never after approval (or in training).
        c.post(self.url(did, "/remove"), json={"indices": [sample[0]]})
        self.assertEqual(c.post(self.url(did, "/approve")).status_code, 201)
        after = c.post(self.url(did, "/restore"), json={"indices": [sample[0]]})
        self.assertEqual((after.status_code, after.json()["error"]), (409, "NOT_IN_REVIEW"))
        # Also refused while GENERATING.
        order_id, _ = self.paid_order(variant=" gen")
        gen_did = self.start(order_id).json()["distillation_id"]
        self.assertEqual(c.post(self.url(gen_did, "/restore"), json={"indices": [1]}).status_code, 409)

    def test_concurrent_remove_and_restore_never_lose_a_change(self):
        import threading

        _, did, _ = self.in_review()
        sample = self.row(did).sample
        owner = self.client("asha@example.com")
        # Start with sample[0] already removed.
        self.assertEqual(owner.post(self.url(did, "/remove"), json={"indices": [sample[0]]}).status_code, 200)

        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING"):
            invited = owner.post(f"/v1/orgs/{self.org}/members", json={"email": "admin2@example.com", "role": "admin"})
        self.assertEqual(invited.status_code, 202, invited.text)
        admin2 = self.client("admin2@example.com")

        # Separate TestClients (and SQLite connections) race removing sample[1] vs restoring sample[0].
        barrier = threading.Barrier(2)
        results = {}

        def do_call(name, client, path, idx):
            barrier.wait()
            results[name] = client.post(self.url(did, path), json={"indices": [idx]})

        t1 = threading.Thread(target=do_call, args=("remove", owner, "/remove", sample[1]))
        t2 = threading.Thread(target=do_call, args=("restore", admin2, "/restore", sample[0]))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        failed = {k: r.status_code for k, r in results.items() if r.status_code != 200}
        final_removed = set(self.row(did).removed)
        if not failed:
            # Both succeeded: neither change was lost.
            self.assertEqual(final_removed, {sample[1]})
        else:
            # If one errored due to contention, the other's change must still be intact.
            self.assertIn(len(failed), (1,))
            if "remove" not in failed:
                self.assertEqual(final_removed, {sample[0], sample[1]})
            else:
                self.assertEqual(final_removed, set())


class Approving(Base):
    def test_approving_builds_the_training_set_from_the_seeds_and_the_kept_rows_and_starts_training_on_the_paid_order(self):
        order_id, did, quote = self.in_review()
        c = self.client("asha@example.com")
        removed = self.row(did).sample[:3]
        c.post(self.url(did, "/remove"), json={"indices": removed})
        r = c.post(self.url(did, "/approve"))
        self.assertEqual(r.status_code, 201, r.text)
        job_id = r.json()["job_id"]
        self.assertEqual((r.json()["state"], job_id), ("TRAINING", self.row(did).training_job_id))
        with Session(self.engine) as s:
            combined = s.get(Dataset, self.row(did).training_dataset_id)
            train, test = split_rows(combined.content, "train"), split_rows(combined.content, "test")
            self.assertEqual((len(train), len(test)), (30 + 970 - 3, 20))
            texts = {x["text"] for x in train}
            gen = self.row(did)
            all_rows = [json.loads(line) for line in gen.generated.decode().splitlines()]
            self.assertTrue(all(all_rows[i]["text"] not in texts for i in removed))  # the removed rows are out
            self.assertTrue(all(x["text"] in texts for x in seeds()))  # the seeds are in
            self.assertEqual([x["text"] for x in test], [x["text"] for x in held_out()])  # the test rows are exactly the customer's own
            self.assertEqual(s.get(PaymentOrder, order_id).job_id, job_id)
            self.assertEqual(s.scalar(select(JobOwner.org_id).where(JobOwner.job_id == job_id)), self.org)
        (_, _, created), = self.coordinator.posted("/jobs")
        self.assertEqual(created["workload"]["template"], "llm-lora/v1")
        self.assertEqual(created["workload"]["dataset"]["train_rows"], 30 + 970 - 3)
        self.assertEqual(created["workload"]["dataset"]["test_rows"], 20)
        self.assertEqual(created["workload"]["dataset"]["sha256"], combined.sha256)
        self.assertEqual(created["budget_usdc"], f"{quote['provider_budget_paise'] / 100:.6f}")
        upload = self.coordinator.posted(f"/datasets/{combined.sha256}")
        self.assertEqual(len(upload), 1)
        self.assertEqual((upload[0][0], upload[0][2]), ("PUT", combined.content))
        paths = [c[1] for c in self.coordinator.calls]
        self.assertLess(paths.index(f"/datasets/{combined.sha256}"), paths.index("/jobs"))
        self.assertEqual(self.coordinator.posted(f"/jobs/{job_id}/activate")[0][0], "POST")

    def test_approving_with_ambiguous_activation_keeps_the_order_linked_and_retry_reuses_it(self):
        order_id, did, _ = self.in_review()
        c = self.client("asha@example.com")
        self.coordinator.slow_start = True
        self.coordinator.cancel_status, self.coordinator.state = None, "OPEN"
        r = c.post(self.url(did, "/approve"))
        self.assertEqual((r.status_code, r.json()["error"]), (503, "UNAVAILABLE"))
        row = self.row(did)
        self.assertEqual(row.state, "APPROVED")
        self.assertIsNotNone(row.training_job_id)
        with Session(self.engine) as s:
            self.assertEqual(s.get(PaymentOrder, order_id).job_id, row.training_job_id)
            self.assertEqual(s.scalar(select(JobOwner.org_id).where(JobOwner.job_id == row.training_job_id)), self.org)
        self.coordinator.slow_start = False
        before = len(self.coordinator.posted("/jobs"))
        retry = c.post(self.url(did, "/approve"))
        self.assertEqual((retry.status_code, retry.json()["state"], retry.json()["job_id"]), (201, "TRAINING", row.training_job_id))
        self.assertEqual(len(self.coordinator.posted("/jobs")), before)

    def test_a_retry_notices_that_the_first_request_did_start_the_job(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        self.coordinator.slow_start, self.coordinator.cancel_status, self.coordinator.state = True, None, None
        self.assertEqual(c.post(self.url(did, "/approve")).status_code, 503)
        job_id, jobs = self.row(did).training_job_id, len(self.coordinator.posted("/jobs"))
        for state, answer in ((None, (503, "APPROVED")), ("CANCELLED", (409, "APPROVED")), ("RUNNING", (201, "TRAINING"))):
            with self.subTest(state=state):
                self.coordinator.state = state
                self.assertEqual((c.post(self.url(did, "/approve")).status_code, self.row(did).state), answer)
        self.assertEqual((self.row(did).training_job_id, len(self.coordinator.posted("/jobs"))), (job_id, jobs))

    def test_approving_reclaims_a_stale_claim_and_uses_a_timestamped_marker(self):
        import time
        from ekido_platform import v1_jobs

        order_id, did, _ = self.in_review()
        with Session(self.engine) as s:
            s.get(PaymentOrder, order_id).job_id = v1_jobs.claim_marker(time.time() - 601)
            s.commit()
        r = self.client("asha@example.com").post(self.url(did, "/approve"))
        self.assertEqual((r.status_code, r.json()["state"]), (201, "TRAINING"))

    def test_an_expired_claim_cannot_activate_a_second_training_job(self):
        order_id, did, _ = self.in_review()
        winner = "retry-" + order_id[:8]

        def delayed(method, path, body):
            reply = self.coordinator(method, path, body)
            if path == "/jobs":
                with Session(self.engine) as s:
                    s.get(PaymentOrder, order_id).job_id = winner
                    s.add(JobOwner(job_id=winner, org_id=self.org))
                    s.commit()
            return reply

        self.app.state.coordinator_post = delayed
        r = self.client("asha@example.com").post(self.url(did, "/approve"))
        self.assertEqual((r.status_code, r.json()["error"]), (409, "ALREADY_STARTED"))
        paths = [c[1] for c in self.coordinator.calls]
        self.assertFalse(any(p.endswith("/activate") for p in paths))
        self.assertTrue(paths[-1].endswith("/cancel"))
        with Session(self.engine) as s:
            self.assertEqual(s.get(PaymentOrder, order_id).job_id, winner)

    def test_approving_twice_starts_one_job(self):
        _, did, _ = self.in_review()
        c = self.client("asha@example.com")
        first = c.post(self.url(did, "/approve")).json()["job_id"]
        second = c.post(self.url(did, "/approve"))
        self.assertEqual(second.status_code, 409)  # TRAINING is not a state that can be approved again
        self.assertEqual(len(self.coordinator.posted("/jobs")), 1)
        self.assertEqual(self.row(did).training_job_id, first)

    def test_a_coordinator_that_is_down_leaves_the_set_approved_and_a_retry_starts_training(self):
        order_id, did, _ = self.in_review()
        c = self.client("asha@example.com")
        self.coordinator.down = True
        self.assertEqual(c.post(self.url(did, "/approve")).status_code, 503)
        row = self.row(did)
        self.assertEqual((row.state, row.training_job_id), ("APPROVED", None))
        with Session(self.engine) as s:
            self.assertIsNone(s.get(PaymentOrder, order_id).job_id)  # the claim was released
            self.assertEqual(len(s.scalars(select(Dataset).where(Dataset.id == row.training_dataset_id)).all()), 1)
        self.coordinator.down = False
        retry = c.post(self.url(did, "/approve"))
        self.assertEqual((retry.status_code, retry.json()["state"]), (201, "TRAINING"))
        self.assertEqual(len([d for d in self.coordinator.calls if d[0] == "PUT" and d[1].startswith("/datasets/")]), 2)  # one refused by the outage, one real, no duplicate data set
        self.assertEqual(len([d for d in self.coordinator.calls if d[1] == "/jobs"]), 1)  # /jobs is only called once the dataset upload succeeds
        with Session(self.engine) as s:
            self.assertEqual(len(s.scalars(select(Dataset).where(Dataset.id == self.row(did).training_dataset_id)).all()), 1)

    def test_an_order_that_already_has_a_job_cannot_also_train_here(self):
        order_id, did, _ = self.in_review()
        with Session(self.engine) as s:
            s.get(PaymentOrder, order_id).job_id = "some-other-job"  # a normal job was started from the same order meanwhile
            s.commit()
        r = self.client("asha@example.com").post(self.url(did, "/approve"))
        self.assertEqual((r.status_code, r.json()["error"]), (409, "ALREADY_STARTED"))
        self.assertEqual(self.coordinator.posted("/jobs"), [])
        self.assertNotEqual(self.row(did).state, "TRAINING")

    def test_a_job_the_coordinator_refuses_to_start_is_cancelled_and_the_order_is_released(self):
        order_id, did, _ = self.in_review()
        self.coordinator.refuse.add(f"/jobs/train-{self.coordinator.n + 1}/activate")
        r = self.client("asha@example.com").post(self.url(did, "/approve"))
        self.assertGreaterEqual(r.status_code, 400)
        self.assertTrue(any(c[1].endswith("/cancel") for c in self.coordinator.calls))
        with Session(self.engine) as s:
            self.assertIsNone(s.get(PaymentOrder, order_id).job_id)
            self.assertEqual(s.scalars(select(JobOwner)).all(), [])


class ApproveNeedsThePaymentStillHeld(Base):
    """An order refunded while the examples are under review must not start a training job: nobody is paying for it any more."""

    def test_approving_after_a_refund_starts_nothing(self):
        for status in ("REFUNDED", "SETTLED", "NEEDS_REVIEW", "CREATED"):
            with self.subTest(status=status):
                self.setUp()
                order_id, did, _ = self.in_review()
                with Session(self.engine) as s:
                    s.get(PaymentOrder, order_id).status = status
                    s.commit()
                before = len(self.coordinator.posted("/jobs"))
                response = self.client("asha@example.com").post(self.url(did, "/approve"))
                self.assertEqual((response.status_code, response.json()["error"]), (409, "NOT_PAID"), response.text)
                self.assertEqual(len(self.coordinator.posted("/jobs")), before)
                with Session(self.engine) as s:
                    self.assertIsNone(s.get(PaymentOrder, order_id).job_id)


class Rejecting(Base):
    def test_rejecting_refunds_the_whole_order_once_and_no_training_starts(self):
        order_id, did, quote = self.in_review()
        c = self.client("asha@example.com")
        for _ in range(2):
            r = c.post(self.url(did, "/reject"))
            self.assertEqual((r.status_code, r.json()["state"]), (200, "REJECTED"))
        self.assertEqual(self.order_status(order_id), "REFUNDED")
        self.assertEqual([amount for _, amount in self.razorpay.refunds], [quote["total_paise"]])
        self.assertEqual(self.coordinator.posted("/jobs"), [])
        shown = c.get(self.url(did)).json()
        self.assertEqual(shown["refund"], {"status": "refunded", "amount_paise": quote["total_paise"]})
        self.assertEqual(shown["recipe_id"], "ticket-sorter-hinglish")
        self.assertEqual(shown["columns"], {"input": "text", "answer": "label"})
        self.assertIn("created_at", shown)

    def test_a_refund_that_failed_is_retried_when_the_customer_asks_again(self):
        order_id, did, quote = self.in_review()
        c = self.client("asha@example.com")
        self.razorpay.refund_fails = True
        self.assertGreaterEqual(c.post(self.url(did, "/reject")).status_code, 500)
        self.assertEqual((self.row(did).state, self.order_status(order_id)), ("REJECTED", "HELD"))
        before = c.get(self.url(did)).json()
        self.assertEqual(before["refund"], {"status": "retry", "amount_paise": quote["total_paise"]})
        self.razorpay.refund_fails = False
        self.assertEqual(c.post(self.url(did, "/reject")).status_code, 200)
        self.assertEqual((self.order_status(order_id), len(self.razorpay.refunds)), ("REFUNDED", 1))
        after = c.get(self.url(did)).json()
        self.assertEqual(after["refund"], {"status": "refunded", "amount_paise": quote["total_paise"]})

    def test_failed_distillation_reports_honest_refund_state(self):
        order_id, quote = self.paid_order()
        did = self.start(order_id).json()["distillation_id"]
        c = self.client("asha@example.com")
        self.razorpay.refund_fails = True
        self.assertGreaterEqual(self.report(did, passed=False).status_code, 500)
        self.assertEqual(c.get(self.url(did)).json()["refund"], {"status": "retry", "amount_paise": quote["total_paise"]})
        self.razorpay.refund_fails = False
        self.assertEqual(self.report(did, passed=False).status_code, 200)
        self.assertEqual(c.get(self.url(did)).json()["refund"], {"status": "refunded", "amount_paise": quote["total_paise"]})

    def test_get_never_says_refunded_without_a_matching_ledger_entry(self):
        for status, expected_status, expected_amount in (
            ("REFUNDED", "pending", None),  # status flipped without a REFUND ledger entry
            ("NEEDS_REVIEW", "pending", None),
            ("CREATED", "none", 0),
            ("SETTLED", "none", 0),
        ):
            with self.subTest(order_status=status):
                self.setUp()
                order_id, did, quote = self.in_review()
                with Session(self.engine) as s:
                    s.get(Distillation, did).state = "FAILED"
                    s.get(PaymentOrder, order_id).status = status
                    s.commit()
                refund = self.client("asha@example.com").get(self.url(did)).json()["refund"]
                self.assertEqual(refund["status"], expected_status)
                self.assertNotEqual(refund["status"], "refunded")
                self.assertEqual(refund["amount_paise"], quote["total_paise"] if expected_amount is None else expected_amount)

    def test_once_training_has_started_it_cannot_be_rejected(self):
        order_id, did, _ = self.in_review()
        c = self.client("asha@example.com")
        c.post(self.url(did, "/approve"))
        r = c.post(self.url(did, "/reject"))
        self.assertEqual((r.status_code, r.json()["error"]), (409, "CANNOT_REJECT"))
        self.assertEqual((self.order_status(order_id), self.razorpay.refunds), ("HELD", []))


class DeleteMyData(Base):
    def test_paid_examples_block_deletion_before_start_and_in_review(self):
        order_id, _ = self.paid_order()
        client = self.client("asha@example.com")
        self.assertEqual(client.delete("/v1/me").status_code, 409)
        did = self.start(order_id).json()["distillation_id"]
        self.report(did)
        answer = client.delete("/v1/me")
        self.assertEqual((answer.status_code, answer.json()["error"]), (409, "JOB_RUNNING"))
        self.assertEqual(self.row(did).state, "REVIEW")

    def test_deleting_the_account_erases_the_datasets_quotes_and_generated_rows_of_the_team(self):
        order_id, did, _ = self.in_review()
        self.client("asha@example.com").post(self.url(did, "/reject"))
        self.assertEqual(self.client("asha@example.com").delete("/v1/me").status_code, 202)
        with Session(self.engine) as s:
            self.assertEqual((len(s.scalars(select(Distillation)).all()), len(s.scalars(select(Dataset)).all()), len(s.scalars(select(Quote)).all())), (0, 0, 0))
            self.assertEqual(len(s.scalars(select(PaymentOrder)).all()), 1)  # payment records stay, as the law requires (they hold no names)


if __name__ == "__main__":
    unittest.main()
