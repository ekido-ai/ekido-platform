"""C17: consent records, export my data, delete my data (DPDP), through the real /v1 routes."""

import io
import json
import re
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_platform import accounts, privacy
from ekido_platform.accounts import (AccountError, ApiKey, Consent, InferenceUsage, JobOwner, LoginToken, Org, OrgMember, UserEmail, WebSession)
from ekido_platform.main import Settings, create_app
from ekido_platform.models import User
from ekido_platform.payments import PaymentOrder
from ekido_platform.plans import ACTIVE, PlanUsage, TeamPlan

SITE = "https://ekido.example"


class FakeSubscriptions:
    def __init__(self):
        self.cancelled = []

    def cancel_subscription(self, subscription_id, *, at_cycle_end):
        self.cancelled.append((subscription_id, at_cycle_end))
        return {}


class FakeCoordinator:
    """Answers `GET /jobs/<id>` like the Coordinator: 200 with a state for a known job, 404 for an unknown one."""

    def __init__(self):
        self.states, self.calls = {}, []
        self.down, self.status, self.body = False, None, None

    def __call__(self, method, path):
        self.calls.append((method, path))
        if self.down:
            raise OSError("the coordinator is down")
        if self.status is not None:
            return self.status, self.body
        job_id = path.rsplit("/", 1)[1]
        return (200, {"state": self.states[job_id]}) if job_id in self.states else (404, None)


class Base(unittest.TestCase):
    def setUp(self):
        settings = Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False,
                            razorpay_key_id="rzp_test_abc", razorpay_key_secret="s", razorpay_webhook_secret="w", razorpay_plan_starter="plan_s", razorpay_plan_business="plan_b")
        self.app = create_app(settings)
        self.gateway = FakeSubscriptions()
        self.app.state.plans.gateway = self.gateway
        self.coordinator = FakeCoordinator()
        self.app.state.coordinator_get = self.coordinator  # the real one would call a server that is not there
        self.engine = self.app.state.engine
        self.clients = {}

    def client(self, email="asha@example.com") -> TestClient:
        """A browser signed in as this person (its own cookie jar)."""
        if email not in self.clients:
            client = TestClient(self.app)
            with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
                client.post("/v1/auth/email/start", json={"email": email})
            token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
            self.assertEqual(client.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)
            self.clients[email] = client
        return self.clients[email]

    def user_id(self, email):
        with Session(self.engine) as s:
            return s.scalar(select(UserEmail.user_id).where(UserEmail.email == email))

    def make_org(self, email, name="Asha Traders"):
        return self.client(email).post("/v1/orgs", json={"name": name}).json()["org_id"]

    def count(self, model, *where):
        with Session(self.engine) as s:
            return len(s.scalars(select(model).where(*where)).all())


class ConsentTests(Base):
    def test_a_grant_and_a_withdrawal_are_both_kept_in_order(self):
        c = self.client()
        self.assertEqual(c.get("/v1/me/consents").json(), [])
        first = c.post("/v1/me/consents", json={"purpose": "marketing-email", "granted": True, "policy_version": "2026-11-19"})
        self.assertEqual(first.status_code, 201)
        self.assertEqual((first.json()["purpose"], first.json()["granted"], first.json()["policy_version"]), ("marketing-email", True, "2026-11-19"))
        self.assertTrue(first.json()["recorded_at"])
        c.post("/v1/me/consents", json={"purpose": "training-data-processing", "granted": True})
        c.post("/v1/me/consents", json={"purpose": "marketing-email", "granted": False})
        history = c.get("/v1/me/consents").json()
        self.assertEqual([(h["purpose"], h["granted"]) for h in history], [("marketing-email", True), ("training-data-processing", True), ("marketing-email", False)])
        with Session(self.engine) as s:
            self.assertEqual(privacy.current_consents(s, self.user_id("asha@example.com")), {"marketing-email": False, "training-data-processing": True})

    def test_history_keeps_its_order_even_when_the_clock_repeats(self):
        self.client()
        uid = self.user_id("asha@example.com")
        same = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)
        with Session(self.engine) as s:
            for granted in (True, False, True, False, True):  # five answers at one instant
                privacy.record_consent(s, uid, "marketing-email", granted, now=same)
            self.assertEqual([c["granted"] for c in privacy.list_consents(s, uid)], [True, False, True, False, True])
            self.assertEqual(privacy.current_consents(s, uid), {"marketing-email": True})

    def test_bad_consents_are_refused_and_not_stored(self):
        c = self.client()
        for body in ({"purpose": "newsletter", "granted": True}, {"purpose": "account", "granted": "yes"}, {"purpose": "account"}, {"granted": True},
                     {"purpose": "account", "granted": True, "extra": 1}, {"purpose": "account", "granted": True, "policy_version": "x" * 41}):
            with self.subTest(body=body):
                self.assertIn(c.post("/v1/me/consents", json=body).status_code, (422,))
        self.assertEqual(self.count(Consent), 0)

    def test_people_only_see_their_own_consents(self):
        self.client("a@example.com").post("/v1/me/consents", json={"purpose": "account", "granted": True})
        self.assertEqual(self.client("b@example.com").get("/v1/me/consents").json(), [])

    def test_signed_out_and_api_key_callers_are_refused(self):
        org = self.make_org("asha@example.com")
        secret = self.client().post(f"/v1/orgs/{org}/api-keys", json={"name": "k", "mode": "test"}).json()
        key = secret.get("secret") or secret.get("key")
        anonymous = TestClient(self.app)
        for call in (lambda c, h: c.get("/v1/me/consents", headers=h), lambda c, h: c.get("/v1/me/data-export", headers=h), lambda c, h: c.delete("/v1/me", headers=h)):
            self.assertEqual(call(anonymous, {}).status_code, 401)
            if key:
                self.assertEqual(call(anonymous, {"Authorization": f"Bearer {key}"}).status_code, 403)


class ExportTests(Base):
    def export(self, email="asha@example.com"):
        response = self.client(email).get("/v1/me/data-export")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/zip")
        self.assertIn("attachment", response.headers["content-disposition"])
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        return {n: archive.read(n).decode() for n in archive.namelist()}

    def test_the_export_lists_everything_held_about_the_person(self):
        c = self.client()
        org = self.make_org("asha@example.com")
        c.post(f"/v1/orgs/{org}/api-keys", json={"name": "my key", "mode": "test"})
        c.post("/v1/me/consents", json={"purpose": "account", "granted": True, "policy_version": "v1"})
        with Session(self.engine) as s:
            s.add(JobOwner(job_id="job-1", org_id=org))
            s.add(PaymentOrder(org_id=org, quote_id="q", terms_hash="a" * 64, amount_paise=15222, currency="INR", gateway_order_id="order_1", status="HELD", quote={}))
            s.commit()
        files = self.export()
        self.assertEqual(set(files), {"README.txt", "profile.json", "emails.json", "teams.json", "api_keys.json", "sessions.json", "consents.json", "jobs.json",
                                      "deletion_requests.json", "payments.json", "plans.json", "bulk_runs.json", "devices.json"})
        self.assertEqual(json.loads(files["emails.json"])[0]["email"], "asha@example.com")
        self.assertEqual(json.loads(files["teams.json"])[0]["name"], "Asha Traders")
        self.assertEqual(json.loads(files["teams.json"])[0]["your_role"], "owner")
        self.assertEqual(json.loads(files["api_keys.json"])[0]["name"], "my key")
        self.assertEqual(json.loads(files["consents.json"])[0]["policy_version"], "v1")
        self.assertEqual(json.loads(files["jobs.json"]), [{"job_id": "job-1", "team": org}])
        self.assertEqual(json.loads(files["payments.json"])[0]["amount_paise"], 15222)

    def test_the_export_holds_no_secret_and_no_other_persons_email(self):
        org = self.make_org("asha@example.com")
        self.client().post(f"/v1/orgs/{org}/members", json={"email": "friend@example.com", "role": "member"})
        key = self.client().post(f"/v1/orgs/{org}/api-keys", json={"name": "k", "mode": "test"}).json()
        everything = "\n".join(v for name, v in self.export().items() if name != "README.txt")  # the README only mentions the words
        self.assertNotIn("friend@example.com", everything)
        self.assertEqual(json.loads(self.export()["teams.json"])[0]["members"], 2)  # a count, not a list of people
        with Session(self.engine) as s:
            for stored in s.scalars(select(ApiKey.key_hash)):
                self.assertNotIn(stored, everything)
        secrets = [v for v in key.values() if isinstance(v, str) and v.startswith("ek_") and len(v) > 20]
        self.assertTrue(secrets, "the key response should hold the one-time secret")
        for value in secrets:
            self.assertNotIn(value, everything)  # the short public prefix may appear; the secret may not
        for forbidden in ("token_hash", "key_hash", "password"):
            self.assertNotIn(forbidden, everything)

    def test_each_person_gets_only_their_own_data_and_the_same_data_gives_the_same_bytes(self):
        self.make_org("a@example.com", "Team A")
        self.make_org("b@example.com", "Team B")
        self.assertNotIn("Team B", "".join(self.export("a@example.com").values()))
        with Session(self.engine) as s:
            uid = self.user_id("a@example.com")
            self.assertEqual(privacy.export_zip(privacy.export_data(s, uid)), privacy.export_zip(privacy.export_data(s, uid)))


class DeleteTests(Base):
    def setup_asha(self):
        """Asha is the only member of her team: it has a key, two jobs, a subscription and a payment."""
        c = self.client()
        org = self.make_org("asha@example.com")
        c.post(f"/v1/orgs/{org}/api-keys", json={"name": "k", "mode": "test"})
        c.post("/v1/me/consents", json={"purpose": "account", "granted": True})
        with Session(self.engine) as s:
            s.add_all([JobOwner(job_id="job-1", org_id=org), JobOwner(job_id="job-2", org_id=org)])
            key_id = s.scalar(select(ApiKey.id).where(ApiKey.org_id == org))
            s.add(InferenceUsage(id="u1", key_id=key_id, model_id="m", created_at=datetime.now(timezone.utc)))
            s.add(TeamPlan(org_id=org, plan="starter", status=ACTIVE, subscription_id="sub_1", period_end=datetime.now(timezone.utc) + timedelta(days=10)))
            s.add(PlanUsage(org_id=org, kind="jobs", period="p:1", used=2))
            s.add(PaymentOrder(org_id=org, quote_id="q", terms_hash="a" * 64, amount_paise=15222, currency="INR", gateway_order_id="order_1", status="SETTLED", quote={"x": 1}))
            s.commit()
        return org

    def test_deleting_erases_the_person_their_empty_team_and_schedules_the_rest(self):
        org = self.setup_asha()
        uid = self.user_id("asha@example.com")
        response = self.client().delete("/v1/me")
        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertEqual(body["status"], "SCHEDULED")
        due = datetime.fromisoformat(body["due_by"])
        self.assertAlmostEqual((due - datetime.now(timezone.utc)).total_seconds(), 30 * 86400, delta=60)
        # gone at once:
        self.assertEqual((self.count(UserEmail), self.count(WebSession), self.count(Consent), self.count(OrgMember), self.count(Org), self.count(ApiKey), self.count(JobOwner),
                          self.count(InferenceUsage), self.count(TeamPlan), self.count(PlanUsage)), (0,) * 10)
        with Session(self.engine) as s:
            self.assertIsNone(s.get(User, uid).display_name)  # an empty tombstone, linked to no email
        # billing stops, and payment records stay:
        self.assertEqual(self.gateway.cancelled, [("sub_1", True)])
        self.assertEqual(self.count(PaymentOrder), 1)
        # the other services are told what to destroy:
        with Session(self.engine) as s:
            self.assertEqual(sorted((t.kind, t.ref) for t in privacy.pending_tasks(s)), [("job_data", "job-1"), ("job_data", "job-2")])
            self.assertEqual(privacy.deletion_status(s, uid)["status"], "SCHEDULED")
        # the session no longer works:
        self.assertEqual(self.client().get("/v1/me").status_code, 401)

    def test_the_request_is_done_when_every_task_is_done_and_late_ones_are_listed(self):
        self.setup_asha()
        uid = self.user_id("asha@example.com")
        self.client().delete("/v1/me")
        with Session(self.engine) as s:
            tasks = privacy.pending_tasks(s)
            self.assertEqual(privacy.overdue(s), [])
            self.assertEqual(len(privacy.overdue(s, now=datetime.now(timezone.utc) + timedelta(days=31))), 1)  # past 30 days and not done
            first = privacy.complete_task(s, tasks[0].id)
            self.assertEqual(first.status, "SCHEDULED")
            privacy.complete_task(s, tasks[0].id)  # repeating a finished task changes nothing
            done = privacy.complete_task(s, tasks[1].id)
            self.assertEqual(done.status, "DONE")
            self.assertIsNotNone(done.completed_at)
            self.assertEqual(privacy.overdue(s, now=datetime.now(timezone.utc) + timedelta(days=60)), [])
            self.assertEqual(privacy.pending_tasks(s), [])
            self.assertEqual(privacy.deletion_status(s, uid)["status"], "DONE")

    def test_a_person_with_nothing_to_destroy_elsewhere_is_done_at_once(self):
        self.client("solo@example.com")
        self.client("solo@example.com").delete("/v1/me")
        with Session(self.engine) as s:
            self.assertEqual(privacy.deletion_status(s, self.user_id_after("solo"))["status"], "DONE")

    def user_id_after(self, name):  # the email is erased, so find the tombstone through its deletion request
        with Session(self.engine) as s:
            return s.scalar(select(privacy.DeletionRequest.user_id).order_by(privacy.DeletionRequest.created_at.desc()))

    def test_leaving_a_shared_team_does_not_erase_it_or_touch_the_other_members(self):
        org = self.make_org("asha@example.com")
        self.client().post(f"/v1/orgs/{org}/members", json={"email": "ravi@example.com", "role": "owner"})
        self.client("ravi@example.com")  # ravi signs in (his account existed unverified)
        with Session(self.engine) as s:
            s.add(JobOwner(job_id="job-1", org_id=org))
            s.commit()
        self.client().delete("/v1/me")
        with Session(self.engine) as s:
            self.assertEqual([m.role for m in s.scalars(select(OrgMember).where(OrgMember.org_id == org))], ["owner"])
            self.assertIsNotNone(s.get(Org, org))
            self.assertEqual(privacy.pending_tasks(s), [])  # the team's jobs stay: it still has an owner
        self.assertEqual(self.client("ravi@example.com").get("/v1/me").json()["email"], "ravi@example.com")

    def test_the_last_owner_of_a_team_with_other_people_must_hand_it_over_and_nothing_is_deleted(self):
        org = self.make_org("asha@example.com")
        self.client().post(f"/v1/orgs/{org}/members", json={"email": "ravi@example.com", "role": "member"})
        response = self.client().delete("/v1/me")
        self.assertEqual((response.status_code, response.json()["error"]), (409, "OWNER_OF_SHARED_TEAM"))
        self.assertEqual((self.count(UserEmail, UserEmail.email == "asha@example.com"), self.count(privacy.DeletionRequest)), (1, 0))
        self.assertEqual(self.client().get("/v1/me").status_code, 200)  # still signed in

    def test_if_anything_fails_midway_nothing_at_all_is_deleted(self):
        org = self.setup_asha()

        def broken(session, org_id):
            raise RuntimeError("a module could not clear its rows")

        with Session(self.engine) as s, self.assertRaises(RuntimeError):
            privacy.request_deletion(s, self.user_id("asha@example.com"), org_erasers=[broken])
        self.assertEqual((self.count(UserEmail), self.count(Org), self.count(ApiKey), self.count(JobOwner), self.count(Consent), self.count(privacy.DeletionRequest),
                          self.count(privacy.ErasureTask)), (1, 1, 1, 2, 1, 0, 0))
        self.assertEqual(self.client().get("/v1/me").status_code, 200)

    def nothing_was_deleted(self):
        self.assertEqual((self.count(UserEmail), self.count(Org), self.count(ApiKey), self.count(JobOwner), self.count(Consent), self.count(privacy.DeletionRequest),
                          self.count(privacy.ErasureTask)), (1, 1, 1, 2, 1, 0, 0))
        self.assertEqual(self.client().get("/v1/me").status_code, 200)  # still signed in

    def test_a_team_with_a_job_still_running_cannot_be_erased_and_nothing_is_deleted(self):
        for state in ("OPEN", "ASSIGNED", "RUNNING", "RECOVERING", "VALIDATING", "COMPLETED", "DISPUTED", ""):
            with self.subTest(state):
                self.setUp()
                self.setup_asha()
                self.coordinator.states.update({"job-1": "SETTLED", "job-2": state})
                response = self.client().delete("/v1/me")
                self.assertEqual((response.status_code, response.json()["error"]), (409, "JOB_RUNNING"))
                self.assertIn("1 job still running", response.json()["detail"])
                self.nothing_was_deleted()

    def test_every_job_that_has_ended_and_every_job_the_coordinator_does_not_know_lets_the_deletion_go_ahead(self):
        for first, second in (("SETTLED", "FAILED"), ("CANCELLED", "REFUNDED"), ("SETTLED", None)):
            with self.subTest((first, second)):
                self.setUp()
                self.setup_asha()
                self.coordinator.states["job-1"] = first
                if second:
                    self.coordinator.states["job-2"] = second  # job-2 unknown to the Coordinator otherwise: a 404
                self.assertEqual(self.client().delete("/v1/me").status_code, 202)

    def test_the_message_counts_the_running_jobs_and_a_retry_works_once_they_have_ended(self):
        self.setup_asha()
        self.coordinator.states.update({"job-1": "RUNNING", "job-2": "VALIDATING"})
        response = self.client().delete("/v1/me")
        self.assertEqual(response.status_code, 409)
        self.assertIn("2 jobs still running", response.json()["detail"])
        self.nothing_was_deleted()
        self.coordinator.states.update({"job-1": "SETTLED", "job-2": "CANCELLED"})
        self.assertEqual(self.client().delete("/v1/me").status_code, 202)

    def test_if_the_coordinator_cannot_be_asked_the_deletion_waits_and_nothing_is_deleted(self):
        for label, arrange in (("unreachable", lambda: setattr(self.coordinator, "down", True)),
                               ("a server error", lambda: (setattr(self.coordinator, "status", 500), setattr(self.coordinator, "body", {"detail": "x"}))),
                               ("not an object", lambda: (setattr(self.coordinator, "status", 200), setattr(self.coordinator, "body", ["state"])))):
            with self.subTest(label):
                self.setUp()
                self.setup_asha()
                arrange()
                response = self.client().delete("/v1/me")
                self.assertEqual((response.status_code, response.json()["error"]), (503, "JOB_CHECK_UNAVAILABLE"))
                self.nothing_was_deleted()

    def test_a_person_with_no_jobs_to_protect_is_never_held_up_by_the_coordinator(self):
        self.make_org("asha@example.com")  # an empty team, no jobs
        self.coordinator.down = True
        self.assertEqual(self.client().delete("/v1/me").status_code, 202)
        self.assertEqual(self.coordinator.calls, [])

    def test_leaving_a_shared_team_is_not_held_up_by_that_teams_running_job(self):
        org = self.make_org("asha@example.com")
        self.client().post(f"/v1/orgs/{org}/members", json={"email": "ravi@example.com", "role": "owner"})
        with Session(self.engine) as s:
            s.add(JobOwner(job_id="job-1", org_id=org))
            s.commit()
        self.coordinator.states["job-1"] = "RUNNING"
        self.assertEqual(self.client().delete("/v1/me").status_code, 202)  # the team stays, so its job is safe
        self.assertEqual(self.coordinator.calls, [])

    def test_the_job_id_is_quoted_when_the_coordinator_is_asked(self):
        org = self.make_org("asha@example.com")
        with Session(self.engine) as s:
            s.add(JobOwner(job_id="a/b c", org_id=org))
            s.commit()
        self.client().delete("/v1/me")
        self.assertEqual(self.coordinator.calls, [("GET", "/jobs/a%2Fb%20c")])

    def test_asking_twice_does_not_erase_twice(self):
        self.setup_asha()
        uid = self.user_id("asha@example.com")
        with Session(self.engine) as s:
            first = privacy.request_deletion(s, uid)
            again = privacy.request_deletion(s, uid)
            self.assertEqual(first.id, again.id)
            self.assertEqual(len(privacy.pending_tasks(s)), 2)

    def test_the_same_email_can_sign_up_again_as_a_new_empty_account(self):
        self.setup_asha()
        old_id = self.user_id("asha@example.com")
        self.client().delete("/v1/me")
        self.clients.pop("asha@example.com")
        fresh = self.client("asha@example.com")
        me = fresh.get("/v1/me").json()
        self.assertEqual((me["email"], me["orgs"]), ("asha@example.com", []))
        self.assertNotEqual(self.user_id("asha@example.com"), old_id)

    def test_an_unused_sign_in_link_dies_with_the_account(self):
        self.client()
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            TestClient(self.app).post("/v1/auth/email/start", json={"email": "asha@example.com"})
        token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
        self.client().delete("/v1/me")
        self.assertEqual(self.count(LoginToken), 0)
        self.assertEqual(TestClient(self.app).post("/v1/auth/email/verify", json={"token": token}).status_code, 401)

    def test_other_people_and_teams_are_untouched(self):
        self.setup_asha()
        other = self.make_org("ravi@example.com", "Ravi Co")
        with Session(self.engine) as s:
            s.add(JobOwner(job_id="job-9", org_id=other))
            s.commit()
        self.client().delete("/v1/me")
        self.assertEqual(self.client("ravi@example.com").get("/v1/me").json()["orgs"][0]["name"], "Ravi Co")
        self.assertEqual(self.count(JobOwner, JobOwner.org_id == other), 1)
        self.assertEqual(self.count(ApiKey), 0)

    def test_a_keys_made_in_someone_elses_team_stay_but_no_longer_lead_to_a_person(self):
        org = self.make_org("ravi@example.com", "Ravi Co")
        self.client("ravi@example.com").post(f"/v1/orgs/{org}/members", json={"email": "asha@example.com", "role": "admin"})
        asha = self.client("asha@example.com")
        asha.post(f"/v1/orgs/{org}/api-keys", json={"name": "asha's key", "mode": "test"})
        asha.delete("/v1/me")
        self.assertEqual(self.count(ApiKey), 1)  # the team still owns its key
        with Session(self.engine) as s:
            self.assertEqual(s.scalar(select(func_count())), 1)

    def test_the_deletion_record_holds_no_personal_data(self):
        self.setup_asha()
        self.client().delete("/v1/me")
        with Session(self.engine) as s:
            row = s.scalar(select(privacy.DeletionRequest))
            dumped = json.dumps({"user": row.user_id, "summary": row.summary, "status": row.status})
        self.assertNotIn("asha", dumped)
        self.assertNotIn("@", dumped)
        self.assertEqual(row.summary, {"teams_erased": 1, "teams_left": 0, "erasure_tasks": 2})


def func_count():
    from sqlalchemy import func

    return func.count(ApiKey.id)


class ReceiptTests(Base):
    INTERNAL = {"X-Internal-Token": "internal-test-token"}

    def make_app(self, *, status_limit=20):
        settings = Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False,
                            internal_token="internal-test-token", deletion_status_checks_per_visitor=status_limit,
                            razorpay_key_id="rzp_test_abc", razorpay_key_secret="s", razorpay_webhook_secret="w", razorpay_plan_starter="plan_s", razorpay_plan_business="plan_b")
        self.app = create_app(settings)
        self.gateway = FakeSubscriptions()
        self.app.state.plans.gateway = self.gateway
        self.coordinator = FakeCoordinator()
        self.app.state.coordinator_get = self.coordinator
        self.engine = self.app.state.engine
        self.clients = {}

    def setUp(self):
        self.make_app()

    def setup_with_jobs(self, email="asha@example.com", name="Asha Traders", jobs=("job-1", "job-2")):
        org = self.make_org(email, name)
        with Session(self.engine) as s:
            s.add_all([JobOwner(job_id=j, org_id=org) for j in jobs])
            s.commit()
        return org

    def status(self, receipt, client=None):
        return (client or TestClient(self.app)).post("/v1/account-deletions/status", json={"receipt": receipt})

    def test_scheduled_then_done_and_only_safe_fields_are_returned(self):
        self.setup_with_jobs()
        deleted = self.client().delete("/v1/me")
        self.assertEqual(deleted.status_code, 202)
        self.assertEqual(deleted.headers.get("cache-control"), "no-store")
        receipt = deleted.json()["receipt"]
        # 32 base32 chars = 160 random bits, formatted as 8 groups of 4 for copying.
        self.assertRegex(receipt, r"^[A-Z2-7]{4}(-[A-Z2-7]{4}){7}$")

        anon = TestClient(self.app)
        first = self.status(receipt, anon)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.headers.get("cache-control"), "no-store")
        self.assertEqual(set(first.json()), {"status", "requested_at", "completed_at"})
        self.assertEqual((first.json()["status"], first.json()["completed_at"]), ("scheduled", None))
        dumped = json.dumps(first.json()).lower()
        for hidden in ("asha", "example.com", "traders", "job-1", "job-2", "due_by", "receipt", "erasure_tasks", "count"):
            self.assertNotIn(hidden, dumped)

        # Copying lowercase or with spaces instead of hyphens still works.
        self.assertEqual(self.status("  " + receipt.lower().replace("-", " ") + "\n", anon).status_code, 200)

        # Finishing one of two tasks stays scheduled (never done while one waits).
        tasks = anon.get("/internal/erasure/tasks", headers=self.INTERNAL).json()
        self.assertEqual(len(tasks), 2)
        anon.post(f"/internal/erasure/tasks/{tasks[0]['id']}/complete", headers=self.INTERNAL)
        mid = self.status(receipt, anon).json()
        self.assertEqual((mid["status"], mid["completed_at"]), ("scheduled", None))

        # Finishing the last task moves it to done with a finish time.
        anon.post(f"/internal/erasure/tasks/{tasks[1]['id']}/complete", headers=self.INTERNAL)
        done = self.status(receipt, anon).json()
        self.assertEqual(set(done), {"status", "requested_at", "completed_at"})
        self.assertEqual(done["status"], "done")
        self.assertIsNotNone(done["completed_at"])

    def test_a_deletion_with_no_erasure_tasks_is_done_at_once(self):
        self.client("solo@example.com")
        receipt = self.client("solo@example.com").delete("/v1/me").json()["receipt"]
        body = self.status(receipt).json()
        self.assertEqual(body["status"], "done")
        self.assertIsNotNone(body["completed_at"])

    def test_a_failed_or_waiting_or_overdue_erasure_is_never_done(self):
        self.setup_with_jobs(jobs=("job-1",))
        receipt = self.client().delete("/v1/me").json()["receipt"]
        anon = TestClient(self.app)
        task_id = anon.get("/internal/erasure/tasks", headers=self.INTERNAL).json()[0]["id"]

        # Internal failure keeps status PENDING and increments attempts.
        self.assertEqual(anon.post(f"/internal/erasure/tasks/{task_id}/failed", headers=self.INTERNAL).json()["attempts"], 1)
        body = self.status(receipt, anon).json()
        self.assertEqual((body["status"], body["completed_at"]), ("needs_attention", None))

        # Even if DeletionRequest.status were marked DONE, a task not DONE prevents "done".
        with Session(self.engine) as s:
            row = s.scalar(select(privacy.DeletionRequest))
            row.status = privacy.DONE
            row.completed_at = datetime.now(timezone.utc)
            task = s.get(privacy.ErasureTask, task_id)
            task.status = "FAILED"
            s.commit()
        body = self.status(receipt, anon).json()
        self.assertEqual((body["status"], body["completed_at"]), ("needs_attention", None))

        # Reset to a normal pending task that is past its 30-day deadline -> needs_attention.
        with Session(self.engine) as s:
            row = s.scalar(select(privacy.DeletionRequest))
            row.status = privacy.SCHEDULED
            row.completed_at = None
            row.due_at = datetime.now(timezone.utc) - timedelta(days=1)
            task = s.get(privacy.ErasureTask, task_id)
            task.status = privacy.PENDING
            task.attempts = 0
            s.commit()
        self.assertEqual(self.status(receipt, anon).json()["status"], "needs_attention")

        # Once the task finishes, the deletion is done.
        anon.post(f"/internal/erasure/tasks/{task_id}/complete", headers=self.INTERNAL)
        done = self.status(receipt, anon).json()
        self.assertEqual(done["status"], "done")
        self.assertIsNotNone(done["completed_at"])

    def test_wrong_malformed_and_expired_codes_give_identical_404(self):
        self.client("old@example.com")
        expired = self.client("old@example.com").delete("/v1/me").json()["receipt"]
        # Still works just before 90 days.
        with Session(self.engine) as s:
            row = s.scalar(select(privacy.DeletionRequest))
            row.completed_at = datetime.now(timezone.utc) - timedelta(days=89, hours=23)
            s.commit()
        self.assertEqual(self.status(expired).status_code, 200)
        # Stops working at 90 days.
        with Session(self.engine) as s:
            row = s.scalar(select(privacy.DeletionRequest))
            row.completed_at = datetime.now(timezone.utc) - timedelta(days=90, seconds=1)
            s.commit()

        other_valid, _ = privacy._new_receipt()
        cases = [other_valid, expired, "", "   ", "not-a-code", "0" * 32, "A" * 31, "A" * 500, 12345, None, ["code"]]
        anon = TestClient(self.app)
        answers = []
        for value in cases:
            with self.subTest(value=repr(value)[:40]):
                res = self.status(value, anon)
                self.assertEqual(res.status_code, 404)
                answers.append(res.json())
        self.assertEqual(len({json.dumps(a, sort_keys=True) for a in answers}), 1)

    def test_the_erasure_task_poll_clears_only_expired_finished_receipts(self):
        self.client("expired@example.com")
        expired = self.client("expired@example.com").delete("/v1/me").json()["receipt"]
        self.client("recent@example.com")
        recent = self.client("recent@example.com").delete("/v1/me").json()["receipt"]
        self.setup_with_jobs("pending@example.com", "Pending Co", jobs=("job-p",))
        pending = self.client("pending@example.com").delete("/v1/me").json()["receipt"]

        with Session(self.engine) as s:
            rows = list(s.scalars(select(privacy.DeletionRequest)))
            expired_row = next(r for r in rows if r.receipt_hash == privacy._receipt_hash(privacy._normalise_receipt(expired)))
            recent_row = next(r for r in rows if r.receipt_hash == privacy._receipt_hash(privacy._normalise_receipt(recent)))
            expired_row.completed_at = datetime.now(timezone.utc) - timedelta(days=91)
            recent_row.completed_at = datetime.now(timezone.utc) - timedelta(days=10)
            expired_id, recent_id = expired_row.id, recent_row.id
            s.commit()

        anon = TestClient(self.app)
        listed = anon.get("/internal/erasure/tasks", headers=self.INTERNAL)
        self.assertEqual(listed.status_code, 200)
        self.assertEqual([t["ref"] for t in listed.json()], ["job-p"])
        with Session(self.engine) as s:
            self.assertIsNone(s.get(privacy.DeletionRequest, expired_id).receipt_hash)
            self.assertIsNotNone(s.get(privacy.DeletionRequest, recent_id).receipt_hash)
            self.assertEqual(self.count(privacy.DeletionRequest), 3)  # deletion records remain
        self.assertEqual(self.status(expired, anon).status_code, 404)
        self.assertEqual(self.status(recent, anon).status_code, 200)
        self.assertEqual(self.status(pending, anon).status_code, 200)

    def test_status_checks_are_rate_limited(self):
        self.make_app(status_limit=2)
        self.client("asha@example.com")
        receipt = self.client("asha@example.com").delete("/v1/me").json()["receipt"]
        anon = TestClient(self.app)
        first = self.status(receipt, anon)
        second = self.status("not-a-code", anon)
        third = self.status(receipt, anon)
        self.assertEqual((first.status_code, second.status_code, third.status_code), (200, 404, 429))
        self.assertEqual(third.headers.get("retry-after"), "600")
        self.assertEqual(third.json()["error"], "RATE_LIMITED")

    def test_delete_twice_does_not_break_or_reveal_an_old_code(self):
        self.setup_with_jobs()
        uid = self.user_id("asha@example.com")
        with Session(self.engine) as s:
            first_row, first_code = privacy.request_deletion_with_receipt(s, uid)
            saved_hash = first_row.receipt_hash
            second_row, second_code = privacy.request_deletion_with_receipt(s, uid)
            self.assertEqual(first_row.id, second_row.id)
            self.assertIsNotNone(first_code)
            self.assertIsNone(second_code)
            self.assertEqual(second_row.receipt_hash, saved_hash)
            self.assertEqual(len(privacy.pending_tasks(s)), 2)

        # Through HTTP, the first delete signs the person out, so a second delete is 401.
        ravi = self.client("ravi@example.com")
        self.assertEqual(ravi.delete("/v1/me").status_code, 202)
        self.assertEqual(ravi.delete("/v1/me").status_code, 401)

    def test_the_code_is_never_stored_in_plain_or_logged(self):
        self.setup_with_jobs()
        with self.assertLogs("ekido.request", level="INFO") as req_logs:
            deleted = self.client().delete("/v1/me")
            receipt = deleted.json()["receipt"]
            raw = receipt.replace("-", "")
            self.assertEqual(self.status(receipt).status_code, 200)
            self.assertEqual(self.status("wrong-" + receipt).status_code, 404)

        combined_logs = "\n".join(req_logs.output)
        self.assertNotIn(receipt, combined_logs)
        self.assertNotIn(raw, combined_logs)
        self.assertNotIn(receipt.lower(), combined_logs)

        with Session(self.engine) as s:
            row = s.scalar(select(privacy.DeletionRequest))
            self.assertEqual(row.receipt_hash, privacy._receipt_hash(raw))
            dumped = json.dumps({"id": row.id, "user_id": row.user_id, "summary": row.summary, "receipt_hash": row.receipt_hash})
            self.assertNotIn(receipt, dumped)
            self.assertNotIn(raw, dumped)

    def test_another_persons_code_shows_only_their_deletion_state_without_identity(self):
        self.setup_with_jobs("asha@example.com", "Asha Traders", jobs=("job-a",))
        self.client("ravi@example.com")
        asha_receipt = self.client("asha@example.com").delete("/v1/me").json()["receipt"]
        ravi_receipt = self.client("ravi@example.com").delete("/v1/me").json()["receipt"]
        self.assertNotEqual(asha_receipt, ravi_receipt)
        asha_view = self.status(asha_receipt, TestClient(self.app)).json()
        ravi_view = self.status(ravi_receipt, TestClient(self.app)).json()
        self.assertEqual(asha_view["status"], "scheduled")
        self.assertEqual(ravi_view["status"], "done")
        for forbidden in ("asha", "ravi", "traders", "job-a"):
            self.assertNotIn(forbidden, json.dumps(asha_view).lower())
            self.assertNotIn(forbidden, json.dumps(ravi_view).lower())

    def test_migration_0020_runs_up_and_down_on_a_table_with_rows(self):
        import importlib.util
        import sys
        from pathlib import Path
        from unittest.mock import patch

        from sqlalchemy import create_engine, inspect, text

        path = Path(__file__).resolve().parents[1] / "alembic/versions/0020_deletion_receipt.py"
        spec = importlib.util.spec_from_file_location("m0020", path)
        module = importlib.util.module_from_spec(spec)
        engine = create_engine("sqlite://")
        with engine.begin() as conn:
            conn.execute(text(
                "CREATE TABLE deletion_requests (id VARCHAR(36) PRIMARY KEY, created_at DATETIME NOT NULL, user_id VARCHAR(36) NOT NULL, "
                "due_at DATETIME NOT NULL, completed_at DATETIME, status VARCHAR(12) NOT NULL, summary JSON NOT NULL)"
            ))
            conn.execute(text(
                "INSERT INTO deletion_requests VALUES ('d1', '2026-01-01 00:00:00', 'u1', '2026-01-31 00:00:00', NULL, 'SCHEDULED', '{}')"
            ))
            conn.execute(text(
                "INSERT INTO deletion_requests VALUES ('d2', '2026-01-02 00:00:00', 'u2', '2026-02-01 00:00:00', '2026-01-03 00:00:00', 'DONE', '{}')"
            ))

            class FakeOp:
                def add_column(self, table, col):
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col.name} VARCHAR(64)"))

                def create_index(self, name, table, cols, unique=False):
                    u = "UNIQUE " if unique else ""
                    conn.execute(text(f"CREATE {u}INDEX {name} ON {table} ({', '.join(cols)})"))

                def drop_index(self, name, table_name=None):
                    conn.execute(text(f"DROP INDEX {name}"))

                def drop_column(self, table, name):
                    conn.execute(text(f"ALTER TABLE {table} DROP COLUMN {name}"))

            with patch.dict(sys.modules, {"alembic": type("A", (), {"op": FakeOp()})()}):
                spec.loader.exec_module(module)
                module.upgrade()
                self.assertIn("receipt_hash", [c["name"] for c in inspect(conn).get_columns("deletion_requests")])
                self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM deletion_requests WHERE receipt_hash IS NULL")).scalar(), 2)
                module.downgrade()
                self.assertNotIn("receipt_hash", [c["name"] for c in inspect(conn).get_columns("deletion_requests")])
                self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM deletion_requests")).scalar(), 2)


if __name__ == "__main__":
    unittest.main()
