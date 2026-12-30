"""The lock on the admin area, tried the way someone who wants to get in would try it."""
import json
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from datetime import timedelta
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from ekido_platform import admin_lock, v1_admin
from ekido_platform.accounts import ApiKey, Org, UserEmail, WebSession
from ekido_platform.main import Settings, create_app
from ekido_platform.models import utcnow
from ekido_platform.v1_accounts import LogEmail
from tests.soft_passkey import Admin, SoftPasskey

SITE = "https://ekido.example"
OWNER, OTHER = "piyush@example.com", "arvind@example.com"
SWITCH = "/v1/admin/switches/orders"


class Base(unittest.TestCase):
    def setUp(self):
        self.notices = []
        patch = mock.patch.object(LogEmail, "send_notice", lambda _, email, subject, text: self.notices.append((email, subject)))
        patch.start()
        self.addCleanup(patch.stop)
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False,
                                       admin_emails=[OWNER, OTHER], sign_in_emails_per_visitor=1000))
        self.client = self.browser(OWNER)
        self.admin = Admin(self.client, SITE, OWNER)

    def browser(self, email):
        client = TestClient(self.app)
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            client.post("/v1/auth/email/start", json={"email": email})
        token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
        self.assertEqual(client.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)
        return client

    def refused(self, response, code, status=403):
        self.assertEqual((response.status_code, response.json().get("error")), (status, code))

    def setup_code(self, email=OWNER):
        with Session(self.app.state.engine) as session:
            return admin_lock.make_setup_code(session, email)

    def later(self, **delta):
        moment = utcnow() + timedelta(**delta)
        return mock.patch.multiple("ekido_platform.admin_lock", utcnow=lambda: moment)


class TheDoor(Base):
    def test_a_mailbox_alone_opens_nothing(self):
        self.assertEqual(self.client.get("/v1/admin/lock").json(), {"state": "new", "email": OWNER, "passkeys": []})
        for path in ("orgs", "people", "orders", "audit", "overview", "switches", "phones", "providers"):
            self.refused(self.client.get(f"/v1/admin/{path}"), "ADMIN_LOCKED")
        self.refused(self.admin.post("/setup/options", {"setup_code": ""}), "SETUP_CODE_WRONG")
        self.refused(self.admin.post("/passkeys/options"), "ADMIN_LOCKED")

    def test_every_admin_route_is_shut_and_every_change_needs_the_passkey_again(self):
        """Read from the router itself, so a route added later can't be forgotten."""
        lock_router, guard = __import__("ekido_platform.v1_admin_lock", fromlist=["x"]).build_admin_lock(self.app.state.engine, self.app.state.principal, [OWNER], SITE, print, "c")
        router = v1_admin.build_admin_router(self.app.state.engine, guard, None, devices=None, stop_run=None, forget_callers=None)
        self.assertGreater(len(router.routes), 20)
        for route in router.routes:
            uses = {d.call for d in route.dependant.dependencies}
            self.assertIn(guard.inside if route.methods == {"GET"} else guard.confirmed, uses, f"{route.methods} {route.path}")

    def test_a_new_passkey_is_p256_or_rsa_because_windows_cannot_sign_with_p384(self):
        asked = self.admin.post("/setup/options", {"setup_code": self.setup_code()}).json()
        self.assertEqual([kind["alg"] for kind in asked["options"]["pubKeyCredParams"]], [-7, -257])

    def test_the_setup_code_adds_one_passkey_and_opens(self):
        self.assertEqual(self.admin.set_up().json(), {"state": "open"})
        self.assertEqual(self.client.get("/v1/admin/orgs").status_code, 200)
        state = self.client.get("/v1/admin/lock").json()
        self.assertEqual((state["state"], [k["name"] for k in state["passkeys"]]), ("open", ["Test"]))
        self.assertEqual([email for email, _ in self.notices], [OWNER])

    def test_a_setup_code_works_once_for_its_own_person_for_a_short_time(self):
        code = self.setup_code()
        asked = self.admin.post("/setup/options", {"setup_code": code.lower().replace("-", " ")}).json()
        self.assertEqual(self.admin.post("/setup", {"challenge_id": asked["challenge_id"], "credential": self.admin.passkey.create(asked["options"]), "setup_code": code}).status_code, 200)
        self.refused(self.admin.post("/setup/options", {"setup_code": code}), "SETUP_CODE_WRONG")
        other = Admin(self.browser(OTHER), SITE, OTHER)
        self.refused(other.post("/setup/options", {"setup_code": self.setup_code()}), "SETUP_CODE_WRONG")
        late = self.setup_code()
        with self.later(minutes=16):
            self.refused(self.admin.post("/setup/options", {"setup_code": late}), "SETUP_CODE_WRONG")

    def test_four_mistakes_still_allow_setup(self):
        code = self.setup_code()
        for _ in range(4):
            self.refused(self.admin.post("/setup/options", {"setup_code": "wrong"}), "SETUP_CODE_WRONG")
        asked = self.admin.post("/setup/options", {"setup_code": code}).json()
        answer = self.admin.post("/setup", {"challenge_id": asked["challenge_id"], "credential": self.admin.passkey.create(asked["options"]), "setup_code": code})
        self.assertEqual(answer.status_code, 200)

    def test_parallel_guesses_share_five_tries(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = create_engine(f"sqlite:///{folder}/setup.db")
            admin_lock.AdminSetupCode.__table__.create(engine)
            with Session(engine) as session:
                code = admin_lock.make_setup_code(session, OWNER)
            ready = threading.Barrier(2)

            def guess():
                with Session(engine) as session:
                    ready.wait(timeout=5)
                    for _ in range(5):
                        with self.assertRaises(admin_lock.AccountError):
                            admin_lock.check_setup_code(session, OWNER, "wrong")

            try:
                with mock.patch.object(admin_lock.secrets, "compare_digest", wraps=admin_lock.secrets.compare_digest) as compare:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        futures = [pool.submit(guess) for _ in range(2)]
                        for future in futures:
                            future.result()
                    self.assertEqual(compare.call_count, 5)
                with Session(engine) as session, self.assertRaises(admin_lock.AccountError):
                    admin_lock.check_setup_code(session, OWNER, code)
            finally:
                engine.dispose()

    def test_guessing_a_setup_code_stops_it(self):
        code = self.setup_code()
        for _ in range(admin_lock.SETUP_TRIES):
            self.refused(self.admin.post("/setup/options", {"setup_code": "AAAAA-AAAAA-AAAAA-AAAAA"}), "SETUP_CODE_WRONG")
        self.refused(self.admin.post("/setup/options", {"setup_code": code}), "SETUP_CODE_WRONG")

    def test_the_wrong_kind_of_passkey_is_refused(self):
        for bad in (SoftPasskey("https://ekido.example.evil.com"), SoftPasskey(SITE, verified=False)):  # a copy of the site; no fingerprint or PIN
            self.refused(self.admin.set_up(bad), "PASSKEY_REFUSED")
            self.refused(self.client.get("/v1/admin/orgs"), "ADMIN_LOCKED")

    def test_only_a_known_passkey_opens(self):
        self.admin.set_up()
        self.admin.post("/shut")
        self.refused(self.client.get("/v1/admin/orgs"), "ADMIN_LOCKED")
        self.refused(self.admin.open(SoftPasskey(SITE)), "PASSKEY_REFUSED")
        forged = SoftPasskey(SITE)
        forged.id = self.admin.passkey.id  # the right name with another key
        self.refused(self.admin.open(forged), "PASSKEY_REFUSED")
        fake_site = self.admin.passkey
        fake_site.site = "https://ekld0.example"
        self.refused(self.admin.open(), "PASSKEY_REFUSED")
        fake_site.site = SITE
        self.assertEqual(self.admin.open().json(), {"state": "open"})

    def test_an_answer_works_once(self):
        self.admin.set_up()
        asked = self.admin.post("/open/options").json()
        answer = {"challenge_id": asked["challenge_id"], "credential": self.admin.passkey.get(asked["options"])}
        self.assertEqual(self.admin.post("/open", answer).status_code, 200)
        self.admin.post("/shut")
        self.refused(self.admin.post("/open", answer), "PASSKEY_EXPIRED")
        asked = self.admin.post("/open/options").json()
        with self.later(minutes=4):
            self.refused(self.admin.post("/open", {"challenge_id": asked["challenge_id"], "credential": self.admin.passkey.get(asked["options"])}), "PASSKEY_EXPIRED")

    def test_a_copied_passkey_is_noticed(self):
        self.admin.set_up()
        self.admin.open()
        self.admin.passkey.count = 0  # a copy that is behind the real one
        self.refused(self.admin.open(), "PASSKEY_REFUSED")

    def test_it_is_open_only_for_the_browser_that_opened_it_and_shuts_by_itself(self):
        self.admin.set_up()
        self.refused(self.browser(OWNER).get("/v1/admin/orgs"), "ADMIN_LOCKED")  # the same person's other session
        with self.later(minutes=16):
            self.refused(self.client.get("/v1/admin/orgs"), "ADMIN_LOCKED")
        with Session(self.app.state.engine) as session:
            session.scalar(select(admin_lock.AdminOpen)).seen_at = utcnow() + timedelta(hours=5)  # busy all the time
            session.commit()
        with self.later(hours=4, minutes=1):
            self.refused(self.client.get("/v1/admin/orgs"), "ADMIN_LOCKED")

    def test_a_question_made_for_one_browser_is_useless_in_another(self):
        self.admin.set_up()
        asked = self.admin.post("/open/options").json()
        other = Admin(self.browser(OWNER), SITE, OWNER)
        self.refused(other.post("/open", {"challenge_id": asked["challenge_id"], "credential": self.admin.passkey.get(asked["options"])}), "PASSKEY_EXPIRED")

    def test_signing_out_or_leaving_the_list_shuts_it(self):
        self.admin.set_up()
        with Session(self.app.state.engine) as session:
            for row in session.scalars(select(WebSession)):
                row.revoked_at = utcnow()
            session.commit()
        self.assertEqual(self.client.get("/v1/admin/orgs").status_code, 401)
        stranger = Admin(self.browser("someone@example.com"), SITE, "someone@example.com")
        self.assertEqual(stranger.client.get("/v1/admin/lock").status_code, 404)
        self.assertEqual(stranger.post("/open/options").status_code, 404)

    def test_another_site_cannot_use_the_open_door(self):
        self.admin.set_up()
        self.admin.headers = {"Origin": "https://evil.example"}
        self.refused(self.admin.post("/shut"), "BAD_ORIGIN")
        self.refused(self.client.put(SWITCH, json={"paused": True}, headers=self.admin.headers), "BAD_ORIGIN")

    def test_asking_again_and_again_is_stopped(self):
        self.admin.set_up()
        with mock.patch.object(admin_lock, "CHALLENGES_PER_HOUR", 3):
            self.admin.post("/open/options")
            self.admin.post("/open/options")
            self.refused(self.admin.post("/open/options"), "RATE_LIMITED", 429)

    def test_without_the_library_it_stays_shut_and_the_rest_works(self):
        with mock.patch.dict("sys.modules", {"webauthn": None}):
            self.refused(self.admin.post("/setup/options", {"setup_code": self.setup_code()}), "ADMIN_UNAVAILABLE", 503)
            self.refused(self.client.get("/v1/admin/orgs"), "ADMIN_LOCKED")
            self.assertEqual(self.client.get("/v1/me").status_code, 200)


class Changes(Base):
    def setUp(self):
        super().setUp()
        self.admin.set_up()

    def test_being_inside_is_not_enough_to_change_something(self):
        self.refused(self.client.put(SWITCH, json={"paused": True}, headers=self.admin.headers), "CONFIRM_NEEDED")
        for junk in ("x", "[]", "{}", '{"challenge_id": 1, "credential": {}}', "9" * 9000):
            self.refused(self.client.put(SWITCH, json={"paused": True}, headers={**self.admin.headers, "X-Ekido-Confirm": junk}), "CONFIRM_NEEDED")
        self.assertEqual([s["paused"] for s in self.client.get("/v1/admin/switches").json()], [False] * 4)

    def test_what_was_confirmed_is_what_runs(self):
        body, headers = json.dumps({"paused": True}), {**self.admin.headers, "Content-Type": "application/json"}

        def send(confirmed, sent):
            return self.client.request(sent[0], sent[1], content=sent[2], headers={**headers, "X-Ekido-Confirm": self.admin.confirmation(*confirmed)})

        asked = ("PUT", SWITCH, body)
        for sent in (("PUT", "/v1/admin/switches/sign_ups", body), ("PUT", SWITCH, json.dumps({"paused": False})), ("PUT", SWITCH, body + " ")):
            self.refused(send(asked, sent), "PASSKEY_EXPIRED")
        self.assertEqual(send(asked, asked).json(), {"name": "orders", "paused": True})
        again = self.admin.confirmation(*asked)
        for status in (200, 403):  # the second time the same confirmation is worth nothing
            self.assertEqual(self.client.request(*asked[:2], content=body, headers={**headers, "X-Ekido-Confirm": again}).status_code, status)

    def test_opening_and_confirming_are_different_things(self):
        asked = self.admin.post("/open/options").json()
        header = json.dumps({"challenge_id": asked["challenge_id"], "credential": self.admin.passkey.get(asked["options"])})
        self.refused(self.client.put(SWITCH, json={"paused": True}, headers={**self.admin.headers, "X-Ekido-Confirm": header}), "PASSKEY_EXPIRED")

    def test_a_second_passkey_and_removing_one(self):
        first = self.client.get("/v1/admin/lock").json()["passkeys"][0]["id"]
        self.refused(self.admin.change("DELETE", f"/v1/admin/lock/passkeys/{first}"), "LAST_PASSKEY", 409)
        self.refused(self.admin.post("/passkeys/options"), "CONFIRM_NEEDED")
        asked = self.admin.change("POST", "/v1/admin/lock/passkeys/options").json()
        phone = SoftPasskey(SITE)
        added = self.admin.post("/passkeys", {"challenge_id": asked["challenge_id"], "credential": phone.create(asked["options"]), "name": "Phone"})
        self.assertEqual((added.status_code, added.json()["name"]), (200, "Phone"))
        self.assertEqual(self.admin.change("DELETE", f"/v1/admin/lock/passkeys/{first}").status_code, 200)
        self.refused(self.client.get("/v1/admin/orgs"), "ADMIN_LOCKED")  # it was the one that had opened the door
        self.refused(self.admin.open(), "PASSKEY_REFUSED")
        self.assertEqual(self.admin.open(phone).status_code, 200)
        self.assertEqual(len(self.notices), 3)

    def test_everything_is_written_down(self):
        self.admin.change("PUT", SWITCH, {"paused": True})
        self.admin.open(SoftPasskey(SITE))
        seen = [(a["action"], a["target"], a["outcome"], a["email"]) for a in self.client.get("/v1/admin/audit").json()]
        self.assertEqual(seen[:2], [("admin.open", "", "refused", OWNER), ("switch", "orders", "done", OWNER)])
        self.assertEqual(self.client.get("/v1/admin/overview").json()["refused_today"], 1)


class Controls(Base):
    def setUp(self):
        super().setUp()
        self.admin.set_up()
        self.team = self.browser("asha@example.com")
        self.org = self.team.post("/v1/orgs", json={"name": "Asha Traders"}, headers={"Origin": SITE}).json()["org_id"]
        self.key = self.team.post(f"/v1/orgs/{self.org}/api-keys", json={"name": "k", "mode": "test"}, headers={"Origin": SITE}).json()

    def with_key(self):
        return self.client.get(f"/v1/orgs/{self.org}", headers={"Authorization": f"Bearer {self.key['secret']}"}).status_code

    def test_pausing_a_team_stops_its_keys_and_new_work_until_it_is_undone(self):
        path = f"/v1/admin/orgs/{self.org}/pause"
        self.assertEqual(self.with_key(), 200)
        self.assertEqual(self.admin.change("PUT", path, {"paused": True}).json(), {"org_id": self.org, "paused": True})
        self.assertEqual(self.with_key(), 401)
        self.refused(self.team.post(f"/v1/orgs/{self.org}/quotes", json={"dataset_id": "x"}, headers={"Origin": SITE}), "TEAM_PAUSED")
        self.assertEqual(self.client.get("/v1/admin/overview").json()["teams_paused"], 1)
        self.admin.change("PUT", path, {"paused": False})
        self.assertEqual(self.with_key(), 200)
        self.assertEqual(self.admin.change("PUT", "/v1/admin/orgs/org_nope/pause", {"paused": True}).status_code, 404)

    def test_revoking_one_key(self):
        with Session(self.app.state.engine) as session:
            key_id = session.scalar(select(ApiKey.id))
        self.assertEqual(self.admin.change("DELETE", f"/v1/admin/orgs/org_nope/api-keys/{key_id}").status_code, 404)
        self.assertEqual(self.admin.change("DELETE", f"/v1/admin/orgs/{self.org}/api-keys/{key_id}").status_code, 200)
        self.assertEqual(self.with_key(), 401)

    def test_signing_a_person_out_everywhere(self):
        person = next(p for p in self.client.get("/v1/admin/people").json() if p["email"] == "asha@example.com")
        self.assertEqual((person["teams"], person["sessions"]), (["Asha Traders"], 1))
        self.assertEqual(self.admin.change("POST", f"/v1/admin/people/{person['user_id']}/sign-out").json()["sessions_ended"], 1)
        self.assertEqual(self.team.get("/v1/me").status_code, 401)

    def test_paused_sign_ups_let_known_people_in_and_keep_the_link(self):
        self.admin.change("PUT", "/v1/admin/switches/sign_ups", {"paused": True})
        self.browser("asha@example.com")
        client = TestClient(self.app)
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            client.post("/v1/auth/email/start", json={"email": "new@example.com"})
        token = {"token": re.search(r"token=([\w-]+)", logs.output[-1]).group(1)}
        self.refused(client.post("/v1/auth/email/verify", json=token), "PAUSED", 503)
        with Session(self.app.state.engine) as session:
            self.assertIsNone(session.scalar(select(UserEmail).where(UserEmail.email == "new@example.com")))
        self.admin.change("PUT", "/v1/admin/switches/sign_ups", {"paused": False})
        self.assertEqual(client.post("/v1/auth/email/verify", json=token).status_code, 200)
        self.assertEqual(self.admin.change("PUT", "/v1/admin/switches/nonsense", {"paused": True}).status_code, 404)

    def test_phones_are_listed_invited_and_blocked_by_the_phone_service(self):
        calls, phone = [], "7f1f5a30-9b67-4d58-a4b3-0a1f3c1e2d11"

        def devices(method, path, body):
            calls.append((method, path))
            return {"/internal/devices": (200, {"devices": [{"device_id": phone}]}), "/internal/invites": (201, {"invite": "secret-invite", "expires_in_hours": 48})}.get(path, (204, None))

        self.app.state.devices_call = devices
        self.assertEqual(self.client.get("/v1/admin/phones").json(), [{"device_id": phone}])
        self.assertEqual(self.admin.change("POST", "/v1/admin/phones/invites").json()["invite"], "secret-invite")
        self.assertEqual(self.admin.change("POST", f"/v1/admin/phones/{phone}/block").json()["blocked"], True)
        self.assertEqual(self.admin.change("POST", "/v1/admin/phones/..%2Fruns/block").status_code // 100, 4)
        self.assertEqual(calls, [("GET", "/internal/devices"), ("POST", "/internal/invites"), ("POST", f"/internal/devices/{phone}/block")])
        self.assertNotIn("secret-invite", json.dumps(self.client.get("/v1/admin/audit").json()))
        self.app.state.devices_call = mock.Mock(side_effect=OSError)
        self.refused(self.client.get("/v1/admin/phones"), "DEVICES_UNAVAILABLE", 503)

    def test_stopping_a_bulk_run(self):
        from ekido_platform.v1_bulk_runs import QUOTED, BulkRun

        with Session(self.app.state.engine) as session:
            run = BulkRun(org_id=self.org, model_id="m", file_name="a.csv", status=QUOTED, rows_total=2, rows_done=0, price_paise=1, gst_paise=0, rows=["a", "b"])
            session.add(run)
            session.commit()
            run_id = run.id
        self.assertEqual([(r["run_id"], r["team"]) for r in self.client.get("/v1/admin/bulk-runs").json()], [(run_id, "Asha Traders")])
        self.assertEqual(self.admin.change("POST", f"/v1/admin/bulk-runs/{run_id}/stop").json(), {"run_id": run_id, "status": "cancelled"})
        self.refused(self.admin.change("POST", f"/v1/admin/bulk-runs/{run_id}/stop"), "NOT_READY", 409)


class SignInEmails(unittest.TestCase):
    def test_one_visitor_cannot_mail_many_addresses(self):
        app = create_app(Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], sign_in_emails_per_visitor=2))
        client = TestClient(app)
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING"):
            codes = [client.post("/v1/auth/email/start", json={"email": f"p{i}@example.com"}).status_code for i in range(3)]
        self.assertEqual(codes, [202, 202, 429])


if __name__ == "__main__":
    unittest.main()
