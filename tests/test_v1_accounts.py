"""The /v1 account routes end to end: email sign-in, the session cookie, teams and API keys."""
import re
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from ekido_platform.v1_accounts import LogEmail, NoEmail
from ekido_platform.main import Settings, create_app

SITE = "https://ekido.example"


def app(**overrides):
    settings = dict(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE,
                    cors_origins=[SITE], session_cookie_secure=False)
    settings.update(overrides)
    return create_app(Settings(**settings))


class V1Accounts(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app())

    def link_token(self, email):
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.assertEqual(self.client.post("/v1/auth/email/start", json={"email": email}).status_code, 202)
        return re.search(r"token=([\w-]+)", logs.output[-1]).group(1)

    def sign_in(self, email="asha@example.com"):
        response = self.client.post("/v1/auth/email/verify", json={"token": self.link_token(email)})
        self.assertEqual(response.status_code, 200, response.text)
        return response

    def test_sign_in_sets_a_safe_cookie_and_me_works(self):
        response = self.sign_in()
        cookie = response.headers["set-cookie"].lower()
        self.assertIn("ekido_session=", cookie)
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=lax", cookie)
        me = self.client.get("/v1/me").json()
        self.assertEqual((me["email"], me["orgs"]), ("asha@example.com", []))

    def code(self, email="asha@example.com"):
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.assertEqual(self.client.post("/v1/auth/email/start", json={"email": email}).status_code, 202)
        return re.search(r"code=(\d{6})$", logs.output[-1]).group(1)

    def try_code(self, code, email="asha@example.com"):
        return self.client.post("/v1/auth/email/verify", json={"email": email, "code": code})

    @staticmethod
    def other(code):
        return f"{(int(code) + 1) % 1_000_000:06d}"

    def test_failed_sends_keep_the_previous_code_and_count_towards_quota(self):
        code = self.code()
        with patch.object(LogEmail, "send_login_link", NoEmail.send_login_link):
            for status in (503, 503, 503, 503, 429):
                answer = self.client.post("/v1/auth/email/start", json={"email": "asha@example.com"})
                self.assertEqual(answer.status_code, status)
        self.assertEqual(self.try_code(code).status_code, 200)
        self.assertEqual(self.try_code(code).status_code, 401)

    def test_the_code_signs_in_once(self):
        code = self.code()
        self.assertEqual(self.try_code(code, "Asha@Example.com").json()["email"], "asha@example.com")
        self.assertEqual(self.client.get("/v1/me").status_code, 200)
        again = self.try_code(code)
        self.assertEqual((again.status_code, again.json()["error"]), (401, "CODE_INVALID"))

    def test_the_code_belongs_to_one_address(self):
        code = self.code()
        self.assertEqual(self.try_code(code, "ravi@example.com").json()["error"], "CODE_INVALID")
        self.assertEqual(self.try_code(code).status_code, 200)

    def test_guessing_stops_after_five_wrong_codes_and_the_link_still_works(self):
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.client.post("/v1/auth/email/start", json={"email": "asha@example.com"})
        token, code = re.search(r"token=([\w-]+) code=(\d{6})", logs.output[-1]).groups()
        for _ in range(5):
            self.assertEqual(self.try_code(self.other(code)).json()["error"], "CODE_INVALID")
        locked = self.try_code(code)
        self.assertEqual((locked.status_code, locked.json()["error"]), (429, "CODE_LOCKED"))
        self.assertEqual(self.client.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)

    def test_only_the_newest_code_works(self):
        old, new = self.code(), self.code()
        if old != new:
            self.assertEqual(self.try_code(old).status_code, 401)
        self.assertEqual(self.try_code(new).status_code, 200)

    def test_a_used_link_ends_its_code(self):
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.client.post("/v1/auth/email/start", json={"email": "asha@example.com"})
        token, code = re.search(r"token=([\w-]+) code=(\d{6})", logs.output[-1]).groups()
        self.assertEqual(self.client.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)
        self.assertEqual(self.try_code(code).status_code, 401)

    def test_verify_takes_the_link_or_the_code_and_nothing_between(self):
        for body in ({}, {"code": "123456"}, {"email": "asha@example.com"}, {"token": "x", "code": "123456", "email": "asha@example.com"},
                     {"email": "asha@example.com", "code": "12345"}, {"email": "asha@example.com", "code": "\u0967\u0968\u0969\u096a\u096b\u096c"}):
            self.assertEqual(self.client.post("/v1/auth/email/verify", json=body).status_code, 422, body)

    def test_errors_have_one_shape(self):
        response = self.client.get("/v1/me")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"], "SIGN_IN_REQUIRED")
        bad = self.client.post("/v1/auth/email/verify", json={"token": "nope"})
        self.assertEqual((bad.status_code, bad.json()["error"]), (401, "LINK_INVALID"))

    def test_teams_and_api_keys(self):
        self.sign_in()
        org = self.client.post("/v1/orgs", json={"name": "Asha's Clinic"}, headers={"origin": SITE}).json()
        made = self.client.post(f"/v1/orgs/{org['org_id']}/api-keys", json={"name": "server", "mode": "test"}).json()
        secret = made["secret"]
        self.assertTrue(secret.startswith("ek_test_"))
        listed = self.client.get(f"/v1/orgs/{org['org_id']}/api-keys").json()
        self.assertEqual([k["key_id"] for k in listed], [made["key_id"]])
        self.assertNotIn("secret", listed[0])

        # A key can read its own team, but can't manage it or reach /v1/me.
        keyed = TestClient(self.client.app)
        auth = {"authorization": f"Bearer {secret}"}
        self.assertEqual(keyed.get(f"/v1/orgs/{org['org_id']}", headers=auth).status_code, 200)
        self.assertEqual(keyed.post(f"/v1/orgs/{org['org_id']}/api-keys", json={"name": "x", "mode": "test"}, headers=auth).status_code, 403)
        self.assertEqual(keyed.get("/v1/me", headers=auth).status_code, 403)

        self.assertEqual(self.client.delete(f"/v1/orgs/{org['org_id']}/api-keys/{made['key_id']}").status_code, 204)
        self.assertEqual(keyed.get(f"/v1/orgs/{org['org_id']}", headers=auth).status_code, 401)

    def test_other_sites_cant_act_with_the_cookie(self):
        self.sign_in()
        refused = self.client.post("/v1/orgs", json={"name": "x"}, headers={"origin": "https://evil.example"})
        self.assertEqual((refused.status_code, refused.json()["error"]), (403, "BAD_ORIGIN"))

    def test_an_invite_cannot_take_an_owner_down(self):
        """Inviting someone who is already in the team only changes their role, so an invite is also a way to demote."""
        self.sign_in("owner@x.co")
        org = self.client.post("/v1/orgs", json={"name": "Acme"}).json()["org_id"]

        def invite(email, role):
            answer = self.client.post(f"/v1/orgs/{org}/members", json={"email": email, "role": role})
            return answer.status_code, answer.json().get("error")

        def roles():
            return {m["email"]: m["role"] for m in self.client.get(f"/v1/orgs/{org}").json()["members"]}

        self.assertEqual(invite("owner@x.co", "member"), (409, "LAST_OWNER"))  # the only owner, by mistake
        self.assertEqual(roles(), {"owner@x.co": "owner"})
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING"):
            self.assertEqual(invite("admin@x.co", "admin")[0], 202)
            self.assertEqual(invite("second@x.co", "owner")[0], 202)
        self.sign_in("admin@x.co")
        self.assertEqual(invite("second@x.co", "member"), (403, "FORBIDDEN"))  # an admin can't, even with an owner left
        self.assertEqual(roles()["second@x.co"], "owner")
        self.sign_in("owner@x.co")
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING"):
            self.assertEqual(invite("second@x.co", "member")[0], 202)  # an owner can, while another owner is left
        self.assertEqual(roles(), {"owner@x.co": "owner", "admin@x.co": "admin", "second@x.co": "member"})

    def test_members_and_roles(self):
        self.sign_in("owner@x.co")
        org = self.client.post("/v1/orgs", json={"name": "Shop"}).json()["org_id"]
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING"):
            invited = self.client.post(f"/v1/orgs/{org}/members", json={"email": "staff@x.co", "role": "member"})
        self.assertEqual(invited.status_code, 202)
        self.assertEqual(self.client.delete(f"/v1/orgs/{org}/members/{invited.json()['user_id']}").status_code, 204)
        owner_id = self.client.get("/v1/me").json()["user_id"]
        last = self.client.delete(f"/v1/orgs/{org}/members/{owner_id}")
        self.assertEqual((last.status_code, last.json()["error"]), (409, "LAST_OWNER"))

    def test_an_invited_member_shows_as_invited_until_they_use_the_link(self):
        self.sign_in("owner@x.co")
        org = self.client.post("/v1/orgs", json={"name": "Shop"}).json()["org_id"]
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.client.post(f"/v1/orgs/{org}/members", json={"email": "staff@x.co", "role": "member"})
        self.assertIn("invite to Shop for staff@x.co", logs.output[-1])
        members = self.client.get(f"/v1/orgs/{org}").json()["members"]
        self.assertEqual([(m["email"], m["status"]) for m in members], [("owner@x.co", "joined"), ("staff@x.co", "invited")])

        invitee = TestClient(self.client.app)
        token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
        self.assertEqual(invitee.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)
        members = self.client.get(f"/v1/orgs/{org}").json()["members"]
        self.assertEqual([m["status"] for m in members], ["joined", "joined"])

    def test_a_refused_invite_says_when_to_retry_and_adds_nobody(self):
        self.sign_in("owner@x.co")
        org = self.client.post("/v1/orgs", json={"name": "Shop"}).json()["org_id"]
        for _ in range(5):
            self.link_token("busy@x.co")
        refused = self.client.post(f"/v1/orgs/{org}/members", json={"email": "busy@x.co", "role": "member"})
        body = refused.json()
        self.assertEqual((refused.status_code, body["error"]), (429, "TOO_MANY_INVITES"))
        self.assertGreater(body["retry_after"], 0)
        self.assertEqual(refused.headers["retry-after"], str(body["retry_after"]))
        self.assertIn("retry_at", body)
        self.assertIn("send the invite again in", body["detail"])
        self.assertNotIn("busy@x.co", [m["email"] for m in self.client.get(f"/v1/orgs/{org}").json()["members"]])

    def test_someone_elses_team_looks_missing(self):
        self.sign_in("a@x.co")
        org = self.client.post("/v1/orgs", json={"name": "A"}).json()["org_id"]
        other = TestClient(self.client.app)
        token = self.link_token("b@x.co")
        other.post("/v1/auth/email/verify", json={"token": token})
        self.assertEqual(other.get(f"/v1/orgs/{org}").status_code, 404)

    def test_logout_revokes_the_session(self):
        self.sign_in()
        self.assertEqual(self.client.post("/v1/auth/logout").status_code, 204)
        self.assertEqual(self.client.get("/v1/me").status_code, 401)

    def test_without_an_email_sender_sign_in_says_so(self):
        client = TestClient(app(email_sender="none"))
        response = client.post("/v1/auth/email/start", json={"email": "a@x.co"})
        self.assertEqual((response.status_code, response.json()["error"]), (503, "EMAIL_UNAVAILABLE"))


if __name__ == "__main__":
    unittest.main()
