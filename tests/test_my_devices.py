"""A person's own phones and computers in one place. Written as attacks first: a device belongs to an account only when the device says so."""
import base64
import io
import json
import time
import unittest
import uuid
import zipfile
from datetime import datetime, timedelta, timezone

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ekido_core.signing import sign_document
from eth_account import Account
from fastapi.testclient import TestClient

from ekido_platform import v1_my_devices as mine
from ekido_platform.main import Settings, create_app

SITE = "http://localhost:3100"
WALLET_KEY = "0x" + "7" * 64
WALLET = Account.from_key(WALLET_KEY).address


class Phone:
    def __init__(self):
        self.key, self.id = Ed25519PrivateKey.generate(), str(uuid.uuid4())
        self.seen = {"public_key": base64.b64encode(self.key.public_key().public_bytes_raw()).decode(), "platform": "android", "hardware": "Test phone", "blocked": False,
                     "seconds_since_seen": 40, "earned": {"device_id": self.id, "today": {"pieces": 1, "rows": 8, "milli_paise": 2000},
                                                          "week": {"pieces": 1, "rows": 8, "milli_paise": 2000}, "total": {"pieces": 9, "rows": 72, "milli_paise": 18000}}}

    def link(self, user_id, at=None, nonce=None, device_id=None):
        at, nonce = int(time.time()) if at is None else at, nonce or uuid.uuid4().hex
        signature = base64.b64encode(self.key.sign(mine.signed_text(user_id, at, nonce).encode())).decode()
        return {"device_id": device_id or self.id, "time": at, "nonce": nonce, "signature": signature}


def wallet_link(user_id, key=WALLET_KEY, **changes):
    doc = {"kind": mine.LINK_KIND, "user_id": user_id, "wallet": WALLET, "ts": int(time.time()), **changes}
    return {"document": doc, "signature": sign_document(doc, key)[1]}


class MyDevices(unittest.TestCase):
    def setUp(self):
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False))
        self.phones, self.down = {}, set()
        now = datetime.now(timezone.utc)
        self.trainer = {"name": "Asha PC", "status": "ONLINE", "gpu_model": "RTX 4060", "currency": "INR", "total_paise": 9000, "complete": True, "jobs": [
            {"job_id": "job-2", "earned_paise": 4000, "at": now.isoformat(), "proof": {"status": "WAITING", "tx_hash": None}},
            {"job_id": "job-1", "earned_paise": 5000, "at": (now - timedelta(days=3)).isoformat(), "proof": {"status": "ANCHORED", "tx_hash": "0xabc"}}]}
        self.app.state.devices_call = lambda method, path, body=None: self.answer("devices", self.phones.get(path.rsplit("/", 1)[-1]))
        self.app.state.coordinator_get = lambda method, path: self.answer("coordinator", self.trainer if WALLET.lower() in path else None)
        self.asha, self.asha_id = self.person("asha@example.com")

    def answer(self, service, found):
        if service in self.down:
            raise OSError("down")
        return (200, found) if found else (404, {"error": "NOT_FOUND"})

    def person(self, email):
        client = TestClient(self.app, headers={"Origin": SITE})
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            client.post("/v1/auth/email/start", json={"email": email})
        token = "".join(logs.output).split("token=")[1].split()[0]
        return client, client.post("/v1/auth/email/verify", json={"token": token}).json()["user_id"]

    def phone(self):
        phone = Phone()
        self.phones[phone.id] = phone.seen
        return phone

    def refused(self, answer, code, status=403):
        self.assertEqual((answer.status_code, answer.json()["error"]), (status, code), answer.text)

    def test_a_phone_and_a_computer_show_together_with_one_total(self):
        phone = self.phone()
        self.assertEqual(self.asha.post("/v1/me/devices", json=phone.link(self.asha_id)).status_code, 201)
        self.assertEqual(self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id)).status_code, 201)
        seen = self.asha.get("/v1/me/devices").json()
        self.assertEqual([(d["kind"], d["name"], d["state"], d["today_milli_paise"], d["total_milli_paise"], d["done"]) for d in seen["devices"]],
                         [("pieces", "Test phone", "online", 2000, 18_000, 72), ("training", "RTX 4060", "online", 4_000_000, 9_000_000, 2)])
        self.assertEqual((seen["today_milli_paise"], seen["total_milli_paise"], seen["complete"]), (4_002_000, 9_018_000, True))
        self.assertEqual(seen["devices"][1]["proofs"][1], {"job_id": "job-1", "earned_paise": 5000, "status": "ANCHORED", "tx_hash": "0xabc"})

    def test_settlement_day_and_partial_earnings(self):
        self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id))
        latest, old = self.trainer["jobs"]
        old["settled_at"] = latest["at"]
        self.trainer.update(jobs=[old], complete=False)
        seen = self.asha.get("/v1/me/devices").json()
        self.assertEqual((seen["today_milli_paise"], seen["total_milli_paise"], seen["complete"]), (5_000_000, 9_000_000, False))

    def test_nobody_claims_a_device_they_do_not_hold(self):
        phone, thief = self.phone(), Phone()
        self.refused(self.asha.post("/v1/me/devices", json=thief.link(self.asha_id, device_id=phone.id)), "DEVICE_NOT_PROVEN")
        self.refused(self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id, key="0x" + "8" * 64)), "DEVICE_NOT_PROVEN")
        self.refused(self.asha.post("/v1/me/devices", json=thief.link(self.asha_id)), "DEVICE_NOT_PROVEN")  # unknown: the same answer
        self.assertEqual(self.asha.get("/v1/me/devices").json()["devices"], [])

    def test_a_copied_signature_is_no_use_to_another_account_or_later(self):
        phone = self.phone()
        ravi, ravi_id = self.person("ravi@example.com")
        self.refused(ravi.post("/v1/me/devices", json=phone.link(self.asha_id)), "DEVICE_NOT_PROVEN")
        self.refused(ravi.post("/v1/me/devices", json=wallet_link(self.asha_id)), "DEVICE_NOT_PROVEN")
        old = int(time.time()) - 3600
        self.refused(self.asha.post("/v1/me/devices", json=phone.link(self.asha_id, at=old)), "DEVICE_NOT_PROVEN")
        self.refused(self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id, ts=old)), "DEVICE_NOT_PROVEN")
        # Signed by the right wallet, but for joining the network, not for this account.
        self.refused(self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id, kind="gpuchain.provider_join.v1")), "DEVICE_NOT_PROVEN")

    def test_a_signature_from_ordinary_work_is_not_a_link(self):
        phone, at, nonce = self.phone(), int(time.time()), uuid.uuid4().hex
        text = mine.signed_text(self.asha_id, at, nonce).replace(mine.LINK_PATH, "/v1/work/lease")
        body = {"device_id": phone.id, "time": at, "nonce": nonce, "signature": base64.b64encode(phone.key.sign(text.encode())).decode()}
        self.refused(self.asha.post("/v1/me/devices", json=body), "DEVICE_NOT_PROVEN")

    def test_it_needs_a_signed_in_person(self):
        stranger = TestClient(self.app, headers={"Origin": SITE})
        self.refused(stranger.get("/v1/me/devices"), "SIGN_IN_REQUIRED", 401)
        self.refused(stranger.post("/v1/me/devices", json=self.phone().link(self.asha_id)), "SIGN_IN_REQUIRED", 401)

    def test_linking_twice_is_one_device_and_a_sold_phone_moves(self):
        phone = self.phone()
        first = self.asha.post("/v1/me/devices", json=phone.link(self.asha_id)).json()
        again = self.asha.post("/v1/me/devices", json=phone.link(self.asha_id)).json()
        self.assertEqual(first["linked_at"], again["linked_at"])
        self.assertEqual(len(self.asha.get("/v1/me/devices").json()["devices"]), 1)
        ravi, ravi_id = self.person("ravi@example.com")
        moved = ravi.post("/v1/me/devices", json=phone.link(ravi_id))
        self.assertEqual(moved.status_code, 201)
        self.assertGreater(moved.json()["linked_at"], first["linked_at"])
        self.assertEqual((len(ravi.get("/v1/me/devices").json()["devices"]), self.asha.get("/v1/me/devices").json()["devices"]), (1, []))

    def test_only_the_owner_removes_a_device(self):
        link = self.asha.post("/v1/me/devices", json=self.phone().link(self.asha_id)).json()["id"]
        ravi, _ = self.person("ravi@example.com")
        self.refused(ravi.delete(f"/v1/me/devices/{link}"), "NOT_FOUND", 404)
        self.assertEqual(self.asha.delete(f"/v1/me/devices/{link}").status_code, 204)
        self.assertEqual(self.asha.get("/v1/me/devices").json()["devices"], [])

    def test_one_service_being_down_hides_nothing_else_and_says_so(self):
        self.asha.post("/v1/me/devices", json=self.phone().link(self.asha_id))
        self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id))
        self.down.add("devices")
        seen = self.asha.get("/v1/me/devices").json()
        self.assertEqual([(d["state"], d["total_milli_paise"]) for d in seen["devices"]], [("unknown", None), ("online", 9_000_000)])
        self.assertEqual((seen["total_milli_paise"], seen["complete"]), (9_000_000, False))
        self.refused(self.asha.post("/v1/me/devices", json=self.phone().link(self.asha_id)), "DEVICES_UNAVAILABLE", 503)

    def test_a_computer_that_never_joined_and_a_half_request_are_refused(self):
        self.trainer = None
        self.refused(self.asha.post("/v1/me/devices", json=wallet_link(self.asha_id)), "DEVICE_UNKNOWN", 404)
        half = {k: v for k, v in self.phone().link(self.asha_id).items() if k != "nonce"}
        self.refused(self.asha.post("/v1/me/devices", json=half), "INVALID_REQUEST", 422)

    def test_an_account_holds_a_limited_number(self):
        for _ in range(mine.MAX_DEVICES):
            self.asha.post("/v1/me/devices", json=self.phone().link(self.asha_id))
        self.refused(self.asha.post("/v1/me/devices", json=self.phone().link(self.asha_id)), "TOO_MANY_DEVICES", 409)

    def test_the_links_are_exported_and_go_with_the_account(self):
        phone = self.phone()
        self.asha.post("/v1/me/devices", json=phone.link(self.asha_id))
        with zipfile.ZipFile(io.BytesIO(self.asha.get("/v1/me/data-export").content)) as archive:
            self.assertEqual(json.loads(archive.read("devices.json"))[0]["device"], phone.id)
        self.assertEqual(self.asha.delete("/v1/me").status_code, 202)
        ravi, ravi_id = self.person("ravi@example.com")
        self.assertEqual(ravi.post("/v1/me/devices", json=phone.link(ravi_id)).status_code, 201)


if __name__ == "__main__":
    unittest.main()
