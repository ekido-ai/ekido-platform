"""Ticket C12: a customer sees their own job's progress and result, and never which devices trained it."""
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session

from ekido_platform.accounts import JobOwner
from ekido_platform.main import Settings, create_app
from ekido_platform.payments import PaymentOrder
from ekido_platform.v1_customer_jobs import LISTED, Serving, customer_view, job_timing

SITE = "https://ekido.example"
JOB = "00000000-0000-4000-8000-0000000000aa"
SPEC = {"template": "llm-lora/v1", "recipe_id": "ticket-sorter-hinglish", "model": {"id": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "abc"},
        "total_logical_steps": 60, "dataset": {"sha256": "a" * 64}}
DEVICE = {"provider_id": "prov-secret-1", "name": "Ravi's RTX 4090", "wallet_address": "0x" + "ab" * 20, "gpu_model": "RTX 4090"}

# The stages the Coordinator sends, in order, for ONE device failure (orchestrator.py, `_step`).
RECOVERY = ("DETECTED", "FENCED", "SELECT_CHECKPOINT", "FIND_CANDIDATES", "COMPILE", "ASSIGN", "RESTORE", "RESUMED")


def timeline(final_verdict=None):
    events = [
        {"type": "training.progress", "data": {"step": 20, "total_steps": 60, **DEVICE}},
        {"type": "failure.detected", "data": {"cause": "heartbeat lost", **DEVICE}},
        *({"type": "recovery.step", "data": {"attempt": 2, "stage": stage, "detail": f"on {DEVICE['name']}", "lost_steps": None, "fencing_token": 2, **DEVICE}}
          for stage in RECOVERY),
        {"type": "checkpoint.accepted", "data": {"step": 45, "signer": DEVICE["wallet_address"]}},
    ]
    if final_verdict:
        events.append({"type": "quality.result", "data": {"is_final": True, "accuracy": 0.86, "verdict": final_verdict, "verifier": "0x" + "cd" * 20}})
    return events


class CustomerJobs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False,
                                       inference_models_root=str(self.root), inference_allowed_engine_hosts="engine"))
        self.state = "RUNNING"
        self.events = timeline()
        self.proof = (404, {"detail": "no proof for this job"})

        def coordinator(method, path):
            if path == f"/jobs/{JOB}":
                return 200, {"job_id": JOB, "state": self.state, "spec": SPEC, "assigned_provider": DEVICE}
            if path == f"/jobs/{JOB}/timeline":
                return 200, self.events
            if path == f"/jobs/{JOB}/proof":
                return self.proof
            return 404, {"detail": "not found"}

        self.app.state.coordinator_get = coordinator
        self.client = TestClient(self.app)
        self.org = self.team("asha@example.com", "Sharma Electronics")
        with Session(self.app.state.engine) as session:
            session.add(JobOwner(job_id=JOB, org_id=self.org))
            session.commit()

    def sign_in(self, email):
        self.client.post("/v1/auth/logout")
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.client.post("/v1/auth/email/start", json={"email": email})
        token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
        self.assertEqual(self.client.post("/v1/auth/email/verify", json={"token": token}).status_code, 200)

    def team(self, email, name):
        self.sign_in(email)
        return self.client.post("/v1/orgs", json={"name": name}, headers={"Origin": SITE}).json()["org_id"]

    def assert_no_device(self, payload):
        text = json.dumps(payload)
        for secret in (DEVICE["provider_id"], DEVICE["name"], DEVICE["wallet_address"], DEVICE["gpu_model"], "cd" * 20, "heartbeat"):
            self.assertNotIn(secret, text)

    def test_progress_is_shown_without_any_device_identity(self):
        job = self.client.get(f"/v1/jobs/{JOB}")
        self.assertEqual(job.status_code, 200, job.text)
        body = job.json()
        self.assertEqual((body["stage"], body["steps_done"], body["total_steps"], body["moved_devices"]), ("training", 45, 60, 1))
        self.assertEqual((body["recipe_id"], body["quality"]["floor"], body["quality"]["score"], body["model_ready"]), ("ticket-sorter-hinglish", 0.8, None, False))
        self.assert_no_device(body)
        self.assert_no_device(self.client.get(f"/v1/orgs/{self.org}/jobs").json())

    def test_the_proof_goes_from_none_to_waiting_to_the_chain(self):
        def ask():
            return self.client.get(f"/v1/jobs/{JOB}/proof")

        self.assertEqual(ask().json(), {"status": "none"})
        self.proof = (200, {"batch": {"status": "WAITING"}})
        self.assertEqual(ask().json(), {"status": "waiting"})
        found = {"record": {"job_id": JOB, "terms_hash": "a" * 64}, "index": 0, "tree_size": 1, "path": [], "batch": {"status": "PENDING", "tx_hash": None}}
        self.proof = (200, {**found, "payouts": {DEVICE["provider_id"]: 5}})
        self.assertEqual(ask().json(), {"status": "waiting"})
        found["batch"] = {"status": "ANCHORED", "tx_hash": "0x1", "onchain_id": 1, "count": 1, "root": "0x2"}
        self.proof = (200, {**found, "payouts": {DEVICE["provider_id"]: 5}})
        self.assertEqual(ask().json(), {"status": "anchored", **found})  # only the known fields: no split
        self.proof = (500, None)
        self.assertEqual(ask().status_code, 502)

    def test_another_teams_proof_looks_missing(self):
        self.proof = (200, {"batch": {"status": "WAITING"}})
        self.team("ravi@example.com", "Other")
        self.assertEqual(self.client.get(f"/v1/jobs/{JOB}/proof").status_code, 404)

    def test_only_a_finished_recovery_counts_as_a_move(self):
        def moved(*stages):
            events = [{"type": "recovery.step", "data": {"stage": s}} for s in stages]
            return customer_view({"job_id": JOB, "state": "RUNNING", "spec": SPEC}, events, None)["moved_devices"]

        self.assertEqual(moved(*RECOVERY), 1)
        self.assertEqual(moved(*RECOVERY, *RECOVERY), 2)
        self.assertEqual(moved(*RECOVERY[:-1]), 0)  # still looking for a device
        self.assertEqual(moved("DETECTED", "FENCED", "ABORT"), 0)

    def test_a_passed_job_is_a_model_with_its_score(self):
        self.state, self.events = "SETTLED", timeline("PASS")
        body = self.client.get(f"/v1/jobs/{JOB}").json()
        self.assertEqual((body["stage"], body["quality"]["score"], body["quality"]["passed"], body["model_ready"]), ("passed", 0.86, True, True))
        models = self.client.get(f"/v1/orgs/{self.org}/models").json()
        self.assertEqual([m["model_id"] for m in models], [JOB])
        self.assert_no_device(models)

    def order(self, job_id, day):
        with Session(self.app.state.engine) as session:
            session.add(PaymentOrder(org_id=self.org, quote_id=job_id, terms_hash="t", amount_paise=1, gateway_order_id=f"order_{job_id}", job_id=job_id,
                                     quote={}, created_at=datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(days=day)))
            session.add(JobOwner(job_id=job_id, org_id=self.org))
            session.commit()

    def test_lists_are_newest_first_and_refunded_jobs_do_not_hide_an_older_model(self):
        states = {"model-old": "SETTLED", "model-new": "SETTLED", **{f"refund-{n:02d}": "REFUNDED" for n in range(LISTED + 5)}}
        self.app.state.coordinator_get = lambda method, path: (200, []) if path.endswith("/timeline") else (
            (200, {"job_id": path[6:], "state": states[path[6:]], "spec": SPEC}) if path[6:] in states else (404, {}))
        self.order("model-old", 0)
        for n in range(LISTED + 5):
            self.order(f"refund-{n:02d}", 1 + n / 100)
        self.order("model-new", 2)
        models = self.client.get(f"/v1/orgs/{self.org}/models").json()
        self.assertEqual([m["model_id"] for m in models], ["model-new", "model-old"])
        jobs = [j["job_id"] for j in self.client.get(f"/v1/orgs/{self.org}/jobs").json()]
        self.assertEqual((len(jobs), jobs[:2]), (LISTED, ["model-new", f"refund-{LISTED + 4:02d}"]))

    def test_a_model_says_when_it_finished(self):
        self.state, self.events = "SETTLED", timeline("PASS") + [{"type": "job.state_changed", "data": {"to": "SETTLED"}, "ts": "2026-12-05T10:00:00+00:00"}]
        self.assertEqual(self.client.get(f"/v1/orgs/{self.org}/models").json()[0]["finished_at"], "2026-12-05T10:00:00+00:00")
        self.state, self.events = "RUNNING", timeline()
        self.assertIsNone(self.client.get(f"/v1/jobs/{JOB}").json()["finished_at"])

    def test_download_passes_the_request_id_only_to_the_coordinator(self):
        self.state, self.events = "SETTLED", timeline("PASS")
        with patch("urllib.request.build_opener") as build:
            opener = build.return_value.open
            opener.return_value.__enter__.return_value.read.return_value = b"model"
            response = self.client.get(f"/v1/models/{JOB}/download", headers={"X-Request-Id": "download-123"})
        self.assertEqual(response.content, b"model")
        request = opener.call_args.args[0]
        self.assertEqual(request.get_header("X-request-id"), "download-123")
        self.assertNotIn("X-request-id", request.headers)  # urllib copies these headers on redirects

    def test_download_maps_coordinator_http_errors_cleanly(self):
        self.state, self.events = "SETTLED", timeline("PASS")
        for upstream, expected_status, expected_code in ((410, 410, "DATA_ERASED"), (404, 409, "NOT_READY"), (500, 502, "UNAVAILABLE")):
            with self.subTest(upstream=upstream):
                err = urllib.error.HTTPError(f"http://coordinator/jobs/{JOB}/model", upstream, "err", {}, io.BytesIO())
                with patch("urllib.request.build_opener") as build:
                    build.return_value.open.side_effect = err
                    response = self.client.get(f"/v1/models/{JOB}/download")
                self.assertEqual((response.status_code, response.json()["error"]), (expected_status, expected_code))

    def test_a_refunded_job_says_so_and_has_no_model(self):
        self.state, self.events = "REFUNDED", timeline("FAIL")
        body = self.client.get(f"/v1/jobs/{JOB}").json()
        self.assertEqual((body["stage"], body["quality"]["passed"], body["model_ready"]), ("refunded", False, False))
        self.assertEqual(self.client.get(f"/v1/orgs/{self.org}/models").json(), [])
        self.assertEqual(self.client.get(f"/v1/models/{JOB}/download").status_code, 409)

    def test_another_team_cant_see_the_job(self):
        self.team("ravi@example.com", "Ravi Traders")
        self.assertEqual(self.client.get(f"/v1/jobs/{JOB}").status_code, 404)
        self.assertEqual(self.client.get(f"/v1/models/{JOB}/download").status_code, 404)
        self.assertEqual(self.client.get(f"/v1/jobs/{'0' * 8}-0000-4000-8000-000000000000").status_code, 404)

    def test_signed_out_gets_401(self):
        self.client.post("/v1/auth/logout")
        self.assertEqual(self.client.get(f"/v1/jobs/{JOB}").status_code, 401)

    def test_the_coordinator_down_is_a_clear_503(self):
        def down(method, path):
            raise OSError("refused")

        self.app.state.coordinator_get = down
        response = self.client.get(f"/v1/jobs/{JOB}")
        self.assertEqual((response.status_code, response.json()["error"]), (503, "UNAVAILABLE"))

    def test_the_view_is_an_allow_list(self):
        view = customer_view({"job_id": JOB, "state": "RUNNING", "spec": SPEC, "anything": DEVICE}, timeline(), None)
        self.assertEqual(set(view), {"job_id", "state", "stage", "recipe_id", "recipe_title", "base_model", "steps_done", "total_steps",
                                     "moved_devices", "finished_at", "quality", "model_ready", "serving", "serving_key", "timing", "payment"})
        self.assertIsNone(view["serving"])

    def manifest(self, **changes):
        item = {"job_id": JOB, "engine_url": "http://engine:8765", "engine_model": "secret.bin", "mode": "live", **changes}
        (self.root / f"{JOB}.json").write_text(json.dumps(item))

    def test_waiting_for_a_manifest(self):
        self.state = "SETTLED"
        self.assertEqual(customer_view({"state": self.state}, [], None)["serving"], "unavailable")
        now = datetime.now(timezone.utc)
        for minutes, expected in [(None, "pending"), (59, "pending"), (60, "unavailable")]:
            ts = (now - timedelta(minutes=minutes)).isoformat() if minutes else None
            self.events = [{"type": "job.state_changed", "data": {"to": "SETTLED"}, "ts": ts}]
            self.assertEqual(self.client.get(f"/v1/jobs/{JOB}").json()["serving"], expected)

    @patch("http.client.HTTPConnection")
    def test_only_a_valid_live_manifest_for_this_job_is_contacted(self, connect):
        self.state = "SETTLED"
        serving = Serving(str(self.root), "")
        for trick in ("../outside", "..\\outside", "/absolute", "C:outside", "%2e%2e%2foutside", "job.json", "a" * 121):
            self.assertEqual(serving.status(trick, None), ("unavailable", None))
        (self.root / f"{JOB}.json").write_text("{")
        self.assertEqual(self.client.get(f"/v1/jobs/{JOB}").json()["serving"], "unavailable")
        for changes in ({"job_id": "other"}, {"mode": "other"}, {"engine_url": "http://evil:8765"}, {"engine_url": "http://192.0.2.1:80"}):
            self.manifest(**changes)
            self.assertEqual(self.client.get(f"/v1/jobs/{JOB}").json()["serving"], "unavailable")
        self.manifest()
        self.assertNotIn("serving", self.client.get(f"/v1/orgs/{self.org}/jobs").json()[0])
        self.team("ravi@example.com", "Ravi Traders")
        self.assertEqual(self.client.get(f"/v1/jobs/{JOB}").status_code, 404)
        connect.assert_not_called()

    @patch("http.client.HTTPConnection")
    def test_a_model_published_in_test_mode_is_ready_for_test_keys(self, connect):
        # The runbook publishes in test mode by default, and such a model refuses live keys.
        self.manifest(mode="test")
        self.state = "SETTLED"
        connect.return_value.sock.recv.side_effect = [b"HTTP/1.1 200 OK\r\n"]
        result = self.client.get(f"/v1/jobs/{JOB}").json()
        self.assertEqual((result["serving"], result["serving_key"]), ("ready", "test"))

    @patch("http.client.HTTPConnection")
    def test_health_is_private_and_cached(self, connect):
        self.manifest()
        self.state = "SETTLED"
        checked_out = set()
        event.listen(self.app.state.engine, "checkout", lambda db, record, proxy: checked_out.add(record))
        event.listen(self.app.state.engine, "checkin", lambda db, record: checked_out.discard(record))
        connection = connect.return_value
        connection.request.side_effect = lambda *args: self.assertFalse(checked_out)
        connection.sock.recv.side_effect = [b"HTTP/1.1 2", b"00 OK\r\n"]
        for _ in range(2):
            result = self.client.get(f"/v1/jobs/{JOB}").json()
            self.assertEqual((result["serving"], result["serving_key"]), ("ready", "live"))
            for secret in ("engine", "8765", "secret.bin"):
                self.assertNotIn(secret, json.dumps(result))
        connect.assert_called_once_with("engine", 8765, timeout=1)
        connection.request.assert_called_once_with("GET", "/health")
        connection.close.assert_called_once()

    @patch("ekido_platform.v1_customer_jobs._healthy", return_value=True)
    @patch("ekido_platform.v1_customer_jobs.model_manifest")
    def test_cache_is_bounded_and_per_job(self, manifest, healthy):
        serving = Serving(str(self.root), "")
        for i in range(257):
            manifest.return_value = {"job_id": str(i), "engine_url": "http://127.0.0.1:8000", "mode": "live"}
            self.assertEqual(serving.status(str(i), None), ("ready", "live"))
        self.assertEqual(healthy.call_count, 257)
        self.assertEqual(len(serving.cache), 256)
        manifest.return_value["engine_url"] = "http://127.0.0.1:8001"
        healthy.return_value = False
        self.assertEqual(serving.status("256", None), ("unavailable", None))

    @patch("http.client.HTTPConnection")
    def test_slow_engine_and_redirect_are_unavailable(self, connect):
        self.manifest()
        serving = Serving(str(self.root), "engine")
        connection = connect.return_value
        connection.sock.recv.side_effect = TimeoutError("secret")
        with patch("ekido_platform.v1_customer_jobs.time.monotonic", return_value=1) as clock:
            self.assertEqual(serving.status(JOB, None), ("unavailable", None))
            clock.return_value = 10
            self.assertEqual(serving.status(JOB, None), ("unavailable", None))
            connect.assert_called_once_with("engine", 8765, timeout=1)
            clock.return_value = 11
            connection.sock.recv.side_effect = None
            connection.sock.recv.return_value = b"HTTP/1.1 302 Found\r\nLocation: http://evil\r\n"
            self.assertEqual(serving.status(JOB, None), ("unavailable", None))
            self.assertEqual(connect.call_count, 2)
            clock.return_value = 21
            connection.sock.recv.return_value = b"x" * 4096
            self.assertEqual(serving.status(JOB, None), ("unavailable", None))
            self.assertEqual(connection.sock.recv.call_count, 3)


    def test_timing_is_only_times_and_counts(self):
        at = lambda s: f"2026-11-28T19:{s}+00:00"
        events = [
            {"type": "training.progress", "ts": at("30:00"), "data": {"step": 4, **DEVICE}},
            {"type": "training.progress", "ts": at("30:20"), "data": {"step": 24, **DEVICE}},
            {"type": "job.state_changed", "ts": at("30:30"), "data": {"to": "VALIDATING"}},
            {"type": "quality.result", "ts": at("34:00"), "data": {"is_final": True, "accuracy": 0.5, "verdict": "FAIL", "verifier": "0x" + "ab" * 20}},
        ]
        now = datetime(2026, 11, 28, 19, 40, 30, tzinfo=timezone.utc)
        timing = job_timing({"state": "VALIDATING"}, events, now)
        self.assertEqual(timing, {"waiting_for_device": False, "training_seconds": 20.0, "steps_per_second": 1.0, "checking_seconds": 600.0, "checks_answered": 1, "check_progress": None})
        self.assertNotIn("ab" * 20, json.dumps(timing))
        self.assertEqual(job_timing({"state": "RUNNING"}, events, now)["checking_seconds"], None)  # only while it is being checked

    def test_check_progress_is_only_shown_while_validating_and_validated(self):
        # Older coordinator without check_progress still works.
        self.assertIsNone(job_timing({"state": "VALIDATING"}, [])["check_progress"])
        # Valid pair during VALIDATING passes through with only done and total.
        valid = {"state": "VALIDATING", "check_progress": {"done": 12, "total": 40, "verifier": "0x" + "ab" * 20, "score": 0.9}}
        self.assertEqual(job_timing(valid, [])["check_progress"], {"done": 12, "total": 40})
        # Hidden outside VALIDATING.
        for state in ("OPEN", "RUNNING", "COMPLETED", "SETTLED", "REFUNDED"):
            with self.subTest(state=state):
                self.assertIsNone(job_timing({"state": state, "check_progress": {"done": 12, "total": 40}}, [])["check_progress"])
        # Invalid shapes and values become None.
        for bad in (None, [], "1/2", {}, {"done": 1}, {"total": 2}, {"done": -1, "total": 5}, {"done": 6, "total": 5},
                    {"done": 0, "total": 0}, {"done": 1.0, "total": 5}, {"done": True, "total": 5}, {"done": "1", "total": 5}):
            with self.subTest(bad=bad):
                self.assertIsNone(job_timing({"state": "VALIDATING", "check_progress": bad}, [])["check_progress"])

    def test_a_job_with_no_device_says_it_is_waiting(self):
        waiting = [{"type": "failure.warning", "ts": "2026-11-28T19:00:00+00:00", "data": {"rule": "NO_PROVIDER", "detail": "anything"}}]
        self.assertTrue(job_timing({"state": "OPEN"}, waiting)["waiting_for_device"])
        self.assertFalse(job_timing({"state": "RUNNING"}, waiting)["waiting_for_device"])  # a device took it since
        self.assertEqual(job_timing({"state": "OPEN"}, [{"type": "training.progress", "ts": "not a time", "data": {"step": 1}}])["training_seconds"], None)


if __name__ == "__main__":
    unittest.main()
