"""Ticket C12: a customer sees their own job's progress and result, and never which devices trained it."""
import json
from datetime import datetime, timezone
import re
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ekido_platform.accounts import JobOwner
from ekido_platform.main import Settings, create_app
from ekido_platform.v1_customer_jobs import customer_view, job_timing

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
        self.app = create_app(Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False))
        self.state = "RUNNING"
        self.events = timeline()

        def coordinator(method, path):
            if path == f"/jobs/{JOB}":
                return 200, {"job_id": JOB, "state": self.state, "spec": SPEC, "assigned_provider": DEVICE}
            if path == f"/jobs/{JOB}/timeline":
                return 200, self.events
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
                                     "moved_devices", "quality", "model_ready", "timing", "payment"})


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
