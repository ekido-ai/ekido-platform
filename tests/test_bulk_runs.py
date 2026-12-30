"""Bulk runs, against a stand-in for the device service that behaves like ekido-devices' internal routes."""
import csv
import hashlib
import io
import re
import unittest
from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from ekido_platform import bulk_samples
from ekido_platform.main import Settings, create_app
from ekido_platform.models import utcnow
from ekido_platform.v1_bulk_runs import BulkRun, erase_bulk_runs, results_csv, safe_cell, terms_hash, verdict_hash

SITE = "https://ekido.example"
MODEL = "sample-product-descriptions"
# The same receipt and hashes are in ekido-devices, core/src/proof.rs: both sides must agree on every byte.
RECEIPT = {"device_id": "d1", "public_key": "KEY", "piece_id": "p1", "time": 1798560000, "nonce": "0123456789abcdef0123456789abcdef", "signature": "SIG",
           "body_sha256": "b" * 64, "accepted": True, "milli_paise": 1250}
# The runs below use a name that no random hash can hold by chance, so a test can look for it in an answer.
PHONE_RECEIPT = {**RECEIPT, "device_id": "phone-one"}


class FakeDevices:
    """Rows are answered when a test says so."""

    def __init__(self):
        self.runs, self.down, self.calls, self.lies = {}, False, [], {}

    def __call__(self, method, path, body=None):
        self.calls.append((method, path))
        if self.down:
            raise OSError("down")
        if (method, path) == ("POST", "/internal/runs"):
            self.runs.setdefault(body["run_id"], {"body": body, "status": "running", "done": 0, "error": None})
            return 200, self.view(body["run_id"])
        run_id, _, rest = path.removeprefix("/internal/runs/").partition("/")
        run = self.runs.get(run_id)
        if run is None:
            return 404, {"error": "NOT_FOUND", "detail": ""}
        if rest == "cancel" and run["status"] == "running":
            run["status"] = "cancelled"
        if rest == "proof":
            prompts = run["body"]["prompts"]
            answers = [f"about {p[-20:]}" for p in prompts]
            return 200, {"run_id": run_id, "terms_hash": terms_hash(run_id, run["body"]["model"]["sha256"], prompts), "verdict_hash": verdict_hash(run_id, [PHONE_RECEIPT], answers),
                         "milli_paise": {"phone-one": 1250}, "receipts": [PHONE_RECEIPT], **self.lies}
        if rest.startswith("answers"):
            limit = int(rest.partition("=")[2] or 5000)
            return 200, {"answers": [{"index": i, "answer": f"about {p[-20:]}"} for i, p in enumerate(run["body"]["prompts"][:min(limit, run["done"])])]}
        return 200, self.view(run_id)

    def view(self, run_id):
        run = self.runs[run_id]
        return {"run_id": run_id, "status": run["status"], "rows_total": len(run["body"]["prompts"]), "rows_done": run["done"], "rows_to_check": run.get("to_check", 0), "error": run["error"]}

    def answer(self, run_id, rows, status="running", error=None):
        self.runs[run_id].update(done=rows, status=status, error=error)


class FakeCoordinator:
    def __init__(self):
        self.proofs, self.down, self.puts, self.anchored = {}, False, 0, False

    def __call__(self, method, path, body=None):
        if self.down:
            raise OSError("down")
        run_id = path.removeprefix("/bulk-proofs/")
        if method == "PUT":
            self.puts += 1
            self.proofs[run_id] = body
        if not self.anchored:
            return 200, {"batch": {"status": "WAITING"}}
        return 200, {"record": {"job_id": run_id, "terms_hash": self.proofs[run_id]["terms_hash"]}, "index": 0, "tree_size": 1, "path": [],
                     "batch": {"root": "0x1", "count": 1, "status": "ANCHORED", "tx_hash": "0x2", "onchain_id": 0}}


def file(rows, header=bulk_samples.INPUT_COLUMN):
    return "\n".join([header, *(f'"{row}"' for row in rows)]) + "\n"


class BulkRuns(unittest.TestCase):
    def setUp(self):
        self.app = self.make_app(bulk_model_sha256="a" * 64, bulk_model_bytes=5, bulk_model_url="https://example.com/m.gguf")
        self.devices = self.app.state.devices_call = FakeDevices()
        self.coordinator = self.app.state.coordinator_post = FakeCoordinator()
        self.client = TestClient(self.app, headers={"Origin": SITE})
        self.org = self.team("asha@example.com")
        self.base = f"/v1/orgs/{self.org}/bulk-runs"

    def make_app(self, **settings):
        return create_app(Settings(database_url="sqlite://", _env_file=None, email_sender="log", site_url=SITE, cors_origins=[SITE], session_cookie_secure=False, **settings))

    def team(self, email):
        self.client.post("/v1/auth/logout")
        with self.assertLogs("ekido_platform.v1_accounts", level="WARNING") as logs:
            self.client.post("/v1/auth/email/start", json={"email": email})
        token = re.search(r"token=([\w-]+)", logs.output[-1]).group(1)
        self.client.post("/v1/auth/email/verify", json={"token": token})
        return self.client.post("/v1/orgs", json={"name": "Team"}).json()["org_id"]

    def upload(self, rows=100, name="listings.csv", csv_text=None):
        return self.client.post(self.base, json={"model_id": MODEL, "file_name": name, "csv": csv_text if csv_text is not None else file(bulk_samples.rows()[:rows])})

    def started(self, rows=100):
        run_id = self.upload(rows).json()["run_id"]
        self.assertEqual(self.client.post(f"{self.base}/{run_id}/start").json()["status"], "queued")
        return run_id

    def get(self, run_id):
        return self.client.get(f"{self.base}/{run_id}").json()

    def refused(self, answer, status, code):
        self.assertEqual((answer.status_code, answer.json()["error"]), (status, code), answer.text)

    def test_from_upload_to_download(self):
        models = self.client.get(f"{self.base}/models").json()["models"]
        self.assertEqual([(m["model_id"], m["input_column"], m["max_rows"]) for m in models], [(MODEL, "attributes", 5000)])
        sample = self.client.get(f"{self.base}/sample.csv", params={"model_id": MODEL})
        run = self.upload(csv_text=sample.text)
        self.assertEqual(run.status_code, 201, run.text)
        run = run.json()
        self.assertEqual((run["status"], run["rows_total"]), ("quoted", 5000))
        self.assertEqual(run["price"], {"rows_paise": 2500, "gst_paise": 450, "total_paise": 2950, "charged": False})
        self.assertEqual(self.devices.calls, [], "nothing starts by itself")

        run_id = run["run_id"]
        for _ in range(2):
            self.assertEqual(self.client.post(f"{self.base}/{run_id}/start").status_code, 200)
        self.assertEqual(len(self.devices.runs), 1)
        sent = self.devices.runs[run_id]["body"]
        self.assertEqual(sent["prompts"][0], bulk_samples.prompt(bulk_samples.rows()[0]))
        self.assertNotIn("Team", str(sent))
        self.refused(self.client.get(f"{self.base}/{run_id}/results.csv"), 409, "NOT_READY")

        self.assertEqual(self.get(run_id)["status"], "queued", "no phone has answered yet")
        self.devices.answer(run_id, 40)
        half = self.get(run_id)
        self.assertEqual((half["status"], half["rows_done"], half["seconds_left"], len(half["preview"])), ("running", 40, None, 20))
        self.assertEqual((half["preview"][0]["row"], half["preview"][0]["input"]), (1, bulk_samples.rows()[0]))

        self.devices.runs[run_id]["to_check"] = 960
        self.assertEqual((half["rows_to_check"], self.get(run_id)["rows_to_check"]), (0, 960))

        self.devices.answer(run_id, 5000, "done")
        end = self.get(run_id)
        self.assertEqual((end["status"], end["rows_done"], end["rows_to_check"], end["seconds_left"]), ("done", 5000, 0, None))
        rows = list(csv.reader(io.StringIO(self.client.get(f"{self.base}/{run_id}/results.csv").text)))
        self.assertEqual((rows[0], len(rows)), (["attributes", "answer"], 5001))
        self.assertEqual([r[0] for r in rows[1:]], list(bulk_samples.rows()))
        self.assertTrue(all(r[1].startswith("about ") for r in rows[1:]))
        self.devices.calls.clear()
        self.get(run_id)
        self.assertEqual(self.devices.calls, [], "a finished run is kept here")
        self.assertEqual([r["run_id"] for r in self.client.get(self.base).json()["runs"]], [run_id])

    def test_a_finished_run_gets_a_proof_on_the_chain_once(self):
        run = self.started(10)
        self.refused(self.client.get(f"{self.base}/{run}/proof"), 409, "NOT_READY")
        self.devices.answer(run, 10, "done")
        for _ in range(3):
            self.get(run)
        self.assertEqual((self.coordinator.puts, set(self.coordinator.proofs[run])), (1, {"terms_hash", "verdict_hash", "milli_paise"}))
        self.assertEqual(self.client.get(f"{self.base}/{run}/proof").json(), {"status": "waiting"})
        self.coordinator.anchored = True
        answer = self.client.get(f"{self.base}/{run}/proof")
        self.assertEqual((answer.json()["status"], answer.json()["batch"]["tx_hash"]), ("anchored", "0x2"))
        self.assertNotIn("phone-one", answer.text)  # never which phone (a name no hash can hold by chance)

    def test_a_proof_that_does_not_match_the_results_is_not_sent(self):
        run = self.started(10)
        self.devices.answer(run, 10, "done")
        for lie in ({"terms_hash": "c" * 64}, {"verdict_hash": "c" * 64}, {"receipts": [{**PHONE_RECEIPT, "accepted": False}]}, {"receipts": []}, {"receipts": None}):
            with self.subTest(lie=lie):
                self.devices.lies = lie
                self.assertEqual(self.get(run)["status"], "done")
                self.assertEqual(self.client.get(f"{self.base}/{run}/proof").json(), {"status": "waiting"})
        self.assertEqual(self.coordinator.puts, 0)

    def test_a_proof_waits_until_the_coordinator_is_back(self):
        run = self.started(10)
        self.devices.answer(run, 10, "done")
        self.coordinator.down = True
        self.assertEqual(self.get(run)["status"], "done")
        self.assertEqual(self.client.get(f"{self.base}/{run}/results.csv").status_code, 200)
        self.coordinator.down = False
        self.get(run)
        self.assertEqual(self.coordinator.puts, 1)

    def test_both_sides_make_the_same_hashes(self):
        self.assertEqual(terms_hash("r1", "a" * 64, ["one", "दो"]), "530501cb14cb980718588fbf0ebc47f69de03ec84b5bad8820588aea9de6f657")
        self.assertEqual(verdict_hash("r1", [RECEIPT, {**RECEIPT, "accepted": False, "milli_paise": 0}], ["x", "यह"]), "19a29dd8e616188812d627544565f2c261f18ebaad154f6ec60a51777a467543")

    def test_the_time_left_comes_from_the_speed_so_far(self):
        run_id = self.started(100)
        self.devices.answer(run_id, 25)
        self.get(run_id)
        with Session(self.app.state.engine) as session:
            session.execute(update(BulkRun).values(running_since=utcnow() - timedelta(seconds=30)))
            session.commit()
        self.assertAlmostEqual(self.get(run_id)["seconds_left"], 90, delta=5)

    def test_only_sample_rows_are_taken(self):
        rows = list(bulk_samples.rows()[:3])
        for text in (file([*rows, "name: my own product"]), 'attributes,note\n"' + rows[0] + '","call Asha on 98765"\n'):
            self.refused(self.upload(csv_text=text), 403, "SAMPLE_DATA_ONLY")
        with Session(self.app.state.engine) as session:
            self.assertEqual(session.query(BulkRun).count(), 0, "a refused file is not kept")

    def test_files_that_cannot_be_read(self):
        row = bulk_samples.rows()[0]
        for text in ("", "attributes\n", file([row], header="text"), file([row] * 5001), 'attributes\n"never closed\n'):
            self.refused(self.upload(csv_text=text), 422, "ROWS_INVALID")
        self.refused(self.upload(csv_text="x" * 2_000_001), 413, "TOO_LARGE")
        windows = "\ufeff" + file([row]).replace("\n", "\r\n")
        self.assertEqual(self.upload(csv_text=windows).json()["rows_total"], 1)

    def test_when_the_device_service_is_down_nothing_is_lost(self):
        run_id = self.upload().json()["run_id"]
        self.devices.down = True
        self.refused(self.client.post(f"{self.base}/{run_id}/start"), 503, "DEVICES_UNAVAILABLE")
        self.assertEqual(self.get(run_id)["status"], "quoted")
        self.devices.down = False
        self.client.post(f"{self.base}/{run_id}/start")
        self.devices.answer(run_id, 30)
        self.get(run_id)
        self.devices.down = True
        self.assertEqual((self.get(run_id)["status"], self.get(run_id)["rows_done"]), ("running", 30))
        self.refused(self.client.post(f"{self.base}/{run_id}/cancel"), 503, "DEVICES_UNAVAILABLE")
        self.devices.calls.clear()
        self.assertEqual(len(self.client.get(self.base).json()["runs"]), 1)
        self.assertEqual(len(self.devices.calls), 1, "asked once, not once for each run")

    def test_an_unknown_run_over_there_is_not_taken_as_an_answer(self):
        run_id = self.started()
        self.devices.runs.clear()  # also what a wrong token looks like
        self.assertEqual(self.get(run_id)["status"], "queued")

    def test_cancelling_keeps_what_is_done(self):
        quoted = self.upload().json()["run_id"]
        self.assertEqual(self.client.post(f"{self.base}/{quoted}/cancel").json()["status"], "cancelled")
        self.refused(self.client.post(f"{self.base}/{quoted}/start"), 409, "NOT_READY")
        run_id = self.started()
        self.devices.answer(run_id, 10)
        end = self.client.post(f"{self.base}/{run_id}/cancel").json()
        self.assertEqual((end["status"], end["rows_done"], len(end["preview"])), ("cancelled", 10, 10))
        self.refused(self.client.post(f"{self.base}/{run_id}/cancel"), 409, "NOT_READY")
        self.refused(self.client.get(f"{self.base}/{run_id}/results.csv"), 409, "NOT_READY")

    def test_a_run_that_finished_first_is_done_not_cancelled(self):
        run_id = self.started()
        self.devices.answer(run_id, 100, "done")
        self.refused(self.client.post(f"{self.base}/{run_id}/cancel"), 409, "NOT_READY")
        self.assertEqual(self.get(run_id)["status"], "done")

    def test_a_failed_run_says_why(self):
        run_id = self.started()
        self.devices.answer(run_id, 60, "failed", "Too few devices were free. Nothing was charged.")
        end = self.get(run_id)
        self.assertEqual((end["status"], end["error"]), ("failed", "Too few devices were free. Nothing was charged."))

    def test_an_old_price_expires(self):
        run_id = self.upload().json()["run_id"]
        with Session(self.app.state.engine) as session:
            session.execute(update(BulkRun).values(created_at=utcnow() - timedelta(hours=25)))
            session.commit()
        self.refused(self.client.post(f"{self.base}/{run_id}/start"), 409, "NOT_READY")
        self.assertEqual(self.get(run_id)["status"], "cancelled")

    def test_a_team_has_ten_open_runs_at_most(self):
        for _ in range(10):
            last = self.upload(1).json()["run_id"]
        self.refused(self.upload(1), 429, "RATE_LIMITED")
        self.client.post(f"{self.base}/{last}/cancel")
        self.assertEqual(self.upload(1).status_code, 201)

    def test_another_team_and_an_api_key_see_nothing(self):
        run_id = self.started()
        key = self.client.post(f"/v1/orgs/{self.org}/api-keys", json={"name": "server", "mode": "test"}).json()["secret"]
        other = self.team("ravi@example.com")
        for path in (f"{self.base}/{run_id}", self.base, f"/v1/orgs/{other}/bulk-runs/{run_id}"):
            self.assertEqual(self.client.get(path).status_code, 404, path)
        self.client.post("/v1/auth/logout")
        self.assertEqual(self.client.get(self.base).status_code, 401)
        self.assertEqual(self.client.get(self.base, headers={"Authorization": f"Bearer {key}"}).status_code, 403)

    def test_switched_off_without_a_model(self):
        self.app = self.make_app()
        self.client = TestClient(self.app, headers={"Origin": SITE})
        base = f"/v1/orgs/{self.team('asha@example.com')}/bulk-runs"
        self.assertEqual(self.client.get(f"{base}/models").json(), {"models": []})
        self.refused(self.client.post(base, json={"model_id": MODEL, "file_name": "a.csv", "csv": "x"}), 404, "NOT_FOUND")

    def test_an_answer_cannot_be_a_formula(self):
        for bad in ('=HYPERLINK("http://x")', "+1", "-1", "@SUM(A1)", "\t=1", "  =1"):
            self.assertEqual(safe_cell(bad), "'" + bad)
        self.assertEqual(safe_cell("A navy t-shirt"), "A navy t-shirt")
        text = results_csv(["a"], ['say "hi", =1'])
        self.assertEqual(list(csv.reader(io.StringIO(text)))[1], ["a", 'say "hi", =1'])

    def test_erasing_a_team_takes_its_runs(self):
        self.started()
        with Session(self.app.state.engine) as session:
            erase_bulk_runs(session, "another-team")
            self.assertEqual(session.query(BulkRun).count(), 1)
            erase_bulk_runs(session, self.org)
            self.assertEqual(session.query(BulkRun).count(), 0)


class Samples(unittest.TestCase):
    def test_five_thousand_different_rows_that_never_change(self):
        rows = bulk_samples.rows()
        self.assertEqual((len(rows), len(set(rows))), (5000, 5000))
        self.assertGreater(len({row.split(";")[0] for row in rows[:20]}), 15)
        # The device service's list is made from these rows. If this changes, that list must be made again.
        self.assertEqual(hashlib.sha256(bulk_samples.sample_csv().encode()).hexdigest(), "4498688dfe54a65306e48ff331b09ee7dfe7432cd694ff5c5635b79311d65736")


if __name__ == "__main__":
    unittest.main()
