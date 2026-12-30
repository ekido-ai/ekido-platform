"""The same paid jobs and review samples with the database locked."""

import io
import os
import sys
import traceback
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from sqlalchemy import select
from sqlalchemy.orm import Session

from ekido_core import jobkeys
from ekido_platform import data_lock
from ekido_platform.main import Settings, create_app
from ekido_platform.v1_datasets import Dataset, Quote
from ekido_platform.v1_distill import Distillation
from tests import test_datasets_quotes, test_distill


class DataLock(unittest.TestCase):
    def setUp(self):
        self.secret = jobkeys.create_job_key().identity
        self.wrapper = jobkeys.LocalWrapper(self.secret)

    def test_paid_jobs(self):
        for mode in ("", "local"):
            with self.subTest(mode=mode), patch.dict(os.environ, DATA_KEY_WRAP=mode, LOCAL_WRAP_IDENTITY=self.secret):
                flow = test_datasets_quotes.Flow()
                flow.setUp()
                dataset, quote, _ = flow.paid_quote()
                response = flow.post(f"/v1/orgs/{flow.org}/jobs", {"quote_id": quote["quote_id"]})
                self.assertEqual(response.status_code, 201)
                blob = flow.calls[0][2]
                self.assertIn(b"Ticket number 0", blob)
                self.assertEqual(jobkeys.sha256_hex(blob), quote["dataset_sha256"])
                with Session(flow.app.state.engine) as session:
                    row = session.get(Dataset, dataset["dataset_id"])
                    self.assertEqual((row.bytes, row.sha256), (len(blob), dataset["sha256"]))
                    self.assertEqual(row.wrapped_key is None, not mode)
                    self.assertEqual(b"Ticket number 0" in row.content, not mode)
                    self.assertEqual(data_lock.read_dataset(row, self.wrapper), blob)
                flow.client.close()
                flow.app.state.engine.dispose()

    def test_wrong_row_table_key_damage_and_missing_wrapper(self):
        plain = b"known customer ticket"
        a, b = Dataset(), Dataset()
        data_lock.store_dataset(a, plain, self.wrapper)
        data_lock.store_dataset(b, plain, self.wrapper)
        self.assertNotEqual(a.content, b.content)
        other = Distillation(id=a.id, generated=a.content, generated_wrapped_key=a.wrapped_key, generated_sha256=a.sha256)
        b.wrapped_key = a.wrapped_key
        with self.assertRaises(data_lock.DataLockError):
            data_lock.read_dataset(b, self.wrapper)
        b.content = a.content  # even moving both blobs with matching hashes must fail
        damaged = Dataset(id=a.id, content=a.content[:-1], wrapped_key=a.wrapped_key, sha256=a.sha256)
        old = Dataset(id=a.id, content=plain, sha256="0" * 64)
        with self.assertNoLogs(level="DEBUG"):
            for read, row, wrapper in ((data_lock.read_generated, other, self.wrapper), (data_lock.read_dataset, b, self.wrapper),
                                       (data_lock.read_dataset, a, None), (data_lock.read_dataset, a, jobkeys.LocalWrapper()),
                                       (data_lock.read_dataset, damaged, self.wrapper), (data_lock.read_dataset, old, self.wrapper)):
                with self.assertRaises(data_lock.DataLockError) as caught:
                    read(row, wrapper)
                error = "".join(traceback.format_exception(caught.exception))
                for value in (plain.decode(), self.secret, "AGE-SECRET-KEY-", repr(a.wrapped_key)):
                    self.assertNotIn(value, error)

    def test_startup_refuses_bad_settings_without_echoing_them(self):
        with self.assertNoLogs(level="DEBUG"):
            for mode, identity in ((self.secret, ""), ("other", ""), ("local", ""), ("local", self.secret + "broken")):
                settings = Settings(_env_file=None, data_key_wrap=mode, local_wrap_identity=identity)
                with self.assertRaises(ValueError) as caught:
                    create_app(settings)
                self.assertNotIn(self.secret, repr(settings) + "".join(traceback.format_exception(caught.exception)))

    def test_kms_settings_without_contacting_aws(self):
        with patch.object(jobkeys.KmsWrapper, "from_boto3") as make:
            data_lock.make_wrapper(Settings(_env_file=None, data_key_wrap="kms"))
            make.assert_called_once_with(region_name="ap-south-1", key_id="alias/ekido-data")


class LockedReview(test_distill.Base):
    def setUp(self):
        self.secret = jobkeys.create_job_key().identity
        self.wrapper = jobkeys.LocalWrapper(self.secret)
        with patch.dict(os.environ, DATA_KEY_WRAP="local", LOCAL_WRAP_IDENTITY=self.secret):
            super().setUp()
        self.addCleanup(self.engine.dispose)

    def test_bad_generated_hash_returns_only_a_safe_error(self):
        _, did, _ = self.in_review()
        with Session(self.engine) as session:
            session.get(Distillation, did).generated_sha256 = "0" * 64
            session.commit()
        with self.assertLogs(level="INFO") as logs:
            response = self.client("asha@example.com").get(self.url(did))
        self.assertEqual((response.status_code, response.json()["error"]), (503, "DATA_LOCK_FAILED"))
        for value in (self.secret, "generated ticket", "AGE-SECRET-KEY-"):
            self.assertNotIn(value, response.text + str(logs.output))

    def test_review_regenerate_approve_and_erase(self):
        order_id, did, quote = self.in_review()
        client = self.client("asha@example.com")
        row = self.row(did)
        self.assertNotIn(b"generated ticket", row.generated)
        self.assertIn(b"generated ticket", data_lock.read_generated(row, self.wrapper))
        self.assertIn("generated ticket", client.get(self.url(did)).json()["sample"][0]["text"])
        self.assertEqual(client.post(self.url(did, "/regenerate")).status_code, 200)
        self.assertIsNone(self.row(did).generated_wrapped_key)
        self.assertEqual(self.report(did).status_code, 200)
        self.assertEqual(client.post(self.url(did, "/approve")).status_code, 201)
        with Session(self.engine) as session:
            combined = session.get(Dataset, self.row(did).training_dataset_id)
            self.assertNotIn(b"generated ticket", combined.content)
            self.assertIn(b"generated ticket", data_lock.read_dataset(combined, self.wrapper))
        self.assertEqual(client.delete("/v1/me").status_code, 409)
        with Session(self.engine) as session:
            self.app.state.payment_rail.settle(session, order_id, {"provider": quote["provider_budget_paise"]})
        self.assertEqual(client.delete("/v1/me").status_code, 202)
        with Session(self.engine) as session:
            for model in (Dataset, Distillation, Quote):
                self.assertIsNone(session.scalar(select(model)))

    def command(self, *args):
        output = io.StringIO()
        with patch("ekido_platform.main.Settings", return_value=self.app.state.settings), patch.object(sys, "argv", ["data_lock", *args]), redirect_stdout(output):
            data_lock.main()
        self.assertNotIn(self.secret, output.getvalue())
        self.assertNotIn("ticket", output.getvalue())
        return output.getvalue()

    def test_backfill_checks_the_stored_bytes_before_commit_and_runs_twice(self):
        _, did, _ = self.in_review()
        with Session(self.engine) as session:
            row = session.get(Distillation, did)
            dataset = session.get(Dataset, row.dataset_id)
            dataset.content, dataset.wrapped_key = data_lock.read_dataset(dataset, self.wrapper), None
            row.generated, row.generated_wrapped_key = data_lock.read_generated(row, self.wrapper), None
            session.commit()
        self.assertEqual(self.client("asha@example.com").get(self.url(did)).status_code, 200)
        self.assertEqual(self.command("--dry-run"), "datasets pending=1\ndistillations pending=1\n")
        with self.engine.begin() as connection:
            connection.exec_driver_sql("CREATE TRIGGER damage AFTER UPDATE ON distillations BEGIN UPDATE distillations SET generated = X'00' WHERE id = NEW.id; END")
        with self.assertRaises(SystemExit):
            self.command()
        self.assertIsNone(self.row(did).generated_wrapped_key)
        with self.engine.begin() as connection:
            connection.exec_driver_sql("DROP TRIGGER damage")
        result = self.command()
        self.assertIn("datasets pending=0", result)
        self.assertIn("distillations locked=1", result)
        key = self.row(did).generated_wrapped_key
        self.assertIsNotNone(key)
        self.assertEqual(self.command().count("locked=0"), 2)
        self.assertEqual(self.row(did).generated_wrapped_key, key)
        self.assertEqual(self.client("asha@example.com").get(self.url(did)).status_code, 200)
