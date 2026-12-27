import io
import runpy
import sys
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sqlalchemy import event, inspect
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ekido_platform.main import Settings, create_app, create_engine_for


class Resources(unittest.TestCase):
    def test_pool_defaults_overrides_and_memory_sqlite(self):
        default = Settings(_env_file=None)
        self.assertEqual((default.pool_size, default.max_overflow, default.pool_timeout, default.pool_pre_ping), (5, 10, 30, True))
        settings = Settings(_env_file=None, pool_size=2, max_overflow=1, pool_timeout=7, pool_pre_ping=False)
        with patch("ekido_platform.main.create_engine") as create:
            create_engine_for("postgresql://localhost/example", settings)
            create.assert_called_once_with("postgresql://localhost/example", pool_size=2, max_overflow=1, pool_timeout=7, pool_pre_ping=False)
        self.assertIsInstance(create_engine_for("sqlite://").pool, StaticPool)

    def test_index_migration_round_trip(self):
        engine = create_app(Settings(_env_file=None, database_url="sqlite://")).state.engine
        self.addCleanup(engine.dispose)
        path = Path(__file__).resolve().parents[1] / "alembic/versions/0014_query_indexes.py"
        with engine.begin() as conn:
            # Run the actual DDL even in the lightweight test environment without Alembic.
            with patch.dict(sys.modules, {"alembic": Mock(op=Mock(execute=conn.exec_driver_sql))}):
                migration = runpy.run_path(str(path))
            self.assertEqual(migration["down_revision"], "0013")

            def indexes():
                db = inspect(conn)
                return {i["name"]: i["column_names"] for table in db.get_table_names() for i in db.get_indexes(table)}

            before = indexes()
            migration["downgrade"]()
            self.assertEqual(len(before) - len(indexes()), 4)
            migration["upgrade"]()
            self.assertEqual(indexes(), before)

    def test_download_50_mib_and_oversize(self):
        import asyncio
        from ekido_platform import v1_customer_jobs as jobs

        class Source:
            remaining = 50 * 1024 * 1024

            def read(self, size):
                n = min(size, self.remaining)
                self.remaining -= n
                return b"x" * n

        async def consume():
            response = jobs.model_response(Source(), "model.zip", jobs.MAX_MODEL_BYTES)
            size = 0

            async def send(message):
                nonlocal size
                size += len(message.get("body", b""))

            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
            self.assertTrue(response.file.closed)
            self.assertEqual(size, Source.remaining)
            self.assertEqual(response.headers["content-length"], str(size))

        tracemalloc.start()
        try:
            asyncio.run(consume())
            self.assertLess(tracemalloc.get_traced_memory()[1], 5 * 1024 * 1024)
        finally:
            tracemalloc.stop()
        with self.assertRaises(jobs.AccountError) as error:
            jobs.model_response(io.BytesIO(b"x" * 11), "large.zip", 10)
        self.assertEqual(error.exception.status, 502)

    def test_disk_space_before_model_download(self):
        from ekido_platform.model_download import AccountError, model_response

        with patch("ekido_platform.model_download.shutil.disk_usage", return_value=Mock(free=19)):
            source = Mock(length=10)
            with self.assertRaises(AccountError) as error:
                model_response(source, "model.zip", 100)
            self.assertEqual(error.exception.status, 503)
            source.read.assert_not_called()

    def test_a_file_cut_off_on_the_way_is_not_served_as_a_whole_one(self):
        from ekido_platform.model_download import AccountError, model_response

        source = io.BytesIO(b"a" * 9)
        source.length = 10  # what http.client keeps from Content-Length; its read() returns the short data without an error
        with self.assertRaises(AccountError) as error:
            model_response(source, "model.zip", 100)
        self.assertEqual(error.exception.status, 503)

    def test_unknown_size_still_checks_the_disk(self):
        from ekido_platform.model_download import AccountError, model_response

        with patch("ekido_platform.model_download.shutil.disk_usage", return_value=Mock(free=19)):
            with self.assertRaises(AccountError) as error:
                model_response(io.BytesIO(b"a" * 10), "model.zip", 100)
            self.assertEqual(error.exception.status, 503)

    def test_metadata_leaves_files_out_of_sql(self):
        from ekido_platform.v1_datasets import Dataset
        from ekido_platform.v1_distill import AccountError, own
        engine = create_app(Settings(_env_file=None, database_url="sqlite://")).state.engine
        sql = []
        event.listen(engine, "before_cursor_execute", lambda c, cur, query, *args: sql.append(query))
        with Session(engine) as session:
            session.get(Dataset, "missing")
            with self.assertRaises(AccountError):
                own(session, "team", "missing")
        self.assertEqual(len(sql), 2)
        self.assertNotIn("datasets.content", sql[0])
        self.assertNotIn("distillations.generated,", sql[1])

    def test_job_list_releases_both_sessions_and_batches_payments(self):
        try:
            import test_customer_jobs as jobs
        except ImportError:
            from tests import test_customer_jobs as jobs
        from ekido_platform.accounts import JobOwner
        fixture = jobs.CustomerJobs()
        fixture.setUp()
        engine = fixture.app.state.engine
        with Session(engine) as session:
            session.add(JobOwner(job_id="second", org_id=fixture.org))
            session.commit()
        sql, active, calls = [], [], []
        event.listen(engine, "before_cursor_execute", lambda c, cur, query, *args: sql.append(query))
        event.listen(engine, "checkout", lambda *args: active.append(1))
        event.listen(engine, "checkin", lambda *args: active.pop())
        original = fixture.app.state.coordinator_get

        def read(method, path):
            calls.append(len(active))
            return original(method, path.replace("second", jobs.JOB))

        fixture.app.state.coordinator_get = read
        response = fixture.client.get(f"/v1/orgs/{fixture.org}/jobs")
        self.assertEqual(len(response.json()), 2)
        self.assertEqual(calls, [0] * 4)
        queries = [query for query in sql if "payment_orders" in query]
        self.assertEqual(len(queries), 1)
        self.assertNotIn("payment_orders.quote", queries[0])

    def test_upload_and_paid_starts_release_connections(self):
        try:
            import test_datasets_quotes as datasets
            import test_distill as distill
        except ImportError:
            from tests import test_datasets_quotes as datasets, test_distill as distill
        from ekido_platform import data_lock

        for fixture in (datasets.Flow(), distill.Base()):
            fixture.setUp()
            engine = fixture.app.state.engine
            self.addCleanup(engine.dispose)
            calls, active = [], []
            event.listen(engine, "checkout", lambda *args: active.append(1))
            event.listen(engine, "checkin", lambda *args: active.pop())
            original = fixture.app.state.coordinator_post

            def checked(*args):
                calls.append(len(active))
                return original(*args)

            if isinstance(fixture, datasets.Flow):
                store = data_lock.store_dataset

                def upload(*args):
                    self.assertEqual(len(active), 0)
                    return store(*args)

                with patch.object(data_lock, "store_dataset", upload):
                    _, quote, _ = fixture.paid_quote()
                fixture.app.state.coordinator_post = checked
                response = fixture.post(f"/v1/orgs/{fixture.org}/jobs", {"quote_id": quote["quote_id"]})
            else:
                _, did, _ = fixture.in_review()
                fixture.app.state.coordinator_post = checked
                response = fixture.client("asha@example.com").post(fixture.url(did, "/approve"))
            self.assertEqual(response.status_code, 201)
            self.assertTrue(calls)
            self.assertEqual(set(calls), {0})
