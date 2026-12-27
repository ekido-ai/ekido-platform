"""Lock customer rows before they reach the database. Only the wrapped identity goes beside the bytes."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ekido_core import jobkeys
from ekido_core.jobkeys import IdentityWrapper

from .accounts import AccountError
from .models import new_id

if TYPE_CHECKING:
    from .main import Settings
    from .v1_datasets import Dataset
    from .v1_distill import Distillation


class DataLockError(AccountError):
    def __init__(self):
        super().__init__("DATA_LOCK_FAILED", "Could not protect or verify the stored examples. Check the wrapping key and data.", 503)


def make_wrapper(settings: Settings) -> IdentityWrapper | None:
    if settings.data_key_wrap == "":
        return None
    if settings.data_key_wrap == "kms":
        try:
            return jobkeys.KmsWrapper.from_boto3(region_name=settings.kms_region, key_id=settings.kms_key_id)
        except Exception:
            raise ValueError("Could not configure DATA_KEY_WRAP=kms. Check the kms extra and KMS settings.") from None
    if settings.data_key_wrap == "local":
        if not settings.local_wrap_identity:
            raise ValueError("DATA_KEY_WRAP=local needs LOCAL_WRAP_IDENTITY so data survives a restart")
        try:
            return jobkeys.LocalWrapper(settings.local_wrap_identity)
        except jobkeys.JobKeyError:
            raise ValueError("LOCAL_WRAP_IDENTITY must be a valid age secret key") from None
    raise ValueError("DATA_KEY_WRAP must be empty, 'kms' or 'local'")


def _lock(plain: bytes, context: str, wrapper: IdentityWrapper | None) -> tuple[bytes, bytes | None]:
    if wrapper is None:
        return plain, None
    try:
        key = jobkeys.create_job_key()
        return jobkeys.encrypt_bytes(plain, key.recipient), wrapper.wrap(key.identity, context)
    except Exception:
        raise DataLockError() from None


def _read(blob: bytes | None, wrapped: bytes | None, context: str, sha256: str | None, wrapper: IdentityWrapper | None) -> bytes:
    if blob is None or (wrapped is not None and wrapper is None):
        raise DataLockError()
    if wrapped is not None:
        try:
            blob = jobkeys.decrypt_bytes(blob, wrapper.unwrap(wrapped, context))
        except Exception:
            raise DataLockError() from None
    if jobkeys.sha256_hex(blob) != sha256:
        raise DataLockError()
    return blob


def read_dataset(row: Dataset, wrapper: IdentityWrapper | None) -> bytes:
    return _read(row.content, row.wrapped_key, f"platform/dataset/{row.id}", row.sha256, wrapper)


def read_generated(row: Distillation, wrapper: IdentityWrapper | None) -> bytes:
    return _read(row.generated, row.generated_wrapped_key, f"platform/distillation/{row.id}", row.generated_sha256, wrapper)


def store_dataset(row: Dataset, plain: bytes, wrapper: IdentityWrapper | None) -> None:
    if row.id is None:
        row.id = new_id()  # bind the key before the first INSERT
    row.content, row.wrapped_key = _lock(plain, f"platform/dataset/{row.id}", wrapper)
    row.sha256, row.bytes = jobkeys.sha256_hex(plain), len(plain)


def store_generated(row: Distillation, plain: bytes, wrapper: IdentityWrapper | None) -> None:
    row.generated, row.generated_wrapped_key = _lock(plain, f"platform/distillation/{row.id}", wrapper)
    row.generated_sha256 = jobkeys.sha256_hex(plain)


def lock_existing(engine: Engine, wrapper: IdentityWrapper | None, *, dry_run: bool = False) -> None:
    from .v1_datasets import Dataset
    from .v1_distill import Distillation

    if wrapper is None and not dry_run:
        raise ValueError("Set DATA_KEY_WRAP before locking existing rows")
    for model, key, pending, read, store in (
        (Dataset, Dataset.wrapped_key, Dataset.wrapped_key.is_(None), read_dataset, store_dataset),
        (Distillation, Distillation.generated_wrapped_key, Distillation.generated.is_not(None) & Distillation.generated_wrapped_key.is_(None), read_generated, store_generated),
    ):
        with Session(engine) as session:
            count = session.scalar(select(func.count()).select_from(model).where(pending))
        print(f"{model.__tablename__} pending={count}")
        if dry_run:
            continue
        last = None
        total = 0
        while True:
            query = select(model).where(pending).order_by(model.id).limit(1).with_for_update()
            if last is not None:
                query = query.where(model.id > last)
            with Session(engine) as session, session.begin():
                row = session.scalar(query)
                if row is None:
                    break
                last = row.id
                print(f"id={last}", flush=True)
                plain = read(row, None)
                store(row, plain, wrapper)
                session.flush()
                session.refresh(row)
                if getattr(row, key.key) is None or read(row, wrapper) != plain:
                    raise DataLockError()
            total += 1
        print(f"{model.__tablename__} locked={total}")


def main() -> None:
    from .main import Settings, create_engine_for

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        settings = Settings()
        wrapper = None if args.dry_run else make_wrapper(settings)
        engine = create_engine_for(settings.database_url, settings)
        try:
            lock_existing(engine, wrapper, dry_run=args.dry_run)
        finally:
            engine.dispose()
    except Exception as exc:
        raise SystemExit(f"failed: {type(exc).__name__}") from None  # the kind only: a message could hold a setting or a row


if __name__ == "__main__":
    main()
