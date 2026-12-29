<img src="https://raw.githubusercontent.com/ekido-ai/.github/main/profile/banner.svg" alt="Ekido: train on spare GPUs, pay only for what works" width="100%">

# ekido-platform

**The customer API: accounts, teams, datasets, quotes, test-mode payments, API keys and model access.**

[![CI](https://github.com/ekido-ai/ekido-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/ekido-ai/ekido-platform/actions/workflows/ci.yml)
![Licence](https://img.shields.io/badge/licence-all%20rights%20reserved-131E29)
![Language](https://img.shields.io/badge/language-Python%203.12-FE5000)

Status: prototype. Payments run in Razorpay test mode (no real money). Training settlement runs on Base Sepolia (testnet).

## What it does

- Serves the public API defined in [`ekido-core/docs/api/v1.yaml`](https://github.com/ekido-ai/ekido-core/blob/main/docs/api/v1.yaml).
- Manages accounts, teams, API keys, datasets, quotes, invoices, and data-export requests.
- Submits training jobs to `ekido-coordinator` and handles Razorpay test-mode payment flows.
- Acts as the authorization and usage authority for `ekido-inference`.
- Optionally encrypts stored dataset rows with `data_lock` (see [`docs/data-lock.md`](docs/data-lock.md)).
- Listens on port `8010` and returns `X-Request-Id` on every HTTP response.

## How it fits in Ekido

```mermaid
flowchart LR
  web[ekido-web] --> platform[ekido-platform]
  platform --> coord[ekido-coordinator]
  workers[ekido-workers] <--> coord
  coord --> contracts[ekido-contracts]
  coord --> core[ekido-core]
  inference[ekido-inference] --> platform
  platform -.-> devices[ekido-devices]
  infra[ekido-infra] -.-> coord
  style platform fill:#FE5000,stroke:#131E29,color:#FFFFFF
```

| Repository | Role |
| --- | --- |
| [ekido-core](https://github.com/ekido-ai/ekido-core) | Shared Python library, API specs, schemas, and experiment records |
| [ekido-coordinator](https://github.com/ekido-ai/ekido-coordinator) | Job scheduling, recovery, checkpoints, and settlement (Python) |
| [ekido-workers](https://github.com/ekido-ai/ekido-workers) | Provider agent, training runtime, verifier, and provider kit (Python) |
| [ekido-contracts](https://github.com/ekido-ai/ekido-contracts) | Escrow, provider registry, and proof anchor contracts (Solidity) |
| [ekido-inference](https://github.com/ekido-ai/ekido-inference) | Model serving gateway (Rust) |
| [ekido-devices](https://github.com/ekido-ai/ekido-devices) | Small pieces of AI work on phones, and the Windows app; early stage (Rust, Kotlin) |
| [ekido-web](https://github.com/ekido-ai/ekido-web) | Web app and in-browser PII remover (TypeScript, Rust/Wasm) |
| [ekido-infra](https://github.com/ekido-ai/ekido-infra) | Deployment configs, end-to-end tests, and operations runbook |
| [.github](https://github.com/ekido-ai/.github) | Organisation profile |

## Quick start

Use Python 3.12 and Bash. Dependencies match `.github/workflows/ci.yml`:

```bash
python -m pip install "sqlalchemy>=2" "fastapi>=0.115" httpx "fpdf2>=2.8,<3" pydantic-settings websockets "uvicorn>=0.30" eth-account web3 "pyyaml==6.0.2" "redis==6.4.0" "fakeredis[lua]==2.41.0" "ekido-core @ git+https://github.com/ekido-ai/ekido-core@v0.4.7#subdirectory=packages/ekido_core"
python -m uvicorn ekido_platform.main:create_app --factory --port 8010
```

Check `http://localhost:8010/healthz`. The default database is in-memory SQLite, so restarting clears state.

## Tests

Run the unit suite:

```bash
python -m unittest discover -s tests
```

CI also tests against Valkey (`TEST_VALKEY_URL`) and PostgreSQL migrations:

```bash
DATABASE_URL="$SERVICE_URL" python -m alembic -c alembic/alembic.ini upgrade head
DATABASE_URL="$SERVICE_URL" python -m alembic -c alembic/alembic.ini check
TEST_DATABASE_URL="$SERVICE_URL" python -m unittest -v tests.test_postgres tests.test_inference_authority
DATABASE_URL="$SERVICE_URL" python -m alembic -c alembic/alembic.ini downgrade base
```

## Layout

| Path | Contents |
| --- | --- |
| `ekido_platform/` | FastAPI app, `v1_*` routers, payments, invoices, privacy, savings, `data_lock` |
| `alembic/` | Database migrations targeting the `platform` schema |
| `tests/` | Unit, Valkey, and PostgreSQL tests |
| `docs/` | Assistant preview, inference authority, and savings evidence notes |
| `Dockerfile` | Container image pinned to `ekido-core` `v0.4.7` |

## Configuration

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Database connection URL (defaults to in-memory SQLite) |
| `TRUSTED_PROXIES` | Comma-separated proxy IPs or CIDRs (no `/0`) for forwarded client limits |
| `INFERENCE_ALLOWED_ENGINE_HOSTS` | Comma-separated lowercase DNS names allowed for engine manifests (empty allows numeric loopback) |
| `DATA_KEY_WRAP` | Row encryption mode: empty (default), `local`, or `kms` |
| `LOCAL_WRAP_IDENTITY` | Age secret identity when `DATA_KEY_WRAP=local` |
| `KMS_KEY_ID` / `KMS_REGION` | KMS key alias and region when `DATA_KEY_WRAP=kms` |

Losing the wrapping key makes locked rows unreadable, so read [`docs/data-lock.md`](docs/data-lock.md) first. To encrypt existing plain rows once `DATA_KEY_WRAP` is configured (after migration `0013`), run:

```bash
python -m ekido_platform.data_lock --dry-run
python -m ekido_platform.data_lock
```

Additional docs: [`docs/assistant-preview.md`](docs/assistant-preview.md), [`docs/inference-authority.md`](docs/inference-authority.md), and [`docs/savings-evidence.md`](docs/savings-evidence.md).

## Contributing

Open a pull request using `.github/pull_request_template.md`. The Gate workflow checks pull request reports before merge.

Merging to `main` builds `ghcr.io/ekido-ai/ekido-platform` and does not deploy to live. Promotions are managed in [ekido-infra](https://github.com/ekido-ai/ekido-infra).

## Licence

All rights reserved. See [`LICENSE`](LICENSE).
