# ekido-platform

The platform is Ekido's Python FastAPI service for accounts, teams,
datasets, quotes, training orders, payments and inference access.

The service listens on 127.0.0.1:8010 and its tables live in the `platform` schema.

Each HTTP response returns `X-Request-Id`. Look for it in the JSON request log and on calls to the Coordinator.

Part of [Ekido](https://github.com/ekido-ai): your own small AI model, trained on spare devices and paid for only when it works. The API contract and the evidence behind every number live in [ekido-core](https://github.com/ekido-ai/ekido-core).

## How it fits

The web app calls the [public API](https://github.com/ekido-ai/ekido-core/blob/main/docs/api/v1.yaml).
The platform checks ownership and sends training jobs to the coordinator.
The Rust inference service uses the platform to authorize model requests.
Customers pay for passing results. Razorpay runs in test mode. No real money.

## Run locally

Use Bash, Git and a clean Python 3.12 environment at the repository root.
This setup uses the image's core release. For CI parity, substitute v0.4.6
in the install command. Both Python jobs in [CI](.github/workflows/ci.yml) use that tag.

```bash
python -m pip install "ekido-core @ git+https://github.com/ekido-ai/ekido-core@v0.4.7#subdirectory=packages/ekido_core" "sqlalchemy>=2" "fastapi>=0.115" httpx pydantic-settings websockets "uvicorn>=0.30" web3 "pyyaml==6.0.2" "fpdf2>=2.8,<3" "redis==6.4.0" "fakeredis[lua]==2.41.0"
python -m uvicorn ekido_platform.main:create_app --factory --port 8010
```

Open [health](http://localhost:8010/healthz). The default database is in-memory
SQLite. Restarting clears it. This starts the API without a model engine.

- `TRUSTED_PROXIES` accepts comma-separated IPv4 or IPv6 addresses or CIDRs (no /0) for forwarded client limits only. Empty keeps the existing loopback rules.
- `INFERENCE_ALLOWED_ENGINE_HOSTS` accepts comma-separated exact lowercase DNS names for manifest engines (no ports or wildcards). Empty allows only numeric loopback.

## Lock customer rows in the database

Apply migration 0013 first. Empty `DATA_KEY_WRAP` (the default) leaves new rows readable. On a server install the `kms` extra and set
`DATA_KEY_WRAP=kms` with KMS Encrypt and Decrypt access (`KMS_KEY_ID=alias/ekido-data`, `KMS_REGION=ap-south-1` by default).
For local tests use `DATA_KEY_WRAP=local` with a persistent age secret in `LOCAL_WRAP_IDENTITY`. Keep the wrapping key separate from
the database and available for restores. Losing it makes locked rows unreadable.

Once all writers use the same wrapper, run `python -m ekido_platform.data_lock --dry-run` to count plain files, then
`python -m ekido_platform.data_lock` to lock them. Each file is checked before commit. Rerunning skips locked files.

A new logical dump alone cannot reveal locked uploads, generated examples or combined training rows. Hashes, sizes, counts and
other metadata remain readable. The running Platform can still read the rows and the training device receives them. Earlier dumps
still contain readable rows. This setting covers only the Platform database.

## Test

Stop the server and run in the same shell.

```bash
python -m unittest discover -s tests
```

CI also checks PostgreSQL migrations and runs with Valkey.

## Build and deploy

The [Dockerfile](Dockerfile) pins core v0.4.7. A push to `main` builds,
smoke-tests and publishes `ghcr.io/ekido-ai/ekido-platform` tagged with
the full commit. Merging does not deploy it.

Live runs systemd services. Kubernetes files live in ekido-infra, but the
live server does not run Kubernetes. In ekido-infra, `python tools/promote.py`
prepares a reviewed pull request updating `deploy.live.json`. Live runs
those exact commits. Revert that pull request to roll back.

## Read more

[Assistant previews](docs/assistant-preview.md) · [Inference authority](docs/inference-authority.md) · [Savings evidence](docs/savings-evidence.md)

## Rules

- Every change is a pull request with the full report (the PR template); the **Gate** check refuses it otherwise.
- Testnet and test money only. Never commit keys, `.env` contents, wallet keys or customer data.
- Every number we quote is measured and has its raw file.

Licence: all rights reserved (see [LICENSE](LICENSE)).
