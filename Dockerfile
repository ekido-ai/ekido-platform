FROM python:3.12-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates
RUN git clone --depth 1 --branch v0.4.7 https://github.com/ekido-ai/ekido-core.git /core \
    && test "$(git -C /core rev-parse HEAD)" = 61c7b84c39fe00fc3a18a851e3e87b830cf2b31c
COPY image-constraints.txt .
RUN python -m venv /venv \
    && /venv/bin/pip install --no-cache-dir --no-compile -c image-constraints.txt \
        /core/packages/ekido_core \
        fastapi uvicorn websockets sqlalchemy alembic psycopg psycopg-binary pydantic-settings boto3 fpdf2 httpx redis webauthn \
    && /venv/bin/pip check

FROM python:3.12-slim-bookworm
ENV PATH=/venv/bin:$PATH HOME=/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/ekido/app
COPY --from=build /venv /venv
USER 10001:10001
COPY alembic ./alembic
COPY ekido_platform ./ekido_platform
ENV DATABASE_URL=sqlite:////data/platform.db UVICORN_HOST=0.0.0.0 UVICORN_PORT=8010
EXPOSE 8010
CMD ["python", "-m", "uvicorn", "ekido_platform.main:create_app", "--factory"]
