FROM python:3.12.9-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

FROM python:3.12.9-slim-bookworm
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --create-home --uid 10001 api
COPY --from=build /app/.venv .venv/
COPY alembic.ini .
COPY migrations/ migrations/
COPY models/total_runs/tune_orig_3.pt models/total_runs/
USER api
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn radiography.main:create_app --factory --host 0.0.0.0 --port 8000"]
