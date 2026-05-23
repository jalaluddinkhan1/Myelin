# syntax=docker/dockerfile:1.7
# Multi-stage build — final image is ~250 MB (no build tools, no cache).

# ---------------------------------------------------------------------------
# Stage 1: builder — install deps into a venv
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps needed to compile wheels (cryptography, asyncpg)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast wheel installs
RUN pip install --no-cache-dir uv==0.4.29

# Copy only the files needed to resolve deps
COPY pyproject.toml ./
COPY myelin/__init__.py myelin/

# Install all dependencies into /app/venv (no-editable for smaller image)
RUN uv venv /app/venv && \
    . /app/venv/bin/activate && \
    uv pip install --no-cache ".[proxy]"

# Now copy full source and install the package itself
COPY . .
RUN . /app/venv/bin/activate && uv pip install --no-cache --no-deps -e .

# ---------------------------------------------------------------------------
# Stage 2: runtime — minimal image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="Myelin" \
      org.opencontainers.image.description="Universal Cognitive Memory Adapter" \
      org.opencontainers.image.version="0.1.0"

# Create a non-root user
RUN groupadd --gid 1001 myelin && \
    useradd --uid 1001 --gid myelin --shell /bin/bash --create-home myelin

WORKDIR /app

# Copy venv from builder
COPY --from=builder /app/venv /app/venv
# Copy source (needed for editable install paths)
COPY --from=builder /build /app/src

# Activate venv
ENV PATH="/app/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app/src"

# Copy alembic config for migration entrypoint
COPY --from=builder /build/alembic.ini /app/alembic.ini
COPY --from=builder /build/alembic /app/alembic

USER myelin

EXPOSE 8000

# Default: run the FastAPI proxy server
# Override CMD to run migrations: ["alembic", "upgrade", "head"]
CMD ["uvicorn", "myelin.proxy.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
