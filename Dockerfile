FROM python:3.11-slim

WORKDIR /app

# System libraries open3d needs; curl for the health check.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv

# Dependencies first (cached until pyproject.toml / uv.lock change).
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

# The app itself, installed editable: a mounted ./src (development) is used as is.
COPY LICENSE README.md ./
COPY src/ src/
RUN uv sync --frozen --no-default-groups

# Listen on all interfaces inside the container; docker-compose.yml publishes
# the port on localhost only. /data is where your point clouds are mounted.
ENV HOST=0.0.0.0 \
    PORT=9090 \
    DATA_DIR=/data \
    WORKERS=1 \
    THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

EXPOSE 9090
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -fs "http://localhost:${PORT}/health" || exit 1

CMD ["/app/.venv/bin/pc-labeling"]
