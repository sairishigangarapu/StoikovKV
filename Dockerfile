# Production / Local-Cluster Dockerfile for StoikovKV Worker + Cluster Router
# Fast local CPU cluster build (default, ~30s):
#   docker compose -f docker-compose.cluster.yml up --build
# Full CUDA GPU build:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 \
#                --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 .
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY server /app/server
COPY config /app/config

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch \
    && python3 -m pip install --no-cache-dir -e ".[server]" \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin stoikov \
    && mkdir -p /shared/hikvp_cold \
    && chown -R stoikov:stoikov /app /shared/hikvp_cold

USER stoikov

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/router/topology || exit 1

CMD ["python3", "-m", "uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
