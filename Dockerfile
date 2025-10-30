# Multi-arch (arm64, amd64) friendly image with Python 3.11 + Node 22
# Runs CPU-only (or MPS on macOS host outside Docker). CUDA is not used.

FROM python:3.11-slim AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for OpenCV and building
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git git-lfs \
    libgl1 libglib2.0-0 \
    build-essential patch liblmdb-dev \
    && rm -rf /var/lib/apt/lists/*

# Ensure git-lfs is initialized (harmless if unused)
RUN git lfs install || true

# Install Node.js 22
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
  && apt-get update && apt-get install -y --no-install-recommends nodejs \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy Node files and install
COPY package.json package-lock.json* tsconfig.json ./
RUN npm ci || npm install

# Copy source
COPY src ./src
COPY public ./public
COPY scripts ./scripts
COPY python ./python

# Python venv and deps (robust: use system lmdb and available toolchain)
ENV LMDB_FORCE_SYSTEM=1 \
    PIP_NO_CACHE_DIR=1
RUN python -m venv .venv \
  && . .venv/bin/activate \
  && pip install --upgrade pip \
  && pip install -r python/requirements.txt

# sitecustomize shim: ensure Python finds it
ENV PYTHONPATH=/app/python

# Prefetch GFPGAN model weights at build time to avoid runtime downloads
RUN . .venv/bin/activate \
  && python - <<'PY'
from gfpgan_runner import ensure_gfpgan_model
print(ensure_gfpgan_model('GFPGANv1.4'))
PY

ENV PORT=9200 \
    PYTHON_BIN=/app/.venv/bin/python \
    PREDICTION_TIMEOUT_MS=180000

EXPOSE 9200

CMD ["npx", "tsx", "src/server.ts"]


