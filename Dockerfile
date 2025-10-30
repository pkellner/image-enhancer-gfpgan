## Multi-stage image:
## 1) Build TypeScript with Node 22
## 2) Runtime on Node 22 + Python 3.11 and required libs

FROM node:22-bookworm-slim AS nodebuild

WORKDIR /app
COPY package.json package-lock.json* tsconfig.json ./
RUN npm ci
COPY src ./src
COPY public ./public
RUN npm run build

FROM node:22-bookworm-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for Python + OpenCV + build toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git git-lfs \
    python3 python3-venv python3-pip \
    libgl1 libglib2.0-0 \
    build-essential patch liblmdb-dev \
  && rm -rf /var/lib/apt/lists/*

# Initialize git-lfs (harmless if unused)
RUN git lfs install || true

WORKDIR /app

# Install Node runtime deps (prod only)
COPY package.json package-lock.json* ./
RUN npm ci --omit=dev || npm install --omit=dev

# Bring built server and static assets
COPY --from=nodebuild /app/dist ./dist
COPY --from=nodebuild /app/public ./public

# Python code and scripts
COPY python ./python
COPY scripts ./scripts

# Create venv and install Python deps
ENV LMDB_FORCE_SYSTEM=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/python \
    PORT=9200 \
    PREDICTION_TIMEOUT_MS=180000

RUN python3 -m venv .venv \
  && . .venv/bin/activate \
  && pip install --upgrade pip \
  && pip install -r python/requirements.txt

# Expose venv Python on PATH and set explicit binary for the Node server
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHON_BIN=/app/.venv/bin/python

# Prefetch GFPGAN model weights at build time to avoid runtime downloads
RUN python - <<'PY'
try:
    from gfpgan_runner import ensure_gfpgan_model
    print(ensure_gfpgan_model('GFPGANv1.4'))
except Exception as e:
    # If build has no egress, skip prefetch; runtime will download on first request
    print('Prefetch skipped:', e)
PY

EXPOSE 9200

CMD ["node", "--enable-source-maps", "dist/server.js"]


