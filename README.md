# Local GFPGAN Face Restoration API

A local HTTP API that mimics Replicate's `/v1/predictions` endpoints for GFPGAN face restoration, optimized for macOS Apple Silicon (M1–M4).

## Quick Start

### 1. Setup

```bash
# Install Python dependencies (creates venv and installs all packages)
bash scripts/setup.sh

# Install Node.js dependencies
npm install
```

### 2. Run

```bash
# Activate Python venv
source .venv/bin/activate

# Start server (runs on port 8000)
npm run dev
```

### 3. Test with an image

```bash
# Using the enhance script
./scripts/enhance.sh <input_image> <output_image>

# Or manually via curl
curl -X POST http://localhost:8000/v1/predictions \
  -H "Content-Type: application/json" \
  -d '{
    "version": "local-gfpgan",
    "input": {
      "img": "data:image/jpeg;base64,...",
      "version": "v1.4",
      "scale": 1,
      "weight": 0.9,
      "bg_upsampler": "none"
    }
  }'
```

## API Endpoints

- `POST /v1/predictions` - Create a new prediction (synchronous)
- `GET /v1/predictions/:id` - Get prediction status and result
- `POST /v1/predictions/:id/cancel` - Cancel a prediction
- `/outputs/*` - Static file serving for generated images

## Technology

- **API Server**: Fastify 5 + TypeScript (ESM)
- **Python Runner**: GFPGAN with MPS/CPU support
- **Device**: Auto-detects MPS (Apple Metal) or falls back to CPU
- **Image Decode**: OpenCV → Pillow fallback with truncated image support

## Requirements

- macOS (Apple Silicon)
- Python 3.11.x
- Node.js >= 20

## Directory Structure

```
/
├── src/server.ts              # Fastify server
├── python/
│   ├── gfpgan_runner.py      # GFPGAN runner
│   ├── requirements.txt      # Pinned Python deps
│   └── sitecustomize.py      # TorchVision shim
├── scripts/
│   ├── setup.sh              # Setup script
│   └── enhance.sh            # Client helper
├── outputs/                  # Generated images
└── jobs/                     # Prediction records
```

## Docker (Linux and macOS)

Build the image (multi-arch friendly):

```bash
docker build -t gfpgan-local .
```

Run the container:

```bash
# Maps port 9200, and persists outputs/jobs to the host
docker run --rm -it \
  -p 9200:9200 \
  -e PORT=9200 \
  -e PREDICTION_TIMEOUT_MS=180000 \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "$(pwd)/jobs:/app/jobs" \
  --name gfpgan-local \
  gfpgan-local
```

Test from the host while the container is running:

```bash
# Option A: Use the helper script on the host
./scripts/enhance.sh test/samples/face.jpg out.png

# Option B: Use curl directly
curl -s -X POST http://localhost:9200/v1/predictions \
  -H 'content-type: application/json' \
  -d @- <<'JSON' | jq
{ "version": "local-gfpgan", "input": { "img": "data:image/jpeg;base64,...." } }
JSON
```

Notes
- The Docker image runs CPU-only. MPS (Apple Metal) is available only when running natively on macOS, not in the container.
- If you see OpenCV missing system libs on Linux, make sure the host kernel supports running `python:3.11-slim` containers (the Dockerfile installs `libgl1` and `libglib2.0-0`).
- The image exposes port 9200 by default; override with `-e PORT=XXXX` and adjust the `-p` flag accordingly.

