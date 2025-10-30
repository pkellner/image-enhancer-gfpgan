#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")"/.. && pwd)"
cd "$ROOT_DIR"

# Prefer explicit PYTHON_BIN, then python3.11, then python3
if [ -n "${PYTHON_BIN:-}" ]; then
  PY_BIN="$PYTHON_BIN"
elif command -v python3.11 >/dev/null 2>&1; then
  PY_BIN=python3.11
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN=python3
else
  echo "Python 3.11+ is required. Please install python3.11 or set PYTHON_BIN." >&2
  exit 1
fi

echo "[setup] Creating venv at .venv using $PY_BIN"
$PY_BIN -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install --no-cache-dir -r python/requirements.txt

# Install sitecustomize shim into site-packages for preload
SITE_PKGS=$(python - << 'PY'
import site
for p in site.getsitepackages():
    if 'site-packages' in p:
        print(p)
        break
PY
)
if [ -n "$SITE_PKGS" ] && [ -d "$SITE_PKGS" ]; then
  cp "python/sitecustomize.py" "$SITE_PKGS/sitecustomize.py"
  echo "[setup] Installed sitecustomize shim to $SITE_PKGS"
fi

mkdir -p outputs jobs
echo "[setup] Done. Activate with: source .venv/bin/activate"


