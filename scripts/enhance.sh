#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: $0 <input_image> <output_image>" >&2
  exit 1
fi

IN="$1"
OUT="$2"
HOST="${HOST:-http://localhost:9200}"
TIMEOUT_SEC="${TIMEOUT_SEC:-300}"

if [ ! -f "$IN" ]; then
  echo "Input file not found: $IN" >&2
  exit 1
fi

MIME=$(file -Ib "$IN" | cut -d';' -f1)
# Portable base64 (mac: -i, linux: use stdin). Use stdin for both.
B64=$(base64 < "$IN" | tr -d '\n')
DATA="data:$MIME;base64,$B64"

REQ=$(cat <<JSON
{ "version": "local-gfpgan", "input": { "img": "$DATA", "version": "v1.4", "scale": 1, "weight": 0.9, "bg_upsampler": "none", "denoise_strength": 0.7 } }
JSON
)

RESP=$(curl -s --max-time "$TIMEOUT_SEC" -X POST "$HOST/v1/predictions" -H 'content-type: application/json' --data "$REQ")

if command -v jq >/dev/null 2>&1; then
  STATUS=$(printf '%s' "$RESP" | jq -r '.status')
  OUTPUT=$(printf '%s' "$RESP" | jq -r '.output // ""')
  ERR=$(printf '%s' "$RESP" | jq -r '.error // ""')
else
  STATUS=$(printf '%s' "$RESP" | sed -n 's/.*"status":"\([^"]*\)".*/\1/p')
  OUTPUT=$(printf '%s' "$RESP" | sed -n 's/.*"output":"\([^"]*\)".*/\1/p')
  ERR=$(printf '%s' "$RESP" | sed -n 's/.*"error":"\([^"]*\)".*/\1/p')
fi

if [ "$STATUS" != "succeeded" ]; then
  echo "Enhance failed: $ERR" >&2
  exit 2
fi

curl -s --max-time "$TIMEOUT_SEC" "$HOST$OUTPUT" -o "$OUT"
echo "Wrote $OUT"
if command -v open >/dev/null 2>&1; then
  open "$OUT" || true
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$OUT" || true
fi


