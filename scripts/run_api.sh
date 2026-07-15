#!/usr/bin/env bash
# Levanta el API de SIDIF-Andes.
#
#   ./scripts/run_api.sh          # http://localhost:8000
#   API_PORT=9000 ./scripts/run_api.sh
#
# Documentación interactiva en /docs
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  echo "[SIDIF] No hay .env; copiando desde .env.example"
  cp .env.example .env
fi

PYTHON="${PYTHON:-python}"
if [ -x ".venv/Scripts/python.exe" ]; then
  PYTHON=".venv/Scripts/python.exe"   # Windows
elif [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"           # Linux / macOS
fi

HOST="${API_HOST:-0.0.0.0}"
PORT="${API_PORT:-8000}"

echo "[SIDIF] API en http://localhost:${PORT}  ·  documentación en /docs"
exec "$PYTHON" -m uvicorn api.main:app --reload --host "$HOST" --port "$PORT"
