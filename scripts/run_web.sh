#!/usr/bin/env bash
# Levanta el frontend de SIDIF-Andes.
#
#   ./scripts/run_web.sh          # http://localhost:5173
#
# Requiere el API corriendo en el puerto 8000 (./scripts/run_api.sh en otra terminal):
# Vite hace proxy de /api hacia allí.
set -euo pipefail

cd "$(dirname "$0")/../web"

if [ ! -d node_modules ]; then
  echo "[SIDIF] Instalando dependencias de Node..."
  npm install
fi

if ! curl -sf http://localhost:8000/api/health >/dev/null 2>&1; then
  echo "[SIDIF] Aviso: el API no responde en http://localhost:8000"
  echo "[SIDIF] Levantarlo en otra terminal con: ./scripts/run_api.sh"
fi

echo "[SIDIF] Frontend en http://localhost:5173"
exec npm run dev
