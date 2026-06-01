#!/usr/bin/env bash
# Launch the voice-meeting backend (FastAPI + WebSocket).
#
# Reads configuration from a local .env if present (see .env.example). Bind to
# 127.0.0.1 (reverse-proxied by nginx on the same host) or to a PRIVATE address
# so the backend is not exposed on the public internet directly.
set -euo pipefail

# Load .env from the repo root (one level up from deploy/), if present.
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [ -f "${ROOT_DIR}/.env" ]; then
  set -a; . "${ROOT_DIR}/.env"; set +a
fi

VENV="${MEETING_VENV:-${ROOT_DIR}/.venv}"
APP_DIR="${MEETING_APP_DIR:-${ROOT_DIR}/backend}"
HOST="${MEETING_HOST:-127.0.0.1}"
PORT="${MEETING_PORT:-8014}"

export MEETING_DATA="${MEETING_DATA:-${ROOT_DIR}/data}"
export DIARIZE_EVERY="${DIARIZE_EVERY:-6}"
# FunASR (diarization + windowed ASR) device. GPU is ~7x faster; set
# MEETING_DEVICE=cpu to force CPU. (Any TTS engine stays wherever you run it.)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MEETING_DEVICE="${MEETING_DEVICE:-cuda}"
export LOBBY_WINDOW_S="${LOBBY_WINDOW_S:-86400}"
export PYTHONPATH="${APP_DIR}"

# Ensure the web deps exist (funasr/torch/etc. should already be in the venv).
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${VENV}/bin/python3" -q \
    fastapi "uvicorn[standard]" opencc-python-reimplemented >/dev/null 2>&1 || true
fi

echo "[meeting] serving on ${HOST}:${PORT} (data=${MEETING_DATA}, cadence=${DIARIZE_EVERY}s, device=${MEETING_DEVICE})"
cd "${APP_DIR}"
exec "${VENV}/bin/python3" -m uvicorn app:app --host "${HOST}" --port "${PORT}" --ws-max-size 16777216
