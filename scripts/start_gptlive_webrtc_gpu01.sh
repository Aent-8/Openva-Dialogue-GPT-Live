#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_ROOT"
ENV_FILE="${ENV_FILE:-$SCRIPT_ROOT/.env}"
PYTHON_BIN="${PIPECAT_PYTHON:-$(command -v python3)}"
PORT_VALUE="${PORT:-7862}"
PID_FILE="logs/gptlive_webrtc_gpu01.pid"
LOG_FILE="logs/gptlive_webrtc_gpu01.log"

set -a
. "$ENV_FILE"
set +a

unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MOTION_GPU="${MOTION_GPU:-0}"
export RENDER_GPU="${RENDER_GPU:-1}"
export ALLOW_SHARED_DYSTREAM_GPU=0
export WEBRTC_H264_ENCODER="${WEBRTC_H264_ENCODER:-libx264}"
export GPT_LIVE_VC_DEVICE="${GPT_LIVE_VC_DEVICE:-cuda:1}"
export WEBRTC_UDP_RELAY_URL="${WEBRTC_UDP_RELAY_URL:-http://127.0.0.1:18999}"
export WEBRTC_LOCAL_IP="${WEBRTC_LOCAL_IP:-127.0.0.1}"
export WEBRTC_PUBLIC_IP="${WEBRTC_PUBLIC_IP:-127.0.0.1}"
export GPT_LIVE_START_CUSHION_MS="${GPT_LIVE_START_CUSHION_MS:-340}"
export GPT_LIVE_CONCEAL_WAIT_SEC="${GPT_LIVE_CONCEAL_WAIT_SEC:-0.40}"
export PATH="$SCRIPT_ROOT/bin:$PATH"

RUNTIME_PATH="${GPT_LIVE_RUNTIME_PYTHONPATH:-$SCRIPT_ROOT/../.runtime_gptlive/site-packages}"
if [[ -d "$RUNTIME_PATH" ]]; then
  export PYTHONPATH="$RUNTIME_PATH${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -z "${SSL_CERT_FILE:-}" ]]; then
  cert_file="$($PYTHON_BIN -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"
  [[ -n "$cert_file" && -f "$cert_file" ]] && export SSL_CERT_FILE="$cert_file"
fi

export PYTHONPATH="$SCRIPT_ROOT/research/listener/step1500${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p logs
if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "GPT-Live WebRTC server (dual-GPU) already running pid=$old_pid" >&2
    exit 1
  fi
  rm -f "$PID_FILE"
fi

nohup "$PYTHON_BIN" -u gptlive_webrtc_server.py --host 127.0.0.1 --port "$PORT_VALUE" >"$LOG_FILE" 2>&1 &
pid=$!
echo "$pid" > "$PID_FILE"
echo "ready pid=$pid port=$PORT_VALUE log=$LOG_FILE motion_gpu=$MOTION_GPU render_gpu=$RENDER_GPU transport=webrtc_udp"
