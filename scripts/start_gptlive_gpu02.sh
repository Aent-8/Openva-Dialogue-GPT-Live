#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_ROOT"
ENV_FILE="${ENV_FILE:-$SCRIPT_ROOT/.env}"
PYTHON_BIN="${PIPECAT_PYTHON:-$(command -v python3)}"
PORT_VALUE="${PORT:-7862}"
PID_FILE="logs/gptlive_gpu02.pid"
LOG_FILE="logs/gptlive_gpu02.log"

set -a
. "$ENV_FILE"
set +a

export CUDA_VISIBLE_DEVICES=2
export MOTION_GPU=0
export RENDER_GPU=0
export ALLOW_SHARED_DYSTREAM_GPU=1
export PATH="$SCRIPT_ROOT/bin:$PATH"

RUNTIME_PATH="${GPT_LIVE_RUNTIME_PYTHONPATH:-$SCRIPT_ROOT/../.runtime_gptlive/site-packages}"
if [[ -d "$RUNTIME_PATH" ]]; then
  export PYTHONPATH="$RUNTIME_PATH${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -z "${SSL_CERT_FILE:-}" ]]; then
  cert_file="$($PYTHON_BIN -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"
  [[ -n "$cert_file" && -f "$cert_file" ]] && export SSL_CERT_FILE="$cert_file"
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg_bin="$($PYTHON_BIN -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null || true)"
  [[ -n "$ffmpeg_bin" && -x "$ffmpeg_bin" ]] && export PATH="$(dirname "$ffmpeg_bin"):$PATH"
fi

[[ "$DIALOG_BACKEND" == "gpt_live" ]] || { echo "DIALOG_BACKEND must be gpt_live" >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" || -n "${GPT_LIVE_API_KEY:-}" ]] || { echo "OPENAI_API_KEY is required" >&2; exit 1; }

mkdir -p logs
if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "GPT-Live GPU02 server already running pid=$old_pid" >&2
    exit 1
  fi
  rm -f "$PID_FILE"
fi

nohup "$PYTHON_BIN" -u server_mse.py \
  --port "$PORT_VALUE" --sample 1 --motion_gpu 0 --render_gpu 0 \
  --hop_ms 200 --feature_lag_frames 3 --denoising_steps 1 --segment_frames 4 \
  >"$LOG_FILE" 2>&1 &
server_pid=$!
echo "$server_pid" > "$PID_FILE"
echo "ready pid=$server_pid port=$PORT_VALUE log=$LOG_FILE gpu=2"
