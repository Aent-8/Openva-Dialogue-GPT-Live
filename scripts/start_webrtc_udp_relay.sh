#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_ROOT"
PYTHON_BIN="${PIPECAT_PYTHON:-$(command -v python3)}"
CONTROL_HOST="${WEBRTC_RELAY_CONTROL_HOST:-127.0.0.1}"
CONTROL_PORT="${WEBRTC_RELAY_CONTROL_PORT:-18999}"
PUBLIC_BIND_IP="${WEBRTC_RELAY_PUBLIC_BIND_IP:-0.0.0.0}"
INTERNAL_BIND_IP="${WEBRTC_RELAY_INTERNAL_BIND_IP:-$CONTROL_HOST}"
PID_FILE="logs/webrtc_udp_relay.pid"
LOG_FILE="logs/webrtc_udp_relay.log"

mkdir -p logs
if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "WebRTC UDP relay already running pid=$old_pid"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

nohup "$PYTHON_BIN" -u tools/webrtc_udp_relay.py \
  --control-host "$CONTROL_HOST" --control-port "$CONTROL_PORT" \
  --public-bind-ip "$PUBLIC_BIND_IP" --internal-bind-ip "$INTERNAL_BIND_IP" \
  >"$LOG_FILE" 2>&1 &
pid=$!
echo "$pid" > "$PID_FILE"
sleep 0.5
curl -s --noproxy '*' "http://$CONTROL_HOST:$CONTROL_PORT/health" && echo ""
echo "ready pid=$pid log=$LOG_FILE"
