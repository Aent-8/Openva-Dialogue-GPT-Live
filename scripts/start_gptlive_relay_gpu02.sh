#!/usr/bin/env bash
set -euo pipefail

# Run this script on the login node (infinity). It exposes the login-node
# OpenAI TCP relay on GPU02's loopback port expected by .env.gpu02.
SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU02_HOST="${GPU02_HOST:-gpu02}"
REMOTE_PORT="${GPT_LIVE_CONNECT_PORT:-17902}"
LOGIN_RELAY_HOST="${GPT_LIVE_LOGIN_RELAY_HOST:-127.0.0.1}"
LOGIN_RELAY_PORT="${GPT_LIVE_LOGIN_RELAY_PORT:-7897}"
PID_FILE="$SCRIPT_ROOT/logs/gptlive_relay_gpu02.pid"
LOG_FILE="$SCRIPT_ROOT/logs/gptlive_relay_gpu02.log"

mkdir -p "$(dirname "$PID_FILE")"

if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    if ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=8 "$GPU02_HOST" \
      "timeout 2 bash -c '</dev/tcp/127.0.0.1/$REMOTE_PORT'" >/dev/null 2>&1; then
      echo "GPT-Live relay already running pid=$old_pid gpu02_port=$REMOTE_PORT"
      exit 0
    fi
  fi
  rm -f "$PID_FILE"
fi

ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=20 -o ServerAliveCountMax=3 \
  "$GPU02_HOST" "bash -lc \"if timeout 2 bash -c '</dev/tcp/127.0.0.1/$REMOTE_PORT' >/dev/null 2>&1; then exit 0; else exit 1; fi\"" \
  >/dev/null 2>&1 && {
  echo "GPU02 port $REMOTE_PORT is already reachable; no new relay started"
  exit 0
} || true

nohup ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -N \
  -R "127.0.0.1:$REMOTE_PORT:$LOGIN_RELAY_HOST:$LOGIN_RELAY_PORT" \
  "$GPU02_HOST" >"$LOG_FILE" 2>&1 &
relay_pid=$!
echo "$relay_pid" > "$PID_FILE"

for _ in {1..10}; do
  if ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=8 "$GPU02_HOST" \
    "timeout 2 bash -c '</dev/tcp/127.0.0.1/$REMOTE_PORT'" >/dev/null 2>&1; then
    echo "GPT-Live relay ready pid=$relay_pid gpu02_port=$REMOTE_PORT"
    exit 0
  fi
  sleep 1
done

echo "GPT-Live relay failed; see $LOG_FILE" >&2
exit 1
