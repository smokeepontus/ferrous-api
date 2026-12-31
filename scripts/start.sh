#!/bin/sh
# Start ferrous-api in the background.
# Config: $FERROUS_ENV_FILE or ~/.config/ferrous-api/env (see env.example).
set -eu
cd "$(dirname "$0")/.."
ENV_FILE="${FERROUS_ENV_FILE:-$HOME/.config/ferrous-api/env}"
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
fi
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/ferrous-api"
mkdir -p "$STATE_DIR"
PID_FILE="$STATE_DIR/ferrous-api.pid"
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "already running (pid $(cat "$PID_FILE"))"
  exit 0
fi
nohup python3 ferrous_api.py >>"$STATE_DIR/ferrous-api.log" 2>&1 &
echo $! >"$PID_FILE"
echo "started pid $(cat "$PID_FILE") on ${FERROUS_HOST:-127.0.0.1}:${FERROUS_PORT:-11436}"
echo "log: $STATE_DIR/ferrous-api.log"
