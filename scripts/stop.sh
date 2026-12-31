#!/bin/sh
# Stop the background ferrous-api started by start.sh.
set -eu
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/ferrous-api"
PID_FILE="$STATE_DIR/ferrous-api.pid"
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  kill "$(cat "$PID_FILE")"
  rm -f "$PID_FILE"
  echo "stopped"
else
  echo "not running"
  rm -f "$PID_FILE"
fi
