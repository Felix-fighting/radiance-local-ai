#!/usr/bin/env bash
# Qwen4-35B-A3B via Radiance (Omni v3.2.0) on RX 9070 XT
#   ./scripts/radiance.sh start|stop|restart|status|logs|test
set -euo pipefail

UNIT=radiance-qwen4.service
PORT=8081
BASE="http://127.0.0.1:${PORT}"
WORK=/home/felix/radiance

wait_ready() {
  for i in $(seq 1 120); do
    if curl -fsS -m 2 "$BASE/v1/models" 2>/dev/null | grep -q '"qwen4-35b-a3b"'; then
      echo "ready after ${i}s: $BASE/v1  (model: qwen4-35b-a3b, alias: claude-sonnet-4-5)"
      return 0
    fi
    sleep 1
  done
  echo "not ready after 120s; see $WORK/logs/radiance.log" >&2
  return 1
}

case "${1:-status}" in
  start)
    systemctl --user start "$UNIT"
    wait_ready
    ;;
  stop)
    systemctl --user stop "$UNIT"
    echo "stopped"
    ;;
  restart)
    systemctl --user stop "$UNIT"
    systemctl --user start "$UNIT"
    wait_ready
    ;;
  status)
    systemctl --user status "$UNIT" --no-pager -l | head -15
    ;;
  logs)
    tail -n "${2:-60}" "$WORK/logs/radiance.log"
    ;;
  test)
    curl -sS -m 120 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"qwen4-35b-a3b","max_tokens":32,"messages":[{"role":"user","content":"1+1=?"}]}' \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"].get("content")); print("usage:", d.get("usage"))'
    ;;
  *)
    echo "usage: $0 {start|stop|restart|status|logs|test}" >&2
    exit 2
    ;;
esac
