#!/usr/bin/env bash
# Stop StoikovKV inference server + Prometheus + Grafana stack
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_DIR="$ROOT/run"

stop_pidfile() {
  local name="$1"
  local pidfile="$PID_DIR/$2"
  if [ -f "$pidfile" ]; then
    local pid
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 1
      if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" 2>/dev/null || true
      fi
      echo "[stop_stack] Stopped $name (PID $pid)"
    fi
    rm -f "$pidfile"
  fi
}

stop_pidfile "StoikovKV server" "stoikov_server.pid"
stop_pidfile "Prometheus" "prometheus.pid"
stop_pidfile "Grafana" "grafana.pid"

# Catch any stray processes started outside the PID files
pkill -f "stoikov_kv\.cli serve" 2>/dev/null && echo "[stop_stack] Stopped stray stoikov_kv.cli serve" || true
pkill -f "scripts/serve\.py" 2>/dev/null && echo "[stop_stack] Stopped stray scripts/serve.py" || true
pkill -f "\.monitoring/prometheus-.*prometheus" 2>/dev/null && echo "[stop_stack] Stopped stray Prometheus" || true
pkill -f "\.monitoring/grafana-.*grafana" 2>/dev/null && echo "[stop_stack] Stopped stray Grafana" || true

echo "[stop_stack] All services stopped."
