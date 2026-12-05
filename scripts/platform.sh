#!/usr/bin/env bash
# =============================================================================
# Stoikov platform supervisor — start/stop/restart/status each service
# independently, or the whole stack.
#
#   ./scripts/platform.sh start [inference|trading|autopilot|all]
#   ./scripts/platform.sh stop  [inference|trading|autopilot|all]
#   ./scripts/platform.sh restart <service>
#   ./scripts/platform.sh status
#   ./scripts/platform.sh logs <service>
#   ./scripts/platform.sh doctor
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT/run"
LOG_DIR="$ROOT/logs"
mkdir -p "$RUN_DIR" "$LOG_DIR"

PY="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3)"

export PYTHONPATH="$ROOT/shared:$ROOT/stoikov-trading:$ROOT/stoikov-inference:$ROOT/src"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

declare -A CMD=(
  [inference]="INFERENCE_ROLE=inkling exec $PY -m stoikov_inference_service.service"
  [qwen]="INFERENCE_ROLE=qwen exec $PY -m stoikov_inference_service.service"
  [trading]="exec $PY -m stoikov_trading.service"
  [autopilot]="exec $PY -m stoikov_trading.cli autopilot --wallet default --interval 60"
)

pid_file() { echo "$RUN_DIR/$1.pid"; }

is_running() {
  local pf; pf="$(pid_file "$1")"
  [[ -f "$pf" ]] || return 1
  local pid; pid="$(cat "$pf")"
  kill -0 "$pid" 2>/dev/null
}

start_one() {
  local svc="$1"
  if is_running "$svc"; then
    echo "[$svc] already running (pid $(cat "$(pid_file "$svc")"))"
    return 0
  fi
  echo "[$svc] starting..."
  setsid nohup env bash -c "${CMD[$svc]}" >>"$LOG_DIR/$svc.out" 2>&1 </dev/null &
  echo $! >"$(pid_file "$svc")"
  sleep 1
  if is_running "$svc"; then
    echo "[$svc] up (pid $(cat "$(pid_file "$svc")"))"
  else
    echo "[$svc] FAILED to start — see $LOG_DIR/$svc.out" >&2
    return 1
  fi
}

stop_one() {
  local svc="$1"
  if ! is_running "$svc"; then
    echo "[$svc] not running"
    rm -f "$(pid_file "$svc")"
    return 0
  fi
  local pid; pid="$(cat "$(pid_file "$svc")")"
  echo "[$svc] stopping (pid $pid)..."
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  kill -0 "$pid" 2>/dev/null && { echo "[$svc] force kill"; kill -KILL "$pid" 2>/dev/null || true; }
  rm -f "$(pid_file "$svc")"
  echo "[$svc] stopped"
}

status_one() {
  local svc="$1"
  if is_running "$svc"; then
    echo "  $svc: RUNNING (pid $(cat "$(pid_file "$svc")"))"
  else
    echo "  $svc: stopped"
  fi
}

all_services() { echo "inference trading autopilot"; }

case "${1:-}" in
  start)
    if [[ "${2:-all}" == "all" ]]; then
      for s in $(all_services); do start_one "$s" || true; done
    else
      start_one "$2"
    fi
    ;;
  stop)
    if [[ "${2:-all}" == "all" ]]; then
      for s in $(all_services); do stop_one "$s"; done
    else
      stop_one "$2"
    fi
    ;;
  restart)
    [[ -n "${2:-}" ]] || { echo "usage: $0 restart <service>" >&2; exit 2; }
    stop_one "$2"; start_one "$2"
    ;;
  supervise)
    echo "[supervisor] starting 24/7 self-healing watchdog for: $(all_services)"
    trap 'echo "[supervisor] shutting down"; for s in $(all_services); do stop_one "$s"; done; exit 0' INT TERM
    while true; do
      for s in $(all_services); do
        if ! is_running "$s"; then
          echo "[supervisor] $(date -Is) restarting $s..."
          start_one "$s" || true
        fi
      done
      sleep 10
    done
    ;;
  status)
    echo "Stoikov platform status:"
    for s in $(all_services); do status_one "$s"; done
    echo
    echo "Health:"
    printf "  inkling (8010): "; curl -s --max-time 3 http://127.0.0.1:8010/health 2>/dev/null | head -c 260 || echo "unreachable"
    echo
    printf "  qwen    (8011): "; curl -s --max-time 3 http://127.0.0.1:8011/health 2>/dev/null | head -c 260 || echo "unreachable"
    echo
    printf "  trading (8020): "; curl -s --max-time 3 http://127.0.0.1:8020/health 2>/dev/null | head -c 260 || echo "unreachable"
    echo
    ;;
  logs)
    [[ -n "${2:-}" ]] || { echo "usage: $0 logs <service>" >&2; exit 2; }
    tail -n 100 -f "$LOG_DIR/$2.out"
    ;;
  doctor)
    echo "== Python =="; "$PY" --version
    echo "== GPU =="; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>/dev/null || echo "no nvidia-smi"
    echo "== Disk =="; df -h "$ROOT" | tail -1
    echo "== Wallet DB =="; ls -lh "$ROOT/data/trading/trading.db" 2>/dev/null || echo "not created yet"
    echo "== Env =="; [[ -f "$ROOT/.env" ]] && echo ".env present" || echo ".env missing (using defaults)"
    ;;
  *)
    sed -n '2,16p' "$0"
    exit 2
    ;;
esac
