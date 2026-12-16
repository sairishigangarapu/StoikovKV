#!/usr/bin/env bash
# Start StoikovKV inference server + Prometheus + Grafana stack
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MON_DIR="$ROOT/.monitoring"
LOG_DIR="$MON_DIR/logs"
PID_DIR="$ROOT/run"
mkdir -p "$LOG_DIR" "$PID_DIR"

HOST="${STOIKOV_HOST:-$(tailscale ip -4 2>/dev/null || echo 127.0.0.1)}"
PORT="${STOIKOV_PORT:-8000}"
API_KEY="${STOIKOV_API_KEY:-change-me-local-dev}"
MODEL="${STOIKOV_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
ARTIFACTS="${STOIKOV_ARTIFACTS:-artifacts/real_qwen_7b_audit_artifacts.pt}"
DEVICE="${STOIKOV_DEVICE:-cuda}"
LOAD_4BIT="${STOIKOV_LOAD_IN_4BIT:-1}"

PROM_BIN="$MON_DIR/prometheus-2.54.1.linux-amd64/prometheus"
GRAFANA_HOME="$MON_DIR/grafana-v11.2.0"
GRAFANA_BIN="$GRAFANA_HOME/bin/grafana"

# Render runtime Prometheus config targeting $HOST:$PORT with optional Bearer auth
PROM_CFG="$MON_DIR/prometheus-runtime.yml"
cat > "$PROM_CFG" <<EOF
global:
  scrape_interval: 5s
  evaluation_interval: 5s

rule_files:
  - $ROOT/deploy/prometheus-alerts.yml

scrape_configs:
  - job_name: "stoikov-kv-workers"
    metrics_path: "/api/v1/otel/metrics"
    authorization:
      type: Bearer
      credentials: "$API_KEY"
    static_configs:
      - targets:
          - "$HOST:$PORT"
        labels:
          cluster: "stoikov-live"
          node: "local-gpu"
EOF

# 1. Start Prometheus (:9090)
if [ -x "$PROM_BIN" ]; then
  if [ -f "$PID_DIR/prometheus.pid" ] && kill -0 "$(cat "$PID_DIR/prometheus.pid")" 2>/dev/null; then
    echo "[start_stack] Prometheus already running (PID $(cat "$PID_DIR/prometheus.pid"))"
  else
    nohup "$PROM_BIN" \
      --config.file="$PROM_CFG" \
      --storage.tsdb.path="$MON_DIR/prom_data" \
      --web.listen-address=0.0.0.0:9090 \
      > "$LOG_DIR/prometheus.log" 2>&1 &
    echo $! > "$PID_DIR/prometheus.pid"
    echo "[start_stack] Prometheus started on :9090 (PID $!)"
  fi
else
  echo "[start_stack] WARNING: Prometheus binary not found at $PROM_BIN"
fi

# 2. Start Grafana (:3000)
if [ -x "$GRAFANA_BIN" ]; then
  if [ -f "$PID_DIR/grafana.pid" ] && kill -0 "$(cat "$PID_DIR/grafana.pid")" 2>/dev/null; then
    echo "[start_stack] Grafana already running (PID $(cat "$PID_DIR/grafana.pid"))"
  else
    nohup env \
      GF_SECURITY_ADMIN_USER="${GF_SECURITY_ADMIN_USER:-admin}" \
      GF_SECURITY_ADMIN_PASSWORD="${GF_SECURITY_ADMIN_PASSWORD:-stoikov-admin}" \
      GF_AUTH_ANONYMOUS_ENABLED=true \
      GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer \
      GF_SERVER_HTTP_ADDR=0.0.0.0 \
      GF_SERVER_HTTP_PORT=3000 \
      "$GRAFANA_BIN" server --homepath="$GRAFANA_HOME" \
      > "$LOG_DIR/grafana.log" 2>&1 &
    echo $! > "$PID_DIR/grafana.pid"
    echo "[start_stack] Grafana started on :3000 (PID $!)"
  fi
else
  echo "[start_stack] WARNING: Grafana binary not found at $GRAFANA_BIN"
fi

# 3. Start StoikovKV Inference Server ($HOST:$PORT)
if [ -f "$PID_DIR/stoikov_server.pid" ] && kill -0 "$(cat "$PID_DIR/stoikov_server.pid")" 2>/dev/null; then
  echo "[start_stack] StoikovKV server already running (PID $(cat "$PID_DIR/stoikov_server.pid"))"
else
  EXTRA_FLAGS=()
  if [ "$LOAD_4BIT" = "1" ] || [ "$LOAD_4BIT" = "true" ]; then
    EXTRA_FLAGS+=(--load-in-4bit)
  fi
  cd "$ROOT"
  nohup env PYTHONPATH="$ROOT/src" STOIKOV_WAL_DIR="$ROOT/run/live_wal" \
    python3 -m stoikov_kv.cli serve \
    --model "$MODEL" \
    --artifacts "$ARTIFACTS" \
    --host "$HOST" \
    --port "$PORT" \
    --api-key "$API_KEY" \
    --real-model \
    --device "$DEVICE" \
    "${EXTRA_FLAGS[@]}" \
    > "$LOG_DIR/stoikov_server.log" 2>&1 &
  echo $! > "$PID_DIR/stoikov_server.pid"
  echo "[start_stack] StoikovKV server starting on http://$HOST:$PORT (PID $!, model=$MODEL)"
fi

echo ""
echo "Stack URLs:"
echo "  StoikovKV API : http://$HOST:$PORT/v1/chat/completions"
echo "  Prometheus    : http://$HOST:9090/targets"
echo "  Grafana       : http://$HOST:3000/d/stoikov-kv-cluster-v1"
echo "Logs:"
echo "  $LOG_DIR/stoikov_server.log"
echo "  $LOG_DIR/prometheus.log"
echo "  $LOG_DIR/grafana.log"
