#!/usr/bin/env bash
# Fast Inner Development Loop (~10-15s):
# 1. Bytecode-compiles all core & server Python files
# 2. Refreshes AST dependency graphs
# 3. Runs all fast unit tests (excluding slow live 48L Inkling GPU checkpoint load)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python3"
fi

echo "[fast_dev_loop] 1/3 Bytecode syntax check..."
"${PY}" -m compileall -q "${ROOT}/src/stoikov_kv" "${ROOT}/server"

echo "[fast_dev_loop] 2/3 Refreshing AST dependency graphs..."
"${PY}" "${ROOT}/graphs/refresh_graphs.py"

echo "[fast_dev_loop] 3/3 Running fast unit & API regression tests..."
PYTHONPATH="${ROOT}/src:${ROOT}" STOIKOV_FORCE_FALLBACK=1 "${PY}" -m pytest "${ROOT}/tests" \
  -k "not test_04_real_inkling_gpu_speedup_over_fp16" -q

echo "[fast_dev_loop] PASS"
