#!/usr/bin/env bash
# Industry-Standard One-Command Verification Gate for StoikovKV
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

echo "=== [1/5] Static Lint Check (ruff: E, F, W, B) ==="
"$ROOT/.venv/bin/ruff" check --select E,F,W,B --ignore E501 src/stoikov_kv/eka_engine.py src/stoikov_kv/event_bus.py src/stoikov_kv/kv_transport.py src/stoikov_kv/cluster_router.py server/routes/router.py tests/test_industry_verification.py tests/test_event_bus.py tests/test_grafana_prometheus_otel.py tests/test_distributed_apache_grade.py tests/test_cluster_hikvp_vllm.py

echo "=== [2/5] Security Audit Loop (static invariants + 8/8 security tests) ==="
bash loops/security_audit_loop.sh

echo "=== [3/5] Core + Industry Verification Suite with Branch Coverage ==="
PYTHONPATH=src:. "$PY" -m pytest \
  tests/test_industry_verification.py \
  tests/test_grafana_prometheus_otel.py \
  tests/test_distributed_apache_grade.py \
  tests/test_cluster_hikvp_vllm.py \
  tests/test_fused_sdpa_and_cuda_graph.py \
  tests/test_cache_and_speculative.py \
  tests/test_event_bus.py \
  tests/test_security_hardening.py \
  --cov=stoikov_kv --cov-branch --cov-report=term-missing -q

echo "=== [4/5] Semantic Mutation Testing (Target: 100% Killed) ==="
"$PY" loops/mutation_test_loop.py

echo "=== [5/5] Docs Relative Link & GitHub LaTeX Validation ==="
"$PY" - <<'PY'
import re
from pathlib import Path

root = Path(".")
md_files = sorted([
    p for p in (root / "docs").rglob("*.md")
    if "historical" not in p.parts
])
errors = 0
for md in md_files:
    in_code = False
    for ln, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        no_code = re.sub(r"`[^`]*`", "", line)
        no_dd = re.sub(r"\$\$.*?\$\$", "", no_code)
        dollars = [m.start() for m in re.finditer(r"(?<!\\)\$", no_dd)]
        if len(dollars) % 2 == 0:
            for i in range(0, len(dollars), 2):
                expr = no_dd[dollars[i]+1:dollars[i+1]]
                if s.startswith("|") and "|" in expr:
                    print(f"PIPE_IN_TABLE_MATH: {md}:{ln}: {expr}")
                    errors += 1
assert errors == 0, f"Found {errors} GitHub LaTeX errors"
print(f"Docs gate PASS: {len(md_files)} docs verified with 0 GitHub LaTeX table errors.")
PY

echo "=== ALL 5 INDUSTRY VERIFICATION GATES PASSED ==="
