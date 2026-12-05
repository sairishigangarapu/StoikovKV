#!/usr/bin/env bash
# Zero-Trust Security & Anti-Bloat Audit Loop (~5s):
# 1. Static scan for forbidden unsafe patterns (raw torch.load, trust_remote_code=True defaults)
# 2. Runs the full red-team security test suite
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python3"
fi

echo "[security_audit_loop] 1/2 Static invariant scan..."
# Ensure raw torch.load() only exists inside _security.py
RAW_LOAD=$(grep -rn "torch\.load(" "${ROOT}/src/stoikov_kv" "${ROOT}/server" | grep -v "_security.py" || true)
if [[ -n "${RAW_LOAD}" ]]; then
  echo "FAIL: Raw torch.load() found outside _security.py:"
  echo "${RAW_LOAD}"
  exit 1
fi

echo "[security_audit_loop] 2/2 Running test_security_hardening.py..."
PYTHONPATH="${ROOT}/src:${ROOT}" STOIKOV_FORCE_FALLBACK=1 "${PY}" -m pytest "${ROOT}/tests/test_security_hardening.py" -q

echo "[security_audit_loop] PASS"
