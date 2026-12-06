"""
Targeted Semantic Mutation Testing Harness (`loops/mutation_test_loop.py`).

Verifies that StoikovKV's test suite actually kills real semantic regressions in
mission-critical modules (`controller.py`, `_security.py`, `cache.py`):
  - Applies each mutant in-place, runs the targeted pytest suite, restores the exact
    original file in a `finally:` block, and reports the exact Mutation Kill Score.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
_VENV_PY = ROOT / ".venv/bin/python"
PY = str(_VENV_PY) if _VENV_PY.exists() else sys.executable

# (file_rel, description, original_snippet, mutated_snippet, pytest_target)
MUTANTS: List[Tuple[str, str, str, str, str]] = [
    (
        "src/stoikov_kv/controller.py",
        "Controller: break VPIN upper clamp (min(1.0, vpin_t) -> vpin_t + 2.0)",
        "self.last_vpin = min(1.0, vpin_t)",
        "self.last_vpin = vpin_t + 2.0",
        "tests/test_industry_verification.py -k test_controller_invariants_property_fuzzed",
    ),
    (
        "src/stoikov_kv/controller.py",
        "Controller: disable non-negative liquidity rebate guard",
        "liq_rebate = max(0.0, half_spread_0 - half_spread)",
        "liq_rebate = half_spread_0 - half_spread - 5.0",
        "tests/test_industry_verification.py -k test_controller_invariants_property_fuzzed",
    ),
    (
        "src/stoikov_kv/cache.py",
        "Cache: remove bounded prefill decay floor (min=0.35 -> min=0.0, raw beta**exps)",
        "decay_vec = torch.clamp(beta_t ** (exps / decay_scale), min=0.35).view(1, 1, n_over)",
        "decay_vec = (0.5 ** exps).view(1, 1, n_over)",
        "tests/test_industry_verification.py -k test_bounded_prefill_decay_floor_preserves_early_anchors",
    ),
    (
        "src/stoikov_kv/_security.py",
        "Security: weaken safe_torch_load weights_only=True -> False",
        "return torch.load(fobj, map_location=map_location, weights_only=True)",
        "return torch.load(fobj, map_location=map_location, weights_only=False)",
        "tests/test_security_hardening.py",
    ),
    (
        "src/stoikov_kv/_security.py",
        "Security: bypass parent traversal ('..') rejection",
        'if reject_parent_traversal and ".." in p.parts:',
        'if False and reject_parent_traversal and ".." in p.parts:',
        "tests/test_security_hardening.py",
    ),
    (
        "src/stoikov_kv/_security.py",
        "Security: bypass constant-time API key check (always return True)",
        'return hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8"))',
        "return True",
        "tests/test_security_hardening.py",
    ),
]


def main() -> int:
    killed = 0
    total = len(MUTANTS)
    print("=" * 72)
    print(f"STOIKOVKV SEMANTIC MUTATION TESTING ({total} critical mutants)")
    print("=" * 72)

    for idx, (rel, desc, orig, mut, target) in enumerate(MUTANTS, 1):
        path = ROOT / rel
        src = path.read_text(encoding="utf-8")
        if orig not in src:
            print(f"[{idx}/{total}] SKIP (pattern not found): {desc}")
            continue
        mutated = src.replace(orig, mut, 1)
        try:
            path.write_text(mutated, encoding="utf-8")
            cmd = f'PYTHONPATH=src:. "{PY}" -m pytest {target} -q --tb=no'
            res = subprocess.run(cmd, shell=True, cwd=str(ROOT), capture_output=True, text=True, timeout=60)
            if res.returncode == 1:
                killed += 1
                status = "KILLED"
            elif res.returncode == 0:
                status = "SURVIVED (WEAK TEST!)"
            else:
                status = f"ERROR (rc={res.returncode})"
            print(f"[{idx}/{total}] {status:21s} | {desc}")
        finally:
            path.write_text(src, encoding="utf-8")

    score = (killed / max(1, total)) * 100.0
    print("-" * 72)
    print(f"Mutation Kill Score: {killed}/{total} ({score:.1f}%)")
    return 0 if killed == total else 1


if __name__ == "__main__":
    sys.exit(main())
