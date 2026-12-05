# `loops/` — Fast Agentic Development, Performance & Security Loops

> **Purpose:** Give AI coding agents and engineers deterministic, low-token, non-regression feedback loops so changes can be validated in **seconds** instead of re-running 5-minute 7B benchmarks on every edit.

| Loop | Command | Typical Runtime | Gate / Exit Criteria |
| :--- | :--- | :---: | :--- |
| **1. Fast Dev Loop** | `bash loops/fast_dev_loop.sh` | `~10–15s` | Bytecode compile + AST graph refresh + fast unit tests (skips slow 48L Inkling checkpoint load) |
| **2. Security Audit Loop** | `bash loops/security_audit_loop.sh` | `~5s` | Zero unsafe `torch.load`, zero raw `/tmp` Triton paths, zero unbounded hot-path `.append()`, `test_security_hardening.py` 100% pass |
| **3. Perf Tuning Loop** | `.venv/bin/python loops/perf_tuning_loop.py` *(add `--inkling` for live 48L GPU race)* | `~6s` *(or `~25s` with `--inkling`)* | Measures Fused KV Materialize, 64-tok Write Probe, `speculative_encode`, and optional `Inkling-2-Mini` speedup vs `loops/perf_baseline.json` |
| **4. Agent Operating Spec** | Read [`AGENT_LOOP_SPEC.md`](./AGENT_LOOP_SPEC.md) | `~1s` | Hard hot-path & security invariants that must never be regressed |

## Recommended Agent Workflow
1. **Orient (`< 2k` tokens):** Read `graphs/README.md` + `graphs/module_dependency_graph.json` + `loops/AGENT_LOOP_SPEC.md`.
2. **Edit & Inner Loop:** Make surgical edits → run `bash loops/fast_dev_loop.sh`.
3. **Perf / Security Gate:** Run `.venv/bin/python loops/perf_tuning_loop.py` + `bash loops/security_audit_loop.sh`.
4. **Full Verification (Before Commit/Push):** Run full `pytest tests/ -q` (`55/55`) + `python graphs/refresh_graphs.py`.
