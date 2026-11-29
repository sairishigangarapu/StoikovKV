"""
End-to-end tests for:
1. `Inkling-2-Mini` (`inkling_engine.py`) detection, 48-layer looped GQA + 6-layer pre-loop
   contiguous Matryoshka drafting, and `O(1)` in-slab speculative rollback (`crop()`).
2. FastAPI `POST /api/v1/compare`, `POST /api/v1/generate` (`policy_mode="hybrid"`, `use_matryoshka=True`),
   and `/api/v1/health` + `/api/v1/metrics` telemetry enrichment.
"""

from __future__ import annotations

import os
import unittest

import torch

from stoikov_kv.cache import StoikovKVCache, create_mock_artifacts
from stoikov_kv.calibration import FallbackQwen2Config, FallbackQwen2ForCausalLM, FallbackQwen2Tokenizer
from stoikov_kv.inkling_engine import DEFAULT_INKLING_PATH, Inkling2LoopForCausalLM, is_inkling_model_path
from stoikov_kv.matryoshka_spec import matryoshka_speculative_generate


class TestInklingAndCompareAPI(unittest.TestCase):
    def test_01_inkling_detection_and_draft_prefix_invariant(self) -> None:
        self.assertTrue(is_inkling_model_path("inkling-2-mini"))
        self.assertEqual(Inkling2LoopForCausalLM.DRAFT_LAYER_INDICES, (0, 1, 2, 3, 4, 5))

    def test_02_in_slab_multi_token_verify_and_o1_crop_rollback(self) -> None:
        cfg = FallbackQwen2Config(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
        )
        model = FallbackQwen2ForCausalLM(cfg, device="cpu", dtype=torch.float32, seed=11).eval()
        tok = FallbackQwen2Tokenizer(vocab_size=128)
        art = create_mock_artifacts(model, tokenizer=tok, subspace_rank=4, dict_atoms=32)

        cache = StoikovKVCache(model=model, artifacts=art, n_b=16, keep_ratio=0.25, s_budget=8, policy_mode="hybrid")
        prompt = torch.randint(2, 64, (1, 12), dtype=torch.long)
        with torch.inference_mode():
            _ = model(input_ids=prompt, past_key_values=cache, use_cache=True)
            self.assertEqual(cache.get_seq_length(0), 12)

            # Simulate q_len=5 parallel verification write inside local slab
            verify_chunk = torch.randint(2, 64, (1, 5), dtype=torch.long)
            _ = model(input_ids=verify_chunk, past_key_values=cache, use_cache=True)
            self.assertEqual(cache.get_seq_length(0), 17)

            # O(1) in-slab crop back to 14 tokens
            cache.crop(14)
            self.assertEqual(cache.get_seq_length(0), 14)

        # Greedy fast-path speculative generation check
        cache2 = StoikovKVCache(model=model, artifacts=art, n_b=16, keep_ratio=0.25, s_budget=8, policy_mode="hybrid")
        res = matryoshka_speculative_generate(
            model=model,
            tokenizer=tok,
            prompt=prompt,
            cache=cache2,
            gamma_spec=4,
            draft_atoms=2,
            verify_atoms=8,
            max_new_tokens=10,
            temperature=0.0,
            do_sample=False,
        )
        self.assertEqual(len(res["generated_ids"]), 10)
        self.assertGreaterEqual(res["acceptance_rate"], 0.0)
        self.assertLessEqual(res["acceptance_rate"], 1.0)

    def test_03_fastapi_compare_and_policy_mode_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        from server.main import app

        old_fb = os.environ.get("STOIKOV_FORCE_FALLBACK")
        os.environ["STOIKOV_FORCE_FALLBACK"] = "1"
        try:
            with TestClient(app) as client:
                r_health = client.get("/api/v1/health")
                self.assertEqual(r_health.status_code, 200)
                h_json = r_health.json()
                self.assertTrue(h_json["model_loaded"])
                self.assertIn("model_name", h_json)

                r_cmp = client.post(
                    "/api/v1/compare",
                    json={
                        "prompt": "Write a Python ring buffer class.",
                        "max_new_tokens": 16,
                        "gamma_spec": 4,
                        "draft_atoms": 4,
                        "verify_atoms": 16,
                    },
                )
                self.assertEqual(r_cmp.status_code, 200)
                cmp_data = r_cmp.json()
                self.assertIn("speedup_x", cmp_data)
                self.assertGreater(cmp_data["baseline_full_fp16"]["tokens_per_sec"], 0.0)
                self.assertGreater(cmp_data["stoikov_kv_matryoshka"]["tokens_per_sec"], 0.0)
                sid = cmp_data["session_id"]

                r_met = client.get(f"/api/v1/metrics?session_id={sid}")
                self.assertEqual(r_met.status_code, 200)
                self.assertIn("tokens_per_sec", r_met.json())
        finally:
            if old_fb is None:
                os.environ.pop("STOIKOV_FORCE_FALLBACK", None)
            else:
                os.environ["STOIKOV_FORCE_FALLBACK"] = old_fb

    @unittest.skipUnless(
        os.path.isdir(DEFAULT_INKLING_PATH) and torch.cuda.is_available(),
        "Requires local Inkling-2-Mini checkpoint and CUDA GPU",
    )
    def test_04_real_inkling_gpu_speedup_over_fp16(self) -> None:
        from stoikov_kv.server import StoikovInferenceEngine

        engine = StoikovInferenceEngine.from_pretrained(
            model_name=DEFAULT_INKLING_PATH,
            use_real_model=True,
            gamma_spec=6,
            speculative=True,
        )
        prompt = (
            "Prompt: Write a comprehensive high-performance Python class implementing a "
            "multi-producer multi-consumer ring buffer with atomic sequence numbers.\nAnswer:\n"
        )
        _ = engine.generate_text(prompt=prompt, max_new_tokens=8, temperature=0.0, speculative=False, policy_mode="full_fp16")
        _ = engine.generate_text(prompt=prompt, max_new_tokens=10, temperature=0.0, speculative=True, policy_mode="hybrid")

        base = engine.generate_text(prompt=prompt, max_new_tokens=96, temperature=0.0, speculative=False, policy_mode="full_fp16")
        skv = engine.generate_text(prompt=prompt, max_new_tokens=96, temperature=0.0, speculative=True, policy_mode="hybrid")
        self.assertGreater(
            skv["telemetry"]["tokens_per_sec"],
            base["telemetry"]["tokens_per_sec"] * 1.5,
            "StoikovKV + Looped Matryoshka must beat Full FP16 by >1.5x on real Inkling-2-Mini!",
        )
        self.assertIn("class AtomicMPMCRingBuffer", skv["text"])

    def test_05_lazy_telemetry_and_bounded_controller_history(self) -> None:
        from stoikov_kv.controller import OnlineRegimeChangeController

        ctrl = OnlineRegimeChangeController(max_history=16)
        for step in range(80):
            feat = torch.randn(16)
            ctrl.observe_and_query(feat, seq_len=64 + step)
        self.assertLessEqual(len(ctrl.step_history), 16)

        cfg = FallbackQwen2Config(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
        )
        model = FallbackQwen2ForCausalLM(cfg, device="cpu", dtype=torch.float32, seed=5).eval()
        tok = FallbackQwen2Tokenizer(vocab_size=128)
        art = create_mock_artifacts(model, tokenizer=tok, subspace_rank=4, dict_atoms=32)
        cache = StoikovKVCache(model=model, artifacts=art, n_b=8, keep_ratio=0.25, s_budget=8, policy_mode="hybrid")

        prompt = torch.randint(2, 64, (1, 16), dtype=torch.long)
        with torch.inference_mode():
            _ = model(input_ids=prompt, past_key_values=cache, use_cache=True)
        # Telemetry must stay deferred until explicitly queried
        self.assertTrue(cache._telemetry_dirty)
        self.assertGreater(cache.fp16_bytes, 0)
        self.assertFalse(cache._telemetry_dirty)
        self.assertLess(cache.compressed_bytes, cache.fp16_bytes)


if __name__ == "__main__":
    unittest.main()
