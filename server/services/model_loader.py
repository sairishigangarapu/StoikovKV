import os
import sys
import threading
from pathlib import Path

import torch

# Resolve ENGINE_ROOT relative to this file whether running inside repo root or as submodule
_repo_root = Path(__file__).resolve().parents[2]
if (_repo_root / "src" / "stoikov_kv").is_dir() or (_repo_root / "stoikov_kv").is_dir():
    ENGINE_ROOT = _repo_root
else:
    ENGINE_ROOT = Path(__file__).resolve().parents[3] / "HashCode"

for _p in (ENGINE_ROOT, ENGINE_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ARTIFACTS_PATH = ENGINE_ROOT / "artifacts" / "calibrated_artifacts.pt"

from stoikov_kv.cache import StoikovKVCache, load_or_create_artifacts
from stoikov_kv.calibration import load_model_and_tokenizer as load_engine_model
from server.config import model_config, cache_config

_model = None
_tokenizer = None
_artifacts = None
_load_lock = threading.Lock()


def load_model_and_tokenizer():
    global _model, _tokenizer, _artifacts

    if _model is not None:
        return _model, _tokenizer, _artifacts

    with _load_lock:
        if _model is not None:
            return _model, _tokenizer, _artifacts

        device = model_config.device if (model_config.device != "cuda" or torch.cuda.is_available()) else "cpu"
        dtype = torch.float16 if model_config.dtype == "float16" else torch.bfloat16
        force_fallback = os.environ.get("STOIKOV_FORCE_FALLBACK", "").strip() == "1"
        has_local_checkpoint = os.path.isdir(model_config.name)
        use_real = bool(
            not force_fallback
            and model_config.use_real_model
            and (has_local_checkpoint or os.environ.get("STOIKOV_USE_REAL_MODEL", "").strip() == "1")
        )

        model, tokenizer = load_engine_model(
            model_name=model_config.name,
            device=device,
            dtype=dtype,
            use_real_model=use_real,
            trust_remote_code=model_config.trust_remote_code,
        )

        _artifacts = load_or_create_artifacts(model, artifacts_path=str(ARTIFACTS_PATH), tokenizer=tokenizer)

        _model = model
        _tokenizer = tokenizer
        return model, tokenizer, _artifacts

def create_cache_factory():
    model, tokenizer, artifacts = load_model_and_tokenizer()

    def make_cache(session_id: str = "default", policy_mode: str = ""):
        eff_policy = policy_mode or cache_config.policy_mode
        return StoikovKVCache(
            model=model,
            artifacts=artifacts,
            n_b=cache_config.n_b,
            keep_ratio=cache_config.keep_ratio,
            s_budget=cache_config.s_budget,
            policy_mode=eff_policy,
            enable_hmm_decay=cache_config.enable_hmm_decay,
            hikvp_mode=cache_config.hikvp_mode,
            hikvp_auto_seq_threshold=cache_config.hikvp_auto_seq_threshold,
            hikvp_auto_vram_watermark=cache_config.hikvp_auto_vram_watermark,
        )

    return make_cache, model, tokenizer, artifacts
