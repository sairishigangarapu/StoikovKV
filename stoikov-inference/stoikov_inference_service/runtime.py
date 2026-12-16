"""Model runtime: lazy load/unload of the protected StoikovKV engine.

The adapter calls only documented public entry points. It never reaches into
``stoikov_kv`` internals and never mutates engine attributes.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from stoikov_shared.logging import get_logger

logger = get_logger("inference.runtime")


@dataclass
class RuntimeConfig:
    model_name: str
    artifacts_path: str
    device: str = "cuda"
    load_in_4bit: bool = True
    real_model: bool = True
    trust_remote_code: bool = False
    policy_mode: str = "hybrid"
    keep_ratio: float = 0.15
    s_budget: int = 16
    gamma_spec: int = 6
    speculative: bool = True
    use_speculative_encode: bool = False
    speculative_residual_threshold: float = 0.45
    max_new_tokens_limit: int = 4096
    max_prompt_chars: int = 131_072
    simultaneous_residency: bool = False
    peer_unload_url: Optional[str] = None
    peer_api_key: Optional[str] = None
    gpu_lock_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA OOM across torch versions and wrapper exception types."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        if name == "OutOfMemoryError":
            return True
        msg = str(cur).lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg:
            return True
        if "cublas_status_alloc_failed" in msg or "cuda_error_out_of_memory" in msg:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class ModelRuntime:
    """Owns the engine handle and the ability to release it."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._engine: Any = None
        self._lock = threading.RLock()
        self.loaded_at: Optional[float] = None
        self.load_count = 0
        self.last_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def _evict_peer_if_needed(self) -> None:
        """Ask the peer model service (Inkling <-> Qwen) to release CUDA VRAM before loading."""
        if self.config.simultaneous_residency or not self.config.peer_unload_url:
            return
        headers: Dict[str, str] = {}
        if self.config.peer_api_key:
            headers["X-API-Key"] = self.config.peer_api_key
        try:
            import httpx

            r = httpx.post(self.config.peer_unload_url, headers=headers, timeout=15.0)
            logger.info("peer_unload_requested", url=self.config.peer_unload_url, status=r.status_code)
        except Exception as exc:
            # Peer may not be running yet; safe to proceed.
            logger.debug("peer_unload_skipped", url=self.config.peer_unload_url, reason=str(exc))

    def load(self) -> Any:
        # Fast lock-free check before touching cross-process flock
        if self._engine is not None:
            return self._engine

        # Reduce CUDA allocator fragmentation on 8 GB GPUs.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        # Acquire cross-process GPU residency flock BEFORE self._lock to eliminate
        # distributed Inkling <-> Qwen hot-swap deadlocks when peer calls /unload.
        lock_fh = None
        if not self.config.simultaneous_residency and self.config.gpu_lock_path:
            try:
                import fcntl

                lp = Path(self.config.gpu_lock_path)
                lp.parent.mkdir(parents=True, exist_ok=True)
                lock_fh = open(lp, "a+", encoding="utf-8")
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            except Exception:
                lock_fh = None

        try:
            with self._lock:
                if self._engine is not None:
                    return self._engine
                self._evict_peer_if_needed()

                # Imported lazily so the trading side never pulls torch at import time.
                from stoikov_kv import load_or_create_artifacts
                from stoikov_kv.calibration import load_model_and_tokenizer
                from stoikov_kv.inkling_engine import is_inkling_model_path
                from stoikov_kv.server import StoikovInferenceEngine

                path = self.config.model_name
                logger.info(
                    "model_load_start",
                    model=path,
                    device=self.config.device,
                    load_in_4bit=self.config.load_in_4bit,
                    is_inkling=is_inkling_model_path(path),
                )
                t0 = time.monotonic()
                try:
                    model, tokenizer = load_model_and_tokenizer(
                        model_name=path,
                        device=self.config.device,
                        use_real_model=self.config.real_model,
                        load_in_4bit=self.config.load_in_4bit,
                        trust_remote_code=self.config.trust_remote_code,
                    )
                    artifacts = load_or_create_artifacts(
                        model=model,
                        artifacts_path=self.config.artifacts_path,
                        tokenizer=tokenizer,
                    )
                    engine = StoikovInferenceEngine(
                        model=model,
                        tokenizer=tokenizer,
                        artifacts=artifacts,
                        model_id=path,
                        default_policy_mode=self.config.policy_mode,
                        keep_ratio=self.config.keep_ratio,
                        s_budget=self.config.s_budget,
                        gamma_spec=self.config.gamma_spec,
                        default_speculative=self.config.speculative,
                        use_speculative_encode=self.config.use_speculative_encode,
                        speculative_residual_threshold=self.config.speculative_residual_threshold,
                        max_new_tokens_limit=self.config.max_new_tokens_limit,
                        max_prompt_chars=self.config.max_prompt_chars,
                    )
                except Exception as exc:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    raise
                self._engine = engine
                self.loaded_at = time.monotonic()
                self.load_count += 1
                self.last_error = None
                logger.info("model_load_done", model=path, load_s=round(time.monotonic() - t0, 2))
                return engine
        finally:
            if lock_fh is not None:
                try:
                    import fcntl

                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                    lock_fh.close()
                except Exception:
                    pass

    def unload(self) -> None:
        with self._lock:
            # Wait briefly for any in-flight generate() calls to finish before unloading
            deadline = time.monotonic() + 10.0
            while getattr(self, "_inflight", 0) > 0 and time.monotonic() < deadline:
                self._lock.release()
                try:
                    time.sleep(0.02)
                finally:
                    self._lock.acquire()
            if self._engine is None:
                return
            logger.info("model_unload_start", model=self.config.model_name)
            engine = self._engine
            self._engine = None
            self.loaded_at = None
            del engine
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
            logger.info("model_unload_done", model=self.config.model_name)

    def generate(self, engine_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        engine = self.load()
        with self._lock:
            self._inflight = getattr(self, "_inflight", 0) + 1
        try:
            return engine.generate_text(**engine_kwargs)
        finally:
            with self._lock:
                self._inflight = max(0, getattr(self, "_inflight", 1) - 1)

    def health(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model_loaded": self.is_loaded,
                "model_id": self.config.model_name,
                "load_count": self.load_count,
                "uptime_s": (time.monotonic() - self.loaded_at) if self.loaded_at else 0.0,
                "last_error": self.last_error,
            }
