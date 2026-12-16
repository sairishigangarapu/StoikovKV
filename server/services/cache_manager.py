import asyncio
import re
import secrets
import threading
import weakref
from collections import OrderedDict
from typing import Dict, Optional, Tuple

from stoikov_kv.cache import StoikovKVCache

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CacheManager:
    def __init__(self, cache_factory, max_sessions: int = 32):
        self.cache_factory = cache_factory
        self.max_sessions = max(1, int(max_sessions))
        self.caches: "OrderedDict[str, StoikovKVCache]" = OrderedDict()
        self._lock = threading.RLock()
        self._session_async_locks: Dict[str, asyncio.Lock] = {}
        self.gpu_lock = threading.Lock()
        self._async_gpu_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
            weakref.WeakKeyDictionary()
        )

    def get_async_gpu_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        with self._lock:
            lk = self._async_gpu_locks.get(loop)
            if lk is None:
                lk = asyncio.Lock()
                self._async_gpu_locks[loop] = lk
            return lk

    def _evict_one_idle_lru(self) -> None:
        """Evicts the oldest LRU session not actively locked by an in-flight stream."""
        for candidate_id in list(self.caches.keys()):
            lk = self._session_async_locks.get(candidate_id)
            if lk is None or not lk.locked():
                self.caches.pop(candidate_id, None)
                self._session_async_locks.pop(candidate_id, None)
                return
        # Fallback if every session is locked: evict oldest cache entry without dropping its active lock
        if self.caches:
            self.caches.popitem(last=False)

    @staticmethod
    def normalize_session_id(session_id: Optional[str], *, allow_generate: bool = True) -> str:
        if session_id is None or session_id == "":
            if not allow_generate:
                raise ValueError("session_id must not be empty.")
            return secrets.token_urlsafe(24)
        if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
            raise ValueError("Invalid session_id: expected 1..64 chars matching [A-Za-z0-9_-].")
        return session_id

    def get_session_lock(self, session_id: str) -> asyncio.Lock:
        sid = self.normalize_session_id(session_id, allow_generate=False)
        with self._lock:
            lock = self._session_async_locks.get(sid)
            if lock is None:
                lock = asyncio.Lock()
                self._session_async_locks[sid] = lock
            return lock

    def _build_cache(self, sid: str, policy_mode: Optional[str] = None) -> StoikovKVCache:
        if policy_mode:
            try:
                return self.cache_factory(sid, policy_mode=policy_mode)
            except TypeError:
                pass
        return self.cache_factory(sid)

    def get_or_create(
        self,
        session_id: Optional[str] = None,
        policy_mode: Optional[str] = None,
    ) -> Tuple[str, StoikovKVCache]:
        sid = self.normalize_session_id(session_id, allow_generate=True)
        with self._lock:
            if sid in self.caches:
                existing = self.caches[sid]
                if policy_mode and getattr(existing, "policy_mode", policy_mode) != policy_mode:
                    self.caches[sid] = self._build_cache(sid, policy_mode=policy_mode)
                self.caches.move_to_end(sid)
                return sid, self.caches[sid]
            while len(self.caches) >= self.max_sessions:
                self._evict_one_idle_lru()
            self.caches[sid] = self._build_cache(sid, policy_mode=policy_mode)
            return sid, self.caches[sid]

    def set_session_cache(self, session_id: Optional[str], cache: StoikovKVCache) -> str:
        sid = self.normalize_session_id(session_id, allow_generate=True)
        with self._lock:
            if sid not in self.caches:
                while len(self.caches) >= self.max_sessions:
                    self._evict_one_idle_lru()
            self.caches[sid] = cache
            self.caches.move_to_end(sid)
            return sid

    def crop_session(self, session_id: str, max_length: int) -> None:
        sid = self.normalize_session_id(session_id, allow_generate=False)
        with self._lock:
            if sid in self.caches:
                self.caches[sid].crop(max_length)

    def delete_session(self, session_id: str) -> bool:
        sid = self.normalize_session_id(session_id, allow_generate=False)
        with self._lock:
            existed = sid in self.caches
            self.caches.pop(sid, None)
            self._session_async_locks.pop(sid, None)
            return existed

    def clear_all(self) -> int:
        with self._lock:
            count = len(self.caches)
            self.caches.clear()
            self._session_async_locks.clear()
            return count

    def get_telemetry(self, session_id: str) -> dict:
        sid = self.normalize_session_id(session_id, allow_generate=False)
        with self._lock:
            if sid in self.caches:
                c = self.caches[sid]
                summary = dict(c.get_telemetry_summary())
                perf = getattr(c, "_last_gen_perf", None)
                if isinstance(perf, dict):
                    summary.update(perf)
                return summary
        return {}


# Singleton instance configured with bounded session capacity
cache_manager = CacheManager(cache_factory=lambda session_id: None, max_sessions=32)
