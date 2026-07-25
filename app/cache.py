"""
Campus Digital Twin — Cache Layer
=================================
Transparent caching for expensive model inferences.
Uses Redis when available, falls back to in-memory LRU cache.

Endpoints cached:
  - /forecast/{building}     — 5 min (model inference)
  - /whatif/{building}       — 5 min (model inference)
  - /heatmap                 — 5 min (8 model inferences)
  - /gnn/*                   — 5 min (GNN forward pass)
  - /leaderboard             — 5 min (8 building queries)
  - /cost/{building}         — 5 min (model inference)
  - /carbon/{building}       — 5 min (model inference)
  - /student/*               — 2 min (multiple queries)

Usage:
    from app.cache import app.cached, invalidate
    @cached(ttl=300, prefix="forecast")
    def my_endpoint(...): ...

    invalidate("forecast:TT:electricity_kwh")
"""

import os
import json
import time
import hashlib
import functools
import threading
from collections import OrderedDict

# Try Redis, fall back to memory
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")

_redis_client = None
_use_redis = False

try:
    import redis
    _redis_client = redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=2)
    _redis_client.ping()
    _use_redis = True
except Exception:
    _use_redis = False


# ---------------------------------------------------------------------
# In-memory LRU cache (fallback)
# ---------------------------------------------------------------------
class MemoryCache:
    """Simple LRU cache with TTL support."""

    def __init__(self, max_size=512):
        self._cache = OrderedDict()
        self._ttl = {}
        self._max_size = max_size
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._cache:
                if time.time() < self._ttl.get(key, 0):
                    self._cache.move_to_end(key)
                    return self._cache[key]
                else:
                    del self._cache[key]
                    del self._ttl[key]
        return None

    def set(self, key, value, ttl=300):
        with self._lock:
            if key in self._cache:
                del self._cache[key]
            self._cache[key] = value
            self._ttl[key] = time.time() + ttl
            if len(self._cache) > self._max_size:
                oldest = next(iter(self._cache))
                del self._cache[oldest]
                del self._ttl[oldest]

    def delete(self, key):
        with self._lock:
            self._cache.pop(key, None)
            self._ttl.pop(key, None)

    def clear(self, prefix=None):
        with self._lock:
            if prefix:
                keys_to_delete = [k for k in self._cache if k.startswith(prefix)]
                for k in keys_to_delete:
                    del self._cache[k]
                    self._ttl.pop(k, None)
            else:
                self._cache.clear()
                self._ttl.clear()

    def stats(self):
        with self._lock:
            return {"size": len(self._cache), "max_size": self._max_size, "backend": "memory"}


_memory_cache = MemoryCache()


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------
def cache_get(key):
    """Get a value from cache."""
    if _use_redis:
        try:
            val = _redis_client.get(key)
            if val is not None:
                return json.loads(val)
        except Exception:
            pass
    return _memory_cache.get(key)


def cache_set(key, value, ttl=300):
    """Set a value in cache with TTL in seconds."""
    if _use_redis:
        try:
            _redis_client.setex(key, ttl, json.dumps(value, default=str))
            return
        except Exception:
            pass
    _memory_cache.set(key, value, ttl)


def cache_delete(key):
    """Delete a specific key from cache."""
    if _use_redis:
        try:
            _redis_client.delete(key)
        except Exception:
            pass
    _memory_cache.delete(key)


def cache_clear(prefix=None):
    """Clear cache, optionally by prefix."""
    if _use_redis:
        try:
            if prefix:
                keys = _redis_client.keys(f"{prefix}*")
                if keys:
                    _redis_client.delete(*keys)
            else:
                _redis_client.flushdb()
        except Exception:
            pass
    _memory_cache.clear(prefix)


def cache_stats():
    """Return cache statistics."""
    if _use_redis:
        try:
            info = _redis_client.info("memory")
            return {
                "backend": "redis",
                "url": REDIS_URL,
                "used_memory_human": info.get("used_memory_human", "unknown"),
                "keys": _redis_client.dbsize(),
            }
        except Exception:
            pass
    return _memory_cache.stats()


def _make_key(prefix, *args, **kwargs):
    """Build a cache key from prefix + arguments."""
    parts = [prefix]
    for a in args:
        parts.append(str(a))
    for k, v in sorted(kwargs.items()):
        parts.append(f"{k}={v}")
    raw = ":".join(parts)
    # Hash if too long
    if len(raw) > 200:
        return f"{prefix}:{hashlib.md5(raw.encode()).hexdigest()}"
    return raw


def cached(ttl=300, prefix="default"):
    """Decorator that caches function return values.

    Args:
        ttl: time-to-live in seconds (default 300 = 5 min)
        prefix: cache key prefix for selective invalidation
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = _make_key(prefix, *args, **kwargs)
            result = cache_get(key)
            if result is not None:
                return result
            result = func(*args, **kwargs)
            # Only cache JSON-serializable results
            if result is not None:
                try:
                    json.dumps(result, default=str)
                    cache_set(key, result, ttl)
                except (TypeError, ValueError):
                    pass
            return result
        wrapper.cache_prefix = prefix
        wrapper.cache_clear = lambda: cache_clear(prefix)
        return wrapper
    return decorator


def invalidate(prefix):
    """Invalidate all cache entries with a given prefix."""
    cache_clear(prefix)
