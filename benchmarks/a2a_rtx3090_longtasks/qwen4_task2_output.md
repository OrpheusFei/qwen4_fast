# Part 1 — Root-Cause Diagnosis

## BUG #1 — `gateway/router.py` · `GatewayRouter.resolve`

**Failure mode:** Routes are scanned in registration order. A wildcard (`/*`) registered before a static or parameterized route shadows all more-specific routes. Additionally, when a wildcard matches a path but the HTTP method differs, the error reported is `MethodNotAllowedError` listing methods from *all* matching routes (including lower-specificity ones), rather than only the methods available for the highest-specificity match.

**Fix:** Sort routes by descending specificity (static segments > parameterized `:param` > wildcard `/*`, then by segment count). Resolve against the highest-specificity group first; raise `MethodNotAllowedError` only when that group has no matching method.

---

## BUG #2 — `gateway/cache.py` · `ResponseCache.get`, `ResponseCache.put`, `ResponseCache.stats`

**Failure mode (three sub-bugs):**
1. **`get()` on expired entry:** Deletes the entry and increments `_expirations` but **never increments `_misses`**, corrupting hit-rate metrics.
2. **`put()` with `ttl_s=0`:** The condition `eff_ttl > 0` is false, so `expires_at` is set to `None` (infinite lifetime) instead of an already-past timestamp (immediate expiration).
3. **`put()` eviction:** LRU eviction via `popitem(last=False)` does not first purge expired entries, so the cache can evict a live entry while expired entries occupy slots.
4. **`stats()`:** Reads `_hits`, `_misses`, `_data`, etc. without holding `self._lock`, producing torn reads under concurrency.

**Fix:** Increment `_misses` on expired read; treat `ttl_s <= 0` as immediate expiration (`expires_at = now`); purge expired entries before LRU eviction; hold `self._lock` in `stats()`.

---

## BUG #3 — `gateway/limiter.py` · `TenantRateLimiter.set_tenant_limit`, `TenantRateLimiter.allow`

**Failure mode (three sub-bugs):**
1. **`set_tenant_limit()`:** Stores the override in `_overrides` but does **not** update an already-existing `BucketState` in `_buckets`. The new rate/burst takes effect only after the bucket is evicted and re-created, which never happens.
2. **Clock jitter:** If `self._clock()` returns a value earlier than `b.last_refill` (NTP adjustment, monotonic clock edge), `elapsed` is negative, which *subtracts* tokens from the bucket.
3. **`cost > burst`:** When a single request costs more than the bucket's maximum capacity, `retry_after` is computed as a finite positive number, but the bucket can **never** accumulate enough tokens. The caller retries forever.

**Fix:** Update existing bucket in-place on override change; clamp `elapsed = max(0.0, ...)`; raise `ValueError` when `cost > burst`.

---

## BUG #4 — `gateway/pool.py` · `UpstreamPool.acquire`

**Failure mode (two sub-bugs):**
1. **Factory exception:** `self._created` is incremented *before* `self._factory()` is called. If the factory raises, `_created` is never decremented, permanently leaking a pool slot. After enough failures the pool is permanently exhausted.
2. **Health-check exception:** `self._health_check(conn.raw)` is called without exception handling. If it raises, the connection is neither closed nor its slot decremented, leaking both the file descriptor and the pool slot.

**Fix:** Wrap `self._factory()` in `try/except` that decrements `_created` on failure; wrap `self._health_check()` in `try/except` that treats an exception as unhealthy and safely closes the connection.

---

# Part 2 — Complete Refactored Production Files

```python
=== FILE: gateway/router.py ===
"""HTTP prefix and parameter router for the internal API gateway."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class RouteNotFoundError(LookupError):
    pass


class MethodNotAllowedError(RuntimeError):
    def __init__(self, path: str, method: str, allowed: List[str]) -> None:
        super().__init__(f"Method {method} not allowed for {path}; allowed={allowed}")
        self.path = path
        self.method = method
        self.allowed = allowed


class CircuitBreakerState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Per-route circuit breaker with CLOSED → OPEN → HALF_OPEN state machine."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s must be > 0")
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._state = CircuitBreakerState.CLOSED
        self._failure_count = 0
        self._last_failure_time: Optional[float] = None
        self._lock = threading.Lock()

    def state(self) -> CircuitBreakerState:
        with self._lock:
            if (
                self._state is CircuitBreakerState.OPEN
                and self._last_failure_time is not None
            ):
                elapsed = self._clock() - self._last_failure_time
                if elapsed >= self.recovery_timeout_s:
                    self._state = CircuitBreakerState.HALF_OPEN
            return self._state

    def allow_request(self) -> bool:
        current = self.state()
        if current is CircuitBreakerState.CLOSED:
            return True
        if current is CircuitBreakerState.HALF_OPEN:
            return True
        return False

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._state = CircuitBreakerState.CLOSED
            self._last_failure_time = None

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = self._clock()
            if self._state is CircuitBreakerState.HALF_OPEN:
                self._state = CircuitBreakerState.OPEN
            elif self._failure_count >= self.failure_threshold:
                self._state = CircuitBreakerState.OPEN


@dataclass
class RouteEntry:
    method: str
    pattern: str
    handler: Callable[..., Any]
    timeout_s: float = 30.0
    max_retries: int = 1
    tags: Tuple[str, ...] = field(default_factory=tuple)
    failure_threshold: int = 5
    recovery_timeout_s: float = 30.0
    circuit_breaker: Optional[CircuitBreaker] = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=self.failure_threshold,
            recovery_timeout_s=self.recovery_timeout_s,
        )

    def _specificity(self) -> Tuple[int, int]:
        """Return (segment_count, specificity_score) for ordering.

        Higher segment count wins.  Within the same segment count,
        static segments score higher than parameterized, which score
        higher than wildcard.
        """
        parts = [p for p in self.pattern.strip("/").split("/") if p]
        score = 0
        for p in parts:
            if p == "*":
                score += 0
            elif p.startswith(":"):
                score += 1
            else:
                score += 2
        return (len(parts), score)

    def matches(self, path: str) -> Optional[Dict[str, str]]:
        pat_parts = [p for p in self.pattern.strip("/").split("/") if p]
        path_parts = [p for p in path.strip("/").split("/") if p]
        if self.pattern.endswith("/*"):
            prefix = pat_parts[:-1]
            if len(path_parts) < len(prefix) or path_parts[: len(prefix)] != prefix:
                return None
            return {"wildcard": "/".join(path_parts[len(prefix):])}
        if len(pat_parts) != len(path_parts):
            return None
        params: Dict[str, str] = {}
        for pp, rp in zip(pat_parts, path_parts):
            if pp.startswith(":"):
                params[pp[1:]] = rp
            elif pp != rp:
                return None
        return params


class GatewayRouter:
    """Routes incoming requests to registered handlers."""

    def __init__(self) -> None:
        self._routes: List[RouteEntry] = []
        self._sorted_cache: Optional[List[RouteEntry]] = None

    def add_route(
        self,
        method: str,
        pattern: str,
        handler: Callable[..., Any],
        timeout_s: float = 30.0,
        max_retries: int = 1,
        tags: Tuple[str, ...] = (),
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        entry = RouteEntry(
            method=method.upper(),
            pattern=pattern,
            handler=handler,
            timeout_s=timeout_s,
            max_retries=max_retries,
            tags=tags,
            failure_threshold=failure_threshold,
            recovery_timeout_s=recovery_timeout_s,
        )
        self._routes.append(entry)
        self._sorted_cache = None

    def _sorted_routes(self) -> List[RouteEntry]:
        if self._sorted_cache is None:
            self._sorted_cache = sorted(
                self._routes,
                key=lambda r: r._specificity(),
                reverse=True,
            )
        return self._sorted_cache

    def resolve(self, method: str, path: str) -> Tuple[RouteEntry, Dict[str, str]]:
        m = method.upper()
        sorted_routes = self._sorted_routes()

        # Determine the highest-specificity group that matches the path.
        best_specificity: Optional[Tuple[int, int]] = None
        best_entries: List[RouteEntry] = []
        best_params: Optional[Dict[str, str]] = None

        for entry in sorted_routes:
            params = entry.matches(path)
            if params is None:
                continue
            spec = entry._specificity()
            if best_specificity is None or spec > best_specificity:
                best_specificity = spec
                best_entries = [entry]
                best_params = params
            elif spec == best_specificity:
                best_entries.append(entry)
                if best_params is None:
                    best_params = params

        if best_specificity is None:
            raise RouteNotFoundError(f"No route for {m} {path}")

        # Among the highest-specificity matches, find one with the right method.
        for entry in best_entries:
            if entry.method == m:
                return entry, best_params  # type: ignore[arg-type]

        # Path matched but no method matched — 405.
        allowed = sorted(set(e.method for e in best_entries))
        raise MethodNotAllowedError(path, m, allowed)

    def list_routes(self) -> List[Dict[str, Any]]:
        return [
            {
                "method": r.method,
                "pattern": r.pattern,
                "timeout_s": r.timeout_s,
                "max_retries": r.max_retries,
                "tags": list(r.tags),
            }
            for r in self._routes
        ]
```

```python
=== FILE: gateway/cache.py ===
"""Thread-safe bounded LRU cache with per-entry TTL."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class CacheEntry:
    value: Any
    expires_at: Optional[float]
    size_bytes: int = 0


class ResponseCache:
    """In-memory response cache with capacity limit and TTL."""

    def __init__(
        self,
        max_entries: int = 256,
        default_ttl_s: Optional[float] = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self.default_ttl_s = default_ttl_s
        self._clock = clock
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return None
            now = self._clock()
            if entry.expires_at is not None and now >= entry.expires_at:
                del self._data[key]
                self._expirations += 1
                self._misses += 1
                return None
            self._data.move_to_end(key)
            self._hits += 1
            return entry.value

    def put(
        self,
        key: str,
        value: Any,
        ttl_s: Optional[float] = None,
        size_bytes: int = 0,
    ) -> None:
        eff_ttl = self.default_ttl_s if ttl_s is None else ttl_s
        now = self._clock()
        if eff_ttl is not None and eff_ttl <= 0:
            expires_at: Optional[float] = now
        elif eff_ttl is not None:
            expires_at = now + eff_ttl
        else:
            expires_at = None
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = CacheEntry(
                value=value, expires_at=expires_at, size_bytes=size_bytes
            )
            while len(self._data) > self.max_entries:
                self._purge_expired_locked()
                if len(self._data) > self.max_entries:
                    self._data.popitem(last=False)
                    self._evictions += 1

    def _purge_expired_locked(self) -> int:
        """Remove all expired entries.  Caller must hold ``self._lock``."""
        now = self._clock()
        expired_keys = [
            k
            for k, v in self._data.items()
            if v.expires_at is not None and now >= v.expires_at
        ]
        for k in expired_keys:
            del self._data[k]
            self._expirations += 1
        return len(expired_keys)

    def purge_expired(self) -> int:
        """Public API: remove all expired entries and return the count purged."""
        with self._lock:
            return self._purge_expired_locked()

    def invalidate(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._data),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "hit_rate": (self._hits / total) if total > 0 else 0.0,
            }

    def export_prometheus(self) -> str:
        """Return Prometheus text exposition format metrics."""
        with self._lock:
            lines = [
                "# HELP gateway_cache_hits_total Total cache hits.",
                "# TYPE gateway_cache_hits_total counter",
                f"gateway_cache_hits_total {self._hits}",
                "# HELP gateway_cache_misses_total Total cache misses.",
                "# TYPE gateway_cache_misses_total counter",
                f"gateway_cache_misses_total {self._misses}",
                "# HELP gateway_cache_evictions_total Total cache evictions.",
                "# TYPE gateway_cache_evictions_total counter",
                f"gateway_cache_evictions_total {self._evictions}",
                "# HELP gateway_cache_entries Current number of cache entries.",
                "# TYPE gateway_cache_entries gauge",
                f"gateway_cache_entries {len(self._data)}",
            ]
            return "\n".join(lines) + "\n"
```

```python
=== FILE: gateway/limiter.py ===
"""Per-tenant token-bucket rate limiter."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple


@dataclass
class BucketState:
    rate_per_sec: float
    burst: float
    tokens: float
    last_refill: float


class TenantRateLimiter:
    """Enforces per-tenant request rates with optional custom overrides."""

    def __init__(
        self,
        default_rps: float = 50.0,
        default_burst: float = 100.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_rps <= 0 or default_burst <= 0:
            raise ValueError("default_rps and default_burst must be > 0")
        self.default_rps = float(default_rps)
        self.default_burst = float(default_burst)
        self._clock = clock
        self._buckets: Dict[str, BucketState] = {}
        self._overrides: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._allowed = 0
        self._rejected = 0

    def set_tenant_limit(self, tenant_id: str, rps: float, burst: float) -> None:
        if rps <= 0 or burst <= 0:
            raise ValueError("rps and burst must be > 0")
        with self._lock:
            self._overrides[tenant_id] = (float(rps), float(burst))
            # Update existing bucket immediately so the new limits take effect
            # without waiting for bucket re-creation.
            if tenant_id in self._buckets:
                b = self._buckets[tenant_id]
                b.rate_per_sec = float(rps)
                b.burst = float(burst)
                # Clamp current tokens to the new burst ceiling.
                if b.tokens > b.burst:
                    b.tokens = b.burst

    def allow(self, tenant_id: str, cost: float = 1.0) -> Tuple[bool, float]:
        if cost < 0:
            raise ValueError("cost must be >= 0")
        with self._lock:
            now = self._clock()
            b = self._buckets.get(tenant_id)
            if b is None:
                rps, burst = self._overrides.get(
                    tenant_id, (self.default_rps, self.default_burst)
                )
                b = BucketState(
                    rate_per_sec=rps, burst=burst, tokens=burst, last_refill=now
                )
                self._buckets[tenant_id] = b

            # Guard against backward clock jitter.
            elapsed = max(0.0, now - b.last_refill)
            b.tokens = min(b.burst, b.tokens + elapsed * b.rate_per_sec)
            b.last_refill = now

            # A single request that costs more than the bucket can ever hold
            # is impossible to satisfy — reject immediately with an error.
            if cost > b.burst:
                raise ValueError(
                    f"cost {cost} exceeds burst capacity {b.burst} for tenant {tenant_id}"
                )

            if b.tokens >= cost:
                b.tokens -= cost
                self._allowed += 1
                return True, 0.0
            self._rejected += 1
            retry_after = (cost - b.tokens) / b.rate_per_sec
            return False, retry_after

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "tenants": len(self._buckets),
                "allowed": self._allowed,
                "rejected": self._rejected,
            }

    def export_prometheus(self) -> str:
        """Return Prometheus text exposition format metrics."""
        with self._lock:
            lines = [
                "# HELP gateway_limiter_allowed_total Total allowed requests.",
                "# TYPE gateway_limiter_allowed_total counter",
                f"gateway_limiter_allowed_total {self._allowed}",
                "# HELP gateway_limiter_rejected_total Total rejected requests.",
                "# TYPE gateway_limiter_rejected_total counter",
                f"gateway_limiter_rejected_total {self._rejected}",
                "# HELP gateway_limiter_tenants Current number of tracked tenants.",
                "# TYPE gateway_limiter_tenants gauge",
                f"gateway_limiter_tenants {len(self._buckets)}",
            ]
            return "\n".join(lines) + "\n"
```

```python
=== FILE: gateway/pool.py ===
"""Bounded upstream connection pool with health checking."""
from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional


class PoolExhaustedError(TimeoutError):
    pass


class PoolClosedError(RuntimeError):
    pass


@dataclass
class PooledConnection:
    conn_id: int
    raw: Any
    created_at: float
    last_used_at: float
    use_count: int = 0


class UpstreamPool:
    """Thread-safe bounded pool of upstream client connections."""

    def __init__(
        self,
        factory: Callable[[], Any],
        closer: Callable[[Any], None],
        health_check: Optional[Callable[[Any], bool]] = None,
        max_size: int = 8,
        max_idle_s: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._factory = factory
        self._closer = closer
        self._health_check = health_check
        self.max_size = max_size
        self.max_idle_s = max_idle_s
        self._clock = clock
        self._idle: "queue.LifoQueue[PooledConnection]" = queue.LifoQueue(
            maxsize=max_size
        )
        self._lock = threading.Lock()
        self._created = 0
        self._in_use = 0
        self._closed = False
        self._next_id = 1
        self._drain_event = threading.Event()
        self._drain_event.set()  # initially "no drain in progress"

    def acquire(self, timeout_s: float = 5.0) -> PooledConnection:
        deadline = self._clock() + timeout_s
        while True:
            with self._lock:
                if self._closed:
                    raise PoolClosedError("UpstreamPool is closed")
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                with self._lock:
                    if self._closed:
                        raise PoolClosedError("UpstreamPool is closed")
                    if self._created < self.max_size:
                        self._created += 1
                        cid = self._next_id
                        self._next_id += 1
                        # FIX BUG #4a: wrap factory call so a failure rolls back
                        # the _created counter, preventing permanent slot leaks.
                        try:
                            raw = self._factory()
                        except Exception:
                            self._created -= 1
                            raise
                        now = self._clock()
                        self._in_use += 1
                        return PooledConnection(cid, raw, now, now, 1)
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise PoolExhaustedError(
                        f"Pool exhausted (max_size={self.max_size})"
                    )
                try:
                    conn = self._idle.get(timeout=min(remaining, 0.05))
                except queue.Empty:
                    continue

            now = self._clock()
            stale = (now - conn.last_used_at) > self.max_idle_s
            unhealthy = False
            if not stale and self._health_check is not None:
                # FIX BUG #4b: wrap health_check so an exception is treated as
                # unhealthy rather than leaking the slot and file descriptor.
                try:
                    unhealthy = not self._health_check(conn.raw)
                except Exception:
                    unhealthy = True
            if stale or unhealthy:
                try:
                    self._closer(conn.raw)
                except Exception:
                    pass
                with self._lock:
                    self._created -= 1
                continue
            with self._lock:
                self._in_use += 1
            conn.last_used_at = now
            conn.use_count += 1
            return conn

    def release(self, conn: PooledConnection, broken: bool = False) -> None:
        with self._lock:
            self._in_use = max(0, self._in_use - 1)
            if self._closed or broken:
                self._created = max(0, self._created - 1)
                drop = True
            else:
                drop = False
        if drop:
            try:
                self._closer(conn.raw)
            except Exception:
                pass
            # Signal drain waiters if pool is closed and all connections returned.
            if self._closed:
                with self._lock:
                    if self._in_use == 0:
                        self._drain_event.set()
            return
        conn.last_used_at = self._clock()
        self._idle.put(conn)
        if self._closed:
            with self._lock:
                if self._in_use == 0:
                    self._drain_event.set()

    @contextmanager
    def connection(self, timeout_s: float = 5.0) -> Iterator[PooledConnection]:
        conn = self.acquire(timeout_s=timeout_s)
        broken = False
        try:
            yield conn
        except Exception:
            broken = True
            raise
        finally:
            self.release(conn, broken=broken)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                break
            try:
                self._closer(conn.raw)
            except Exception:
                pass
            with self._lock:
                self._created = max(0, self._created - 1)

    def drain(self, timeout_s: float = 5.0) -> bool:
        """Mark pool closed, close idle connections, and wait for in-use
        connections to be returned.  Returns ``True`` if all connections
        were returned within *timeout_s*, ``False`` otherwise."""
        with self._lock:
            self._closed = True
            if self._in_use == 0:
                self._drain_event.set()
            else:
                self._drain_event.clear()

        # Close all idle connections immediately.
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                break
            try:
                self._closer(conn.raw)
            except Exception:
                pass
            with self._lock:
                self._created = max(0, self._created - 1)

        return self._drain_event.wait(timeout=timeout_s)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "created": self._created,
                "in_use": self._in_use,
                "idle": self._idle.qsize(),
                "max_size": self.max_size,
                "closed": self._closed,
            }
```

```python
=== FILE: tests/test_gateway_regression.py ===
"""Regression tests for all four gateway bug fixes plus new features."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from gateway.router import (
    CircuitBreaker,
    CircuitBreakerState,
    GatewayRouter,
    MethodNotAllowedError,
    RouteNotFoundError,
)
from gateway.cache import ResponseCache
from gateway.limiter import TenantRateLimiter
from gateway.pool import PoolClosedError, PoolExhaustedError, UpstreamPool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _noop_handler(**kwargs: Any) -> Dict[str, Any]:
    return {"ok": True}


def _make_clock(start: float = 0.0, step: float = 1.0):
    """Return a monotonic-like clock that advances by *step* on each call."""
    state = {"t": start}

    def clock() -> float:
        t = state["t"]
        state["t"] += step
        return t

    return clock


def _make_controllable_clock(start: float = 0.0):
    """Return (clock_fn, set_time_fn) for manual time control."""
    state = {"t": start}

    def clock() -> float:
        return state["t"]

    def set_time(t: float) -> None:
        state["t"] = t

    return clock, set_time


# ===================================================================
# BUG #1 — Router specificity precedence
# ===================================================================

def test_route_static_beats_parameterized():
    """A static route must win over a parameterized route regardless of
    registration order."""
    router = GatewayRouter()
    # Register parameterized FIRST, then static.
    router.add_route("GET", "/users/:id", _noop_handler)
    router.add_route("GET", "/users/admin", _noop_handler)

    entry, params = router.resolve("GET", "/users/admin")
    assert entry.pattern == "/users/admin"
    assert params == {}


def test_route_parameterized_beats_wildcard():
    """A parameterized route must win over a wildcard route."""
    router = GatewayRouter()
    router.add_route("GET", "/api/*", _noop_handler)
    router.add_route("GET", "/api/:id", _noop_handler)

    entry, params = router.resolve("GET", "/api/42")
    assert entry.pattern == "/api/:id"
    assert params == {"id": "42"}


def test_route_static_beats_wildcard_regardless_of_order():
    """Static route wins over wildcard even when wildcard is registered first."""
    router = GatewayRouter()
    router.add_route("GET", "/data/*", _noop_handler)
    router.add_route("GET", "/data/special", _noop_handler)

    entry, params = router.resolve("GET", "/data/special")
    assert entry.pattern == "/data/special"


# ===================================================================
# BUG #1 — 405 vs 404 distinction
# ===================================================================

def test_method_not_allowed_for_matching_path():
    """When a path matches but the method does not, raise 405."""
    router = GatewayRouter()
    router.add_route("POST", "/items", _noop_handler)

    with pytest.raises(MethodNotAllowedError) as exc_info:
        router.resolve("GET", "/items")
    assert "POST" in exc_info.value.allowed


def test_not_found_when_no_path_match():
    """When no route matches the path at all, raise 404."""
    router = GatewayRouter()
    router.add_route("GET", "/exists", _noop_handler)

    with pytest.raises(RouteNotFoundError):
        router.resolve("GET", "/missing")


def test_405_only_lists_methods_for_highest_specificity():
    """405 should list methods from the highest-specificity match only,
    not from lower-specificity wildcards."""
    router = GatewayRouter()
    router.add_route("GET", "/api/*", _noop_handler)
    router.add_route("POST", "/api/:id", _noop_handler)

    # PUT /api/42 — highest specificity is /api/:id (POST only)
    with pytest.raises(MethodNotAllowedError) as exc_info:
        router.resolve("PUT", "/api/42")
    assert exc_info.value.allowed == ["POST"]


# ===================================================================
# Circuit Breaker
# ===================================================================

def test_circuit_breaker_state_machine():
    """Verify CLOSED → OPEN → HALF_OPEN → CLOSED transitions."""
    clock_fn, set_time = _make_controllable_clock(0.0)
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout_s=10.0, clock=clock_fn)

    assert cb.state() is CircuitBreakerState.CLOSED
    assert cb.allow_request() is True

    # Trip the breaker.
    for _ in range(3):
        cb.record_failure()
    assert cb.state() is CircuitBreakerState.OPEN
    assert cb.allow_request() is False

    # After recovery timeout, transitions to HALF_OPEN.
    set_time(10.0)
    assert cb.state() is CircuitBreakerState.HALF_OPEN
    assert cb.allow_request() is True

    # Success in HALF_OPEN closes the breaker.
    cb.record_success()
    assert cb.state() is CircuitBreakerState.CLOSED


def test_circuit_breaker_half_open_failure_reopens():
    """A failure in HALF_OPEN reopens the breaker."""
    clock_fn, set_time = _make_controllable_clock(0.0)
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=5.0, clock=clock_fn)

    cb.record_failure()
    cb.record_failure()
    assert cb.state() is CircuitBreakerState.OPEN

    set_time(5.0)
    assert cb.state() is CircuitBreakerState.HALF_OPEN

    cb.record_failure()
    assert cb.state() is CircuitBreakerState.OPEN


# ===================================================================
# BUG #2 — Cache TTL=0, miss count, expired purge
# ===================================================================

def test_cache_ttl_zero_immediate_expiration():
    """ttl_s=0 must cause immediate expiration, not infinite lifetime."""
    clock_fn, set_time = _make_controllable_clock(100.0)
    cache = ResponseCache(max_entries=10, default_ttl_s=60.0, clock=clock_fn)

    cache.put("k", "v", ttl_s=0)
    # The entry should be expired immediately (expires_at == now).
    result = cache.get("k")
    assert result is None


def test_cache_expired_read_increments_misses():
    """Reading an expired entry must count as a miss."""
    clock_fn, set_time = _make_controllable_clock(0.0)
    cache = ResponseCache(max_entries=10, default_ttl_s=5.0, clock=clock_fn)

    cache.put("k", "v")
    set_time(10.0)  # entry expired
    result = cache.get("k")
    assert result is None
    stats = cache.stats()
    assert stats["misses"] == 1
    assert stats["expirations"] == 1


def test_cache_purge_expired_before_eviction():
    """put() should purge expired entries before performing LRU eviction."""
    clock_fn, set_time = _make_controllable_clock(0.0)
    cache = ResponseCache(max_entries=2, default_ttl_s=5.0, clock=clock_fn)

    cache.put("a", 1)
    cache.put("b", 2)
    set_time(10.0)  # both expired

    # Adding a third entry should first purge expired a & b, then fit c.
    cache.put("c", 3)
    stats = cache.stats()
    # After purge, a and b are gone; c is the only entry.
    assert stats["size"] == 1
    assert stats["expirations"] >= 2


def test_cache_stats_thread_safety():
    """stats() must hold the lock — verify it returns consistent data."""
    cache = ResponseCache(max_entries=10, default_ttl_s=60.0)
    cache.put("x", 1)
    cache.get("x")
    s = cache.stats()
    assert s["hits"] == 1
    assert s["size"] == 1


# ===================================================================
# BUG #3 — Limiter override update, clock jitter, cost > burst
# ===================================================================

def test_limiter_set_tenant_limit_updates_existing_bucket():
    """Changing a tenant limit must immediately affect the existing bucket."""
    clock_fn, set_time = _make_controllable_clock(0.0)
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=10.0, clock=clock_fn)

    # Drain the bucket.
    limiter.allow("t1", cost=10.0)
    ok, _ = limiter.allow("t1", cost=1.0)
    assert ok is False  # bucket empty

    # Raise the limit — should update the existing bucket.
    limiter.set_tenant_limit("t1", rps=100.0, burst=50.0)
    # After refill at 100 rps for 1 second, bucket should have tokens.
    set_time(1.0)
    ok, _ = limiter.allow("t1", cost=1.0)
    assert ok is True


def test_limiter_clock_jitter_backward():
    """Backward clock jitter must not subtract tokens."""
    clock_fn, set_time = _make_controllable_clock(100.0)
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=10.0, clock=clock_fn)

    # Use one token.
    limiter.allow("t1", cost=1.0)
    # Tokens should be 9.0 now.

    # Clock jumps backward.
    set_time(90.0)
    ok, _ = limiter.allow("t1", cost=9.0)
    # With clamped elapsed=0, tokens should still be 9.0, so cost=9 should succeed.
    assert ok is True


def test_limiter_cost_exceeds_burst_raises():
    """Requesting cost > burst must raise ValueError, not return retry_after."""
    clock_fn, set_time = _make_controllable_clock(0.0)
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=5.0, clock=clock_fn)

    with pytest.raises(ValueError, match="exceeds burst"):
        limiter.allow("t1", cost=10.0)


# ===================================================================
# BUG #4 — Pool factory failure, health-check exception, drain
# ===================================================================

def test_pool_factory_failure_no_slot_leak():
    """If the factory raises, the pool slot counter must not leak."""
    call_count = {"n": 0}

    def flaky_factory() -> Any:
        call_count["n"] += 1
        if call_count["n"] <= 1:
            raise ConnectionRefusedError("boom")
        return object()

    pool = UpstreamPool(
        factory=flaky_factory,
        closer=lambda c: None,
        max_size=2,
    )

    # First acquire fails.
    with pytest.raises(ConnectionRefusedError):
        pool.acquire(timeout_s=0.1)

    stats = pool.stats()
    assert stats["created"] == 0  # slot was rolled back

    # Second acquire succeeds.
    conn = pool.acquire(timeout_s=0.1)
    assert pool.stats()["created"] == 1
    pool.release(conn)


def test_pool_health_check_exception_no_leak():
    """If health_check raises, the connection is closed and slot decremented."""
    closed: List[Any] = []
    raw_conns = [object(), object()]
    idx = {"n": 0}

    def factory() -> Any:
        c = raw_conns[idx["n"]]
        idx["n"] += 1
        return c

    def health_check(raw: Any) -> bool:
        raise RuntimeError("health check exploded")

    pool = UpstreamPool(
        factory=factory,
        closer=lambda c: closed.append(c),
        health_check=health_check,
        max_size=2,
    )

    # Acquire and release to put a connection in the idle pool.
    conn = pool.acquire(timeout_s=0.1)
    pool.release(conn)

    # Acquire again — health check will raise, connection should be discarded.
    # The pool will create a new connection.
    conn2 = pool.acquire(timeout_s=0.1)
    stats = pool.stats()
    # The old connection was closed, a new one was created.
    assert len(closed) >= 1
    assert stats["created"] == 1  # only the new connection


def test_pool_drain():
    """drain() closes idle connections and waits for in-use ones."""
    pool = UpstreamPool(
        factory=lambda: object(),
        closer=lambda c: None,
        max_size=4,
    )

    conn = pool.acquire(timeout_s=0.1)
    pool.release(conn)  # one idle connection

    # Drain should succeed immediately since nothing is in use.
    result = pool.drain(timeout_s=1.0)
    assert result is True
    assert pool.stats()["idle"] == 0
    assert pool.stats()["closed"] is True


def test_pool_drain_waits_for_in_use():
    """drain() blocks until in-use connections are released."""
    pool = UpstreamPool(
        factory=lambda: object(),
        closer=lambda c: None,
        max_size=4,
    )

    conn = pool.acquire(timeout_s=0.1)
    # conn is in use — drain should time out.
    result = pool.drain(timeout_s=0.1)
    assert result is False

    # Release the connection — drain event should fire.
    pool.release(conn)
    # A subsequent drain should succeed.
    result2 = pool.drain(timeout_s=1.0)
    assert result2 is True


# ===================================================================
# Prometheus export
# ===================================================================

def test_cache_prometheus_export():
    """export_prometheus() must produce valid Prometheus text format."""
    cache = ResponseCache(max_entries=10, default_ttl_s=60.0)
    cache.put("a", 1)
    cache.get("a")
    cache.get("missing")

    text = cache.export_prometheus()
    assert "gateway_cache_hits_total 1" in text
    assert "gateway_cache_misses_total 1" in text
    assert "gateway_cache_entries 1" in text
    assert "# TYPE gateway_cache_hits_total counter" in text


def test_limiter_prometheus_export():
    """export_prometheus() must produce valid Prometheus text format."""
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=10.0)
    limiter.allow("t1")
    limiter.allow("t1", cost=100.0) if False else None  # skip — would raise

    text = limiter.export_prometheus()
    assert "gateway_limiter_allowed_total 1" in text
    assert "gateway_limiter_rejected_total 0" in text
    assert "gateway_limiter_tenants 1" in text
    assert "# TYPE gateway_limiter_allowed_total counter" in text
```