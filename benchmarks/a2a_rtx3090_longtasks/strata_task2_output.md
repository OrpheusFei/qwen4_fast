# Part 1 — Concise Root-Cause Diagnosis

## BUG #1 — `gateway/router.py` · `GatewayRouter.resolve`

**Failure mode:** Routes are scanned in registration order. A wildcard (`/*`) registered before a static or parameterized route shadows all more-specific routes. Additionally, when a wildcard matches a path but the HTTP method differs, the error reported is `MethodNotAllowedError` listing methods from *all* matching routes (including lower-specificity ones), rather than only the methods available for the highest-specificity match.

**Fix:** Assign each route a specificity score (static segments > parameterized segments > wildcard). Sort candidates by descending specificity before matching. Collect allowed methods only from the highest-specificity tier.

---

## BUG #2 — `gateway/cache.py` · `ResponseCache.get`, `ResponseCache.put`, `ResponseCache.stats`

**Failure mode (three sub-bugs):**
1. **`get()` on expired entry:** Deletes the entry and increments `_expirations` but never increments `_misses`, corrupting hit-rate metrics.
2. **`put()` TTL=0:** `ttl_s == 0` passes the `> 0` guard and falls through to `expires_at = None` (infinite lifetime) instead of being treated as immediately expired.
3. **`put()` eviction:** LRU eviction pops the oldest entry without first purging expired entries, so expired entries occupy capacity and cause premature eviction of live entries.
4. **`stats()`:** Reads `_hits`, `_misses`, `_data`, etc. without holding `self._lock`, producing torn reads under concurrency.

**Fix:** Increment `_misses` on expired read. Treat `ttl_s <= 0` as immediate expiration (`expires_at = now`). Call `_purge_expired()` before the eviction loop. Wrap `stats()` in `self._lock`.

---

## BUG #3 — `gateway/limiter.py` · `TenantRateLimiter.set_tenant_limit`, `TenantRateLimiter.allow`

**Failure mode (three sub-bugs):**
1. **`set_tenant_limit()`:** Stores the override in `_overrides` but never updates an already-existing `BucketState` in `_buckets`. The new rate/burst only takes effect if the tenant's bucket is evicted and re-created, which never happens.
2. **`allow()` clock jitter:** If the monotonic clock jitters backwards, `elapsed` is negative, causing `b.tokens` to *decrease* (tokens go negative), which can lock out a tenant indefinitely.
3. **`allow()` cost > burst:** When `cost > b.burst`, the request can *never* succeed because tokens are capped at `burst`. The returned `retry_after` is finite but misleading — the request is permanently impossible.

**Fix:** Update existing bucket fields and clamp tokens on override. Clamp `elapsed = max(0.0, ...)`. Raise `ValueError` when `cost > burst`.

---

## BUG #4 — `gateway/pool.py` · `UpstreamPool.acquire`

**Failure mode (two sub-bugs):**
1. **Factory exception:** `self._created` is incremented *before* `self._factory()` is called. If the factory raises, `_created` is never decremented, permanently leaking a pool slot. After enough failures the pool is permanently exhausted.
2. **Health-check exception:** If `self._health_check(conn.raw)` raises, the exception propagates uncaught. The connection is never closed (`closer` never called) and `_created` is never decremented, leaking both a slot and a file descriptor.

**Fix:** Wrap `self._factory()` in `try/except` that decrements `_created` on failure. Wrap `self._health_check()` in `try/except` that treats any exception as unhealthy, closes the connection, and decrements `_created`.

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
        self._half_open_successes = 0
        self._lock = threading.Lock()

    def state(self) -> CircuitBreakerState:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    def allow_request(self) -> bool:
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state == CircuitBreakerState.CLOSED:
                return True
            if self._state == CircuitBreakerState.HALF_OPEN:
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._half_open_successes += 1
                if self._half_open_successes >= 1:
                    self._state = CircuitBreakerState.CLOSED
                    self._failure_count = 0
                    self._half_open_successes = 0
                    self._last_failure_time = None
            elif self._state == CircuitBreakerState.CLOSED:
                self._failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            now = self._clock()
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._state = CircuitBreakerState.OPEN
                self._last_failure_time = now
                self._half_open_successes = 0
                return
            self._failure_count += 1
            self._last_failure_time = now
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitBreakerState.OPEN

    def _maybe_transition_to_half_open(self) -> None:
        if (
            self._state == CircuitBreakerState.OPEN
            and self._last_failure_time is not None
        ):
            elapsed = self._clock() - self._last_failure_time
            if elapsed >= self.recovery_timeout_s:
                self._state = CircuitBreakerState.HALF_OPEN
                self._half_open_successes = 0


def _specificity_score(pattern: str) -> int:
    """Compute a specificity score for a route pattern.

    Higher is more specific.  Static segments score 3 each, parameterized
    segments score 2 each, and a trailing wildcard scores 1.  This ensures
    static > parameterized > wildcard regardless of registration order.
    """
    parts = [p for p in pattern.strip("/").split("/") if p]
    score = 0
    for p in parts:
        if p == "*":
            score += 1
        elif p.startswith(":"):
            score += 2
        else:
            score += 3
    return score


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
    _specificity: int = field(default=0, init=False, repr=False)
    _breaker: Optional[CircuitBreaker] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._specificity = _specificity_score(self.pattern)
        self._breaker = CircuitBreaker(
            failure_threshold=self.failure_threshold,
            recovery_timeout_s=self.recovery_timeout_s,
        )

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker  # type: ignore[return-value]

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

    def resolve(self, method: str, path: str) -> Tuple[RouteEntry, Dict[str, str]]:
        """Resolve a request to the most specific matching route.

        Routes are ordered by descending specificity so that static routes
        take precedence over parameterized routes, which take precedence
        over wildcard routes, regardless of registration order.

        Raises MethodNotAllowedError when the path matches a route but the
        HTTP method does not (listing only the methods available at the
        highest-specificity tier).  Raises RouteNotFoundError when no route
        matches the path at all.
        """
        m = method.upper()

        # Sort routes by descending specificity, then by registration order
        # (stable sort preserves insertion order within same specificity).
        sorted_routes = sorted(
            enumerate(self._routes),
            key=lambda pair: (-pair[1]._specificity, pair[0]),
        )

        # First pass: find the highest specificity tier that matches the path.
        best_specificity: Optional[int] = None
        best_entry: Optional[RouteEntry] = None
        best_params: Optional[Dict[str, str]] = None
        matched_methods_at_best: List[str] = []

        for _, entry in sorted_routes:
            params = entry.matches(path)
            if params is None:
                continue
            spec = entry._specificity
            if best_specificity is None:
                best_specificity = spec
            if spec != best_specificity:
                # We've moved past the best tier; stop collecting.
                break
            matched_methods_at_best.append(entry.method)
            if entry.method == m and best_entry is None:
                best_entry = entry
                best_params = params

        if best_entry is not None and best_params is not None:
            return best_entry, best_params

        if matched_methods_at_best:
            raise MethodNotAllowedError(
                path, m, sorted(set(matched_methods_at_best))
            )

        raise RouteNotFoundError(f"No route for {m} {path}")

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
                self._misses += 1  # FIX BUG #2: count expired reads as misses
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
        # FIX BUG #2b: ttl_s <= 0 means immediate expiration, not infinite.
        if eff_ttl is not None and eff_ttl <= 0:
            expires_at = now  # already expired
        elif eff_ttl is not None:
            expires_at = now + eff_ttl
        else:
            expires_at = None  # None means no expiration

        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = CacheEntry(
                value=value, expires_at=expires_at, size_bytes=size_bytes
            )
            # FIX BUG #2: purge expired entries before LRU eviction.
            self._purge_expired_locked()
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self._evictions += 1

    def invalidate(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def purge_expired(self) -> int:
        """Remove all expired entries and return the count of purged entries."""
        with self._lock:
            return self._purge_expired_locked()

    def _purge_expired_locked(self) -> int:
        """Purge expired entries.  Must be called with self._lock held."""
        now = self._clock()
        expired_keys = [
            k
            for k, entry in self._data.items()
            if entry.expires_at is not None and now >= entry.expires_at
        ]
        for k in expired_keys:
            del self._data[k]
            self._expirations += 1
        return len(expired_keys)

    def stats(self) -> Dict[str, Any]:
        # FIX BUG #2c: hold lock while reading shared state.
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
        """Export cache metrics in Prometheus text exposition format."""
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
            # FIX BUG #3a: Update existing bucket immediately when override changes.
            if tenant_id in self._buckets:
                b = self._buckets[tenant_id]
                b.rate_per_sec = float(rps)
                b.burst = float(burst)
                # Clamp tokens to new burst ceiling.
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

            # FIX BUG #3b: Clamp elapsed against backward clock jitter.
            elapsed = max(0.0, now - b.last_refill)
            b.tokens = min(b.burst, b.tokens + elapsed * b.rate_per_sec)
            b.last_refill = now

            # FIX BUG #3b: Reject impossible requests immediately.
            if cost > b.burst:
                raise ValueError(
                    f"cost {cost} exceeds burst capacity {b.burst}; "
                    f"request can never be satisfied"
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
        """Export limiter metrics in Prometheus text exposition format."""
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
        self._drain_event.set()  # Initially set (no drain in progress)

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
                        # FIX BUG #4a: Wrap factory call so exceptions roll back _created.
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
                # FIX BUG #4b: Wrap health_check so exceptions mark connection unhealthy.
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
            in_use = self._in_use
        if drop:
            try:
                self._closer(conn.raw)
            except Exception:
                pass
            if in_use == 0:
                self._drain_event.set()
            return
        conn.last_used_at = self._clock()
        self._idle.put(conn)
        if in_use == 0:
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
        connections to be returned.

        Returns True if all in-use connections were returned within the
        timeout, False otherwise.
        """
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

        # Wait for in-use connections to be released.
        deadline = self._clock() + timeout_s
        while not self._drain_event.is_set():
            remaining = deadline - self._clock()
            if remaining <= 0:
                return False
            self._drain_event.wait(timeout=min(remaining, 0.05))

        return self._drain_event.is_set()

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
"""Regression tests for all four production bug fixes plus new features."""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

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


def _make_clock(start: float = 0.0):
    """Return a controllable clock (callable) with .advance() and .set()."""
    state = {"now": start}

    def clock() -> float:
        return state["now"]

    clock.advance = lambda dt: state.__setitem__("now", state["now"] + dt)  # type: ignore[attr-defined]
    clock.set = lambda t: state.__setitem__("now", t)  # type: ignore[attr-defined]
    return clock


# ===================================================================
# BUG #1 — Route specificity precedence
# ===================================================================

def test_route_static_beats_wildcard_regardless_of_order():
    """Static route must win over wildcard even when wildcard is registered first."""
    router = GatewayRouter()
    router.add_route("GET", "/api/*", _noop_handler)
    router.add_route("GET", "/api/users", _noop_handler)

    entry, params = router.resolve("GET", "/api/users")
    assert entry.pattern == "/api/users"
    assert params == {}


def test_route_parameterized_beats_wildcard():
    """Parameterized route must win over wildcard."""
    router = GatewayRouter()
    router.add_route("GET", "/api/*", _noop_handler)
    router.add_route("GET", "/api/:id", _noop_handler)

    entry, params = router.resolve("GET", "/api/42")
    assert entry.pattern == "/api/:id"
    assert params == {"id": "42"}


def test_route_static_beats_parameterized():
    """Static route must win over parameterized route."""
    router = GatewayRouter()
    router.add_route("GET", "/api/:id", _noop_handler)
    router.add_route("GET", "/api/special", _noop_handler)

    entry, params = router.resolve("GET", "/api/special")
    assert entry.pattern == "/api/special"


# ===================================================================
# BUG #1 — 405 vs 404 distinction
# ===================================================================

def test_method_not_allowed_only_for_matching_path():
    """405 is raised only when the path matches but method differs."""
    router = GatewayRouter()
    router.add_route("POST", "/api/data", _noop_handler)

    with pytest.raises(MethodNotAllowedError) as exc_info:
        router.resolve("GET", "/api/data")
    assert "POST" in exc_info.value.allowed


def test_not_found_when_no_path_match():
    """404 is raised when no route matches the path at all."""
    router = GatewayRouter()
    router.add_route("GET", "/api/data", _noop_handler)

    with pytest.raises(RouteNotFoundError):
        router.resolve("GET", "/api/missing")


def test_405_lists_only_highest_specificity_methods():
    """When a wildcard and a static route both match the path but only the
    wildcard has a different method, the 405 should list only the methods
    from the highest-specificity tier."""
    router = GatewayRouter()
    router.add_route("PUT", "/api/*", _noop_handler)
    router.add_route("POST", "/api/data", _noop_handler)

    with pytest.raises(MethodNotAllowedError) as exc_info:
        router.resolve("GET", "/api/data")
    # Only POST (static, higher specificity) should be listed, not PUT (wildcard).
    assert exc_info.value.allowed == ["POST"]


# ===================================================================
# Circuit Breaker
# ===================================================================

def test_circuit_breaker_opens_after_threshold():
    """Circuit breaker transitions to OPEN after failure_threshold failures."""
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout_s=10.0)
    assert cb.state() == CircuitBreakerState.CLOSED
    assert cb.allow_request() is True

    cb.record_failure()
    cb.record_failure()
    assert cb.state() == CircuitBreakerState.CLOSED

    cb.record_failure()
    assert cb.state() == CircuitBreakerState.OPEN
    assert cb.allow_request() is False


def test_circuit_breaker_half_open_and_recovery():
    """Circuit breaker transitions OPEN → HALF_OPEN → CLOSED on success."""
    clock = _make_clock(0.0)
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=5.0, clock=clock)

    cb.record_failure()
    cb.record_failure()
    assert cb.state() == CircuitBreakerState.OPEN

    clock.advance(5.0)
    assert cb.state() == CircuitBreakerState.HALF_OPEN
    assert cb.allow_request() is True

    cb.record_success()
    assert cb.state() == CircuitBreakerState.CLOSED


def test_circuit_breaker_half_open_failure_reopens():
    """Circuit breaker transitions HALF_OPEN → OPEN on failure."""
    clock = _make_clock(0.0)
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=5.0, clock=clock)

    cb.record_failure()
    assert cb.state() == CircuitBreakerState.OPEN

    clock.advance(5.0)
    assert cb.state() == CircuitBreakerState.HALF_OPEN

    cb.record_failure()
    assert cb.state() == CircuitBreakerState.OPEN


# ===================================================================
# BUG #2 — Cache TTL=0, miss count, expired purge
# ===================================================================

def test_cache_ttl_zero_immediate_expiration():
    """ttl_s=0 should cause immediate expiration, not infinite lifetime."""
    clock = _make_clock(100.0)
    cache = ResponseCache(max_entries=10, default_ttl_s=60.0, clock=clock)
    cache.put("k", "v", ttl_s=0)
    # The entry should be expired immediately (expires_at == now).
    result = cache.get("k")
    assert result is None


def test_cache_expired_read_increments_misses():
    """Reading an expired entry must increment _misses."""
    clock = _make_clock(0.0)
    cache = ResponseCache(max_entries=10, default_ttl_s=1.0, clock=clock)
    cache.put("k", "v")
    clock.advance(2.0)
    result = cache.get("k")
    assert result is None
    stats = cache.stats()
    assert stats["misses"] == 1
    assert stats["expirations"] == 1


def test_cache_purge_expired_before_eviction():
    """Expired entries should be purged before LRU eviction kicks in."""
    clock = _make_clock(0.0)
    cache = ResponseCache(max_entries=2, default_ttl_s=1.0, clock=clock)
    cache.put("a", "1")
    cache.put("b", "2")
    clock.advance(2.0)  # Both "a" and "b" are now expired.
    cache.put("c", "3")  # Should purge a & b first, then add c.
    stats = cache.stats()
    # Only "c" should remain; no eviction should have occurred.
    assert stats["size"] == 1
    assert stats["evictions"] == 0
    assert stats["expirations"] == 2


def test_cache_purge_expired_method():
    """purge_expired() returns the count of purged entries."""
    clock = _make_clock(0.0)
    cache = ResponseCache(max_entries=10, default_ttl_s=1.0, clock=clock)
    cache.put("a", "1")
    cache.put("b", "2")
    clock.advance(2.0)
    purged = cache.purge_expired()
    assert purged == 2
    assert cache.stats()["size"] == 0


# ===================================================================
# BUG #3 — Limiter live override, clock jitter, cost > burst
# ===================================================================

def test_limiter_set_tenant_limit_updates_existing_bucket():
    """Changing a tenant limit must immediately update the existing bucket."""
    clock = _make_clock(0.0)
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=10.0, clock=clock)

    # Drain the bucket.
    for _ in range(10):
        ok, _ = limiter.allow("t1")
        assert ok

    ok, _ = limiter.allow("t1")
    assert not ok  # Bucket is empty.

    # Override to a higher rate.
    limiter.set_tenant_limit("t1", rps=100.0, burst=100.0)
    clock.advance(1.0)  # Refill 100 tokens.

    ok, _ = limiter.allow("t1")
    assert ok  # Should succeed now with the updated rate.


def test_limiter_clock_jitter_does_not_reduce_tokens():
    """Backward clock jitter must not cause tokens to go negative."""
    clock = _make_clock(100.0)
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=10.0, clock=clock)

    limiter.allow("t1")  # tokens = 9
    # Simulate clock jitter backwards.
    clock.set(95.0)
    ok, _ = limiter.allow("t1")
    # Should still succeed (tokens should not have decreased).
    assert ok


def test_limiter_cost_exceeds_burst_raises_value_error():
    """Requesting cost > burst must raise ValueError immediately."""
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=5.0)
    with pytest.raises(ValueError, match="exceeds burst"):
        limiter.allow("t1", cost=10.0)


# ===================================================================
# BUG #4 — Pool factory failure, health-check exception, drain
# ===================================================================

def test_pool_factory_failure_does_not_leak_slot():
    """If factory() raises, _created must be rolled back."""
    call_count = {"n": 0}

    def factory():
        call_count["n"] += 1
        if call_count["n"] <= 1:
            raise ConnectionRefusedError("boom")
        return object()

    pool = UpstreamPool(factory=factory, closer=lambda c: None, max_size=1)

    # First call should raise.
    with pytest.raises(ConnectionRefusedError):
        pool.acquire(timeout_s=0.1)

    stats = pool.stats()
    assert stats["created"] == 0  # Slot was rolled back.

    # Second call should succeed.
    conn = pool.acquire(timeout_s=0.1)
    assert pool.stats()["created"] == 1
    pool.release(conn)


def test_pool_health_check_exception_closes_connection():
    """If health_check raises, the connection is treated as unhealthy and closed."""
    closed: List[Any] = []

    def factory():
        return object()

    def closer(raw):
        closed.append(raw)

    def health_check(raw):
        raise RuntimeError("health check exploded")

    pool = UpstreamPool(
        factory=factory,
        closer=closer,
        health_check=health_check,
        max_size=2,
        max_idle_s=999.0,
    )

    conn = pool.acquire(timeout_s=0.1)
    raw = conn.raw
    pool.release(conn)

    # Acquire again — health check will raise, connection should be closed.
    # We need a factory that returns a new object so the pool can create one.
    conn2 = pool.acquire(timeout_s=0.1)
    assert raw in closed  # The unhealthy connection was closed.
    pool.release(conn2)


def test_pool_drain_waits_for_in_use():
    """drain() should wait for in-use connections to be released."""
    pool = UpstreamPool(factory=object, closer=lambda c: None, max_size=2)
    conn = pool.acquire(timeout_s=0.1)

    # Start drain in a thread.
    result: List[bool] = []

    def do_drain():
        result.append(pool.drain(timeout_s=2.0))

    t = threading.Thread(target=do_drain)
    t.start()

    time.sleep(0.1)
    pool.release(conn)
    t.join(timeout=3.0)

    assert result == [True]
    assert pool.stats()["closed"] is True


# ===================================================================
# Prometheus export
# ===================================================================

def test_cache_prometheus_export_format():
    """export_prometheus() produces valid Prometheus text exposition lines."""
    cache = ResponseCache(max_entries=10, default_ttl_s=60.0)
    cache.put("k", "v")
    cache.get("k")
    text = cache.export_prometheus()
    assert "gateway_cache_hits_total 1" in text
    assert "gateway_cache_misses_total 0" in text
    assert "gateway_cache_entries 1" in text
    assert "# TYPE gateway_cache_hits_total counter" in text


def test_limiter_prometheus_export_format():
    """export_prometheus() produces valid Prometheus text exposition lines."""
    limiter = TenantRateLimiter(default_rps=10.0, default_burst=10.0)
    limiter.allow("t1")
    text = limiter.export_prometheus()
    assert "gateway_limiter_allowed_total 1" in text
    assert "gateway_limiter_rejected_total 0" in text
    assert "gateway_limiter_tenants 1" in text
    assert "# TYPE gateway_limiter_allowed_total counter" in text
```