"""A small in-memory, per-visitor rate limiter for a single-instance public demo."""

import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse

from app import settings

_hits: dict[str, deque[float]] = defaultdict(deque)
_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    # Hosting platforms sit behind a proxy; the first forwarded address is the visitor.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def rate_limit_middleware(request: Request, call_next):
    """Limit model-backed POST requests per visitor so one user cannot exhaust free quotas."""
    if not (settings.RATE_LIMIT_ENABLED and request.method == "POST" and request.url.path.startswith("/api/")):
        return await call_next(request)

    window = settings.RATE_LIMIT_WINDOW_SECONDS
    now = time.monotonic()
    with _lock:
        hits = _hits[_client_ip(request)]
        while hits and now - hits[0] > window:
            hits.popleft()
        if len(hits) >= settings.RATE_LIMIT_REQUESTS:
            retry_after = int(window - (now - hits[0])) + 1
            return JSONResponse(
                status_code=429,
                content={"detail": "You’re sending requests too quickly. Please wait a few minutes and try again."},
                headers={"Retry-After": str(retry_after)},
            )
        hits.append(now)
        # Drop idle visitors occasionally so memory stays bounded.
        if len(_hits) > 5000:
            for ip in [ip for ip, queue in _hits.items() if not queue or now - queue[-1] > window]:
                del _hits[ip]
    return await call_next(request)
