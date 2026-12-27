import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse

from app import settings

_hits: dict[str, deque[float]] = defaultdict(deque)
_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    for header in ("cf-connecting-ip", "true-client-ip"):
        value = request.headers.get(header, "").strip()
        if value:
            return value
    return request.client.host if request.client else "unknown"


async def rate_limit_middleware(request: Request, call_next):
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
        if len(_hits) > 5000:
            for ip in [ip for ip, queue in _hits.items() if not queue or now - queue[-1] > window]:
                del _hits[ip]
    return await call_next(request)
