import re
from contextvars import ContextVar

from fastapi import Request

from app import settings

PUBLIC_OWNER = "public"
_VISITOR_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")

current_visitor: ContextVar[str | None] = ContextVar("current_visitor", default=None)


def visible_owners() -> list[str] | None:
    if not settings.PUBLIC_DEMO:
        return None
    visitor = current_visitor.get()
    return [PUBLIC_OWNER, visitor] if visitor else [PUBLIC_OWNER]


def upload_owner() -> str:
    if not settings.PUBLIC_DEMO:
        return PUBLIC_OWNER
    visitor = current_visitor.get()
    if not visitor:
        raise ValueError("Missing visitor ID.")
    return visitor


async def visitor_middleware(request: Request, call_next):
    visitor = request.headers.get("x-visitor-id", "").strip()
    token = current_visitor.set(visitor if _VISITOR_ID.match(visitor) else None)
    try:
        return await call_next(request)
    finally:
        current_visitor.reset(token)
