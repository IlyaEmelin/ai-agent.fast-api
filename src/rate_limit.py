from functools import lru_cache
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi import Limiter
from slowapi.util import get_remote_address

from src.settings import get_settings


@lru_cache
def get_limiter() -> Limiter:
    return Limiter(key_func=get_remote_address)


def get_chat_rate_limit() -> str:
    # Получите лимит из Settings
    return get_settings().chat_rate_limit

def rate_limit_exceeded_handler(
    request: Request,
    exc: RateLimitExceeded,
) -> JSONResponse:
    retry_after = get_settings().rate_limit_retry_after
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded: {exc.detail}"},
        headers={"Retry-After": str(retry_after)},
    )