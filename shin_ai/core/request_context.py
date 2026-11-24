"""Request-scoped state shared by provider tools."""

import contextvars
from contextlib import contextmanager

web_search_count = contextvars.ContextVar("web_search_count", default=0)
web_search_start_time = contextvars.ContextVar("web_search_start_time", default=0.0)
web_search_exhausted = contextvars.ContextVar("web_search_exhausted", default=False)

# Child tasks inherit the same dict, so retries and provider fallbacks share the limit.
_media_tool_calls: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "media_tool_calls", default=None
)


@contextmanager
def bind_media_tool_budget():
    token = _media_tool_calls.set({})
    try:
        yield
    finally:
        _media_tool_calls.reset(token)


def claim_media_tool_call(tool_name: str) -> bool:
    calls = _media_tool_calls.get()
    if calls is None:
        calls = {}
        _media_tool_calls.set(calls)
    count = calls.get(tool_name, 0)
    if count >= 2:
        return False
    calls[tool_name] = count + 1
    return True


def reset_request_context() -> None:
    web_search_count.set(0)
    web_search_start_time.set(0.0)
    web_search_exhausted.set(False)
