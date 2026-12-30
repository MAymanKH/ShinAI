"""Request-scoped state shared by provider tools and interaction retrieval."""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from shin_ai.utils.chat_identity import normalize_chat_id, normalize_thread_id

if TYPE_CHECKING:
    from shin_ai.platforms.models import UnifiedMessage

web_search_count = contextvars.ContextVar("web_search_count", default=0)
web_search_start_time = contextvars.ContextVar("web_search_start_time", default=0.0)
web_search_exhausted = contextvars.ContextVar("web_search_exhausted", default=False)


@dataclass(slots=True)
class InteractionHistory:
    """Scoped chat messages acquired once for the active interaction."""

    platform: str
    chat_id: str
    coordination_scope: str
    thread_id: str | None
    entries: list[dict[str, Any]] = field(default_factory=list)
    messages_by_id: dict[str, UnifiedMessage] = field(default_factory=dict)
    deleted_ids: frozenset[str] = frozenset()
    extra_entries_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    fresh_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    live_trigger: UnifiedMessage | None = None
    source: str = "sqlite"

    def matches(
        self,
        *,
        platform: str,
        chat_id: int | str,
        coordination_scope: str | None,
        thread_id: int | str | None = None,
    ) -> bool:
        return (
            self.platform == platform
            and self.chat_id == normalize_chat_id(platform, chat_id)
            and self.coordination_scope == (coordination_scope or platform)
            and self.thread_id == normalize_thread_id(thread_id)
        )


_interaction_history: contextvars.ContextVar[InteractionHistory | None] = contextvars.ContextVar(
    "interaction_history",
    default=None,
)
_memory_snapshot_ns: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "memory_snapshot_ns",
    default=None,
)
_snapshot_clock_lock = threading.Lock()
_last_snapshot_ns = 0


def _next_snapshot_ns() -> int:
    """Return a strictly increasing epoch-nanosecond timestamp for memory ordering."""
    global _last_snapshot_ns
    with _snapshot_clock_lock:
        now = time.time_ns()
        if now <= _last_snapshot_ns:
            now = _last_snapshot_ns + 1
        _last_snapshot_ns = now
        return now


def get_memory_snapshot_ns() -> int:
    """Return the active interaction snapshot timestamp, or a fresh monotonic timestamp."""
    active = _memory_snapshot_ns.get()
    return active if active is not None else _next_snapshot_ns()


@contextmanager
def memory_snapshot_scope(snapshot_ns: int | None = None) -> Iterator[int]:
    """Bind one learned-memory ordering timestamp for an interaction if not already bound."""
    existing = _memory_snapshot_ns.get()
    if snapshot_ns is None and existing is not None:
        yield existing
        return
    resolved = _next_snapshot_ns() if snapshot_ns is None else snapshot_ns
    token = _memory_snapshot_ns.set(resolved)
    try:
        yield resolved
    finally:
        _memory_snapshot_ns.reset(token)


def get_interaction_history() -> InteractionHistory | None:
    return _interaction_history.get()


def get_matching_interaction_history(
    *,
    platform: str,
    chat_id: int | str,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> InteractionHistory | None:
    """Return the active InteractionHistory only when platform, chat, scope, and thread match."""
    active = _interaction_history.get()
    if active is None:
        return None
    if active.matches(
        platform=platform,
        chat_id=chat_id,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
    ):
        return active
    return None


def set_interaction_history(history: InteractionHistory | None) -> None:
    _interaction_history.set(history)


def reset_request_context() -> None:
    web_search_count.set(0)
    web_search_start_time.set(0.0)
    web_search_exhausted.set(False)
    _interaction_history.set(None)
    _memory_snapshot_ns.set(None)
