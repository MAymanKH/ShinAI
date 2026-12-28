"""One canonical form for a chat id across platforms.

WhatsApp addresses the same conversation several ways: a bare number, a
number with a device suffix (``:12``), and a full JID (``user@s.whatsapp.net``).
Short-term context and bot-reply tracking both key on chat id, so they have to
agree on which of those forms is canonical or the same chat ends up split
across two buckets.
"""

from __future__ import annotations

_THREAD_MARKER = "#thread:"


def normalize_chat_id(platform: str, chat_id: int | str) -> str:
    """Return a stable chat identity, stripping WhatsApp device suffixes."""
    raw_chat_id = str(chat_id).strip()
    if platform != "whatsapp":
        return raw_chat_id

    lowered = raw_chat_id.lower()
    if "@" in lowered:
        user, server = lowered.split("@", 1)
        user = user.split(":", 1)[0]
        return f"{user}@{server}"
    bare = lowered.split(":", 1)[0]
    if bare and bare.isascii() and bare.isdecimal():
        return f"{bare}@s.whatsapp.net"
    return bare


def normalize_thread_id(thread_id: int | str | None) -> str | None:
    """Return a canonical topic/thread identifier or None when unthreaded."""
    if thread_id is None or isinstance(thread_id, bool):
        return None
    raw = str(thread_id).strip()
    return raw or None


def chat_scope_key(
    scope: str,
    platform: str,
    chat_id: int | str,
    *,
    thread_id: int | str | None = None,
) -> str:
    """Build a namespaced key for per-chat (and optional topic/thread) state."""
    base = f"{scope}_{normalize_chat_id(platform, chat_id)}"
    norm_thread = normalize_thread_id(thread_id)
    if norm_thread is not None:
        return f"{base}{_THREAD_MARKER}{norm_thread}"
    return base


def compact_user_id(user_id: int | str) -> str:
    """Shorten standard WhatsApp JIDs while preserving unique user identity."""
    raw = str(user_id)
    if raw.endswith("@s.whatsapp.net"):
        return raw.removesuffix("@s.whatsapp.net")
    return raw


def user_id_local_part(user_id: int | str) -> str:
    """Return the bare local identifier before any JID server (@s.whatsapp.net, @lid) or device suffix."""
    raw = str(user_id or "").strip()
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    return raw.split(":", 1)[0]


def participant_handle(username: str, user_id: int | str) -> str:
    """Recover a phone handle from a standard JID when storage omitted the redundant handle."""
    raw = str(user_id)
    if raw.endswith("@s.whatsapp.net"):
        return user_id_local_part(raw)
    if raw.endswith("@lid") and username == user_id_local_part(raw):
        return ""
    return username
