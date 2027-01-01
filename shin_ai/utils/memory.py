import asyncio
import sqlite3
import time
import uuid
from datetime import datetime

from shin_ai.core.transcript import sanitize_single_line, text_excerpt
from shin_ai.services.memory_index import wake_indexer
from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.db import Memory, get_archive
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory_lookup_filters import normalize_memory_name

_RETRY_DELAYS = (0.25, 1.0)
_SQLITE_LOCK_CODES = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
_MAX_SEARCHABLE_CONTEXT_CHARS = 400


def _format_searchable_context(context: str) -> str:
    cleaned = sanitize_single_line(context, max_chars=0)
    if not cleaned:
        return ""
    return text_excerpt(cleaned, _MAX_SEARCHABLE_CONTEXT_CHARS)


async def save_memory(
    platform: str,
    user_id: int | str,
    username: str | None,
    prompt: str,
    response: str,
    context: str = "",
    chat_id: int | str = 0,
    chat_title: str = "",
    *,
    display_name: str | None = None,
    chat_type: str | None = None,
    guild_id: int | str | None = None,
    guild_name: str | None = None,
    trigger: str | None = None,
    deliveries: str = "",
):
    """Commit the exchange before scheduling any embedding or network work."""
    if not response or not prompt:
        return
    started = time.monotonic()

    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    speaker = display_name or username or str(user_id)
    if username and display_name and normalize_memory_name(username) != normalize_memory_name(display_name):
        speaker = f"{display_name} (@{username.lstrip('@')})"
    clean_context = (context or "").strip()
    if clean_context:
        memory_text = f"User ({speaker}) said: {prompt}\nBot replied: {response}\nContext: {clean_context}"
    else:
        memory_text = f"User ({speaker}) said: {prompt}\nBot replied: {response}"

    if response.startswith("react:"):
        reaction = response.split(":")[1]
        memory_text = f"User ({speaker}) said: {prompt}\nBot reacted with: {reaction}"
    elif response.startswith("sticker:"):
        memory_text = f"User ({speaker}) said: {prompt}\nBot sent a sticker."

    chat_prefix = (
        f" [Chat: {chat_title} on {platform.title()}]" if chat_title else f" [Platform: {platform.title()}]"
    )
    memory_text = f"[{now_str}]{chat_prefix}\n{memory_text}"

    meta = {
        "platform": platform,
        "user_id": str(user_id),
        "timestamp": int(time.time()),
        "date_string": now_str,
        "type": "conversation",
    }
    if username:
        meta["username"] = username
        meta["username_normalized"] = normalize_memory_name(username)
    if display_name:
        display_norm = normalize_memory_name(display_name)
        meta["display_name_normalized"] = display_norm
        parts = display_norm.split()
        if len(parts) > 1:
            meta["first_name_normalized"] = parts[0]
    if chat_id:
        meta["chat_id"] = normalize_chat_id(platform, chat_id)
    if chat_title:
        meta["chat_title"] = chat_title
        meta["chat_title_normalized"] = normalize_memory_name(chat_title)
    if chat_type:
        meta["chat_type"] = chat_type.upper()
    if guild_id:
        meta["guild_id"] = str(guild_id)
    if guild_name:
        meta["guild_name"] = guild_name
    if trigger:
        meta["trigger"] = trigger
    if deliveries:
        meta["deliveries"] = deliveries

    mem_id = str(uuid.uuid4())

    # Embed the exchange plus any bounded reply summary so reply-based exchanges stay
    # retrievable by topic without adding shared timestamp/chat headers.
    searchable_text = f"User ({speaker}) said: {prompt}\nBot replied: {response}"
    searchable_context = _format_searchable_context(clean_context)
    if searchable_context:
        searchable_text = f"{searchable_text}\nContext: {searchable_context}"
    record = Memory(mem_id, memory_text, meta, searchable_text)
    for attempt, delay in enumerate((*_RETRY_DELAYS, None), start=1):
        try:
            await asyncio.to_thread(get_archive().insert, [record])
            break
        except sqlite3.OperationalError as error:
            code = getattr(error, "sqlite_errorcode", None)
            if delay is None or code is None or (code & 0xFF) not in _SQLITE_LOCK_CODES:
                raise
            logger.warning("Retrying memory save (attempt=%d code=%d)", attempt, code)
            await asyncio.sleep(delay)
    wake_indexer()
    duration_ms = round((time.monotonic() - started) * 1000)
    logger.info(
        "Memory archived — platform=%s duration_ms=%d",
        platform,
        duration_ms,
        extra={
            "event_name": "memory.saved",
            "event_fields": {"platform": platform, "duration_ms": duration_ms},
        },
    )
