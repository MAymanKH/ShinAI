import asyncio
import sqlite3
import time
import uuid
from datetime import datetime

from shin_ai.services.memory_index import wake_indexer
from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.db import Memory, get_archive
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory_lookup_filters import normalize_memory_name

_RETRY_DELAYS = (0.25, 1.0)
_retry_sleep = asyncio.sleep
_SQLITE_LOCK_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})
_SQLITE_LOCK_MESSAGES = ("database is locked", "database table is locked", "database is busy")


def _is_sqlite_lock_error(error: sqlite3.OperationalError) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if code is not None:
        return (code & 0xFF) in _SQLITE_LOCK_CODES
    message = str(error).lower()
    return any(reason in message for reason in _SQLITE_LOCK_MESSAGES)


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
    if context:
        memory_text = f"User ({speaker}) said: {prompt}\nBot replied: {response}\nContext: {context}"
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

    # Only the interaction itself is embedded so shared timestamp/chat headers
    # do not flatten vector separation; time and chat are filtered via metadata.
    searchable_text = f"passage: User ({speaker}) said: {prompt}\nBot replied: {response}"
    record = Memory(mem_id, memory_text, meta, searchable_text)
    for attempt, delay in enumerate((*_RETRY_DELAYS, None), start=1):
        try:
            await asyncio.to_thread(get_archive().insert, [record])
            break
        except sqlite3.OperationalError as error:
            if delay is None or not _is_sqlite_lock_error(error):
                raise
            delay_ms = round(delay * 1_000)
            logger.warning(
                "Retrying memory save after %s (attempt=%d delay_ms=%d)",
                type(error).__name__,
                attempt,
                delay_ms,
                extra={
                    "event_name": "memory.save_retry",
                    "event_fields": {
                        "error_type": type(error).__name__,
                        "attempt": attempt,
                        "delay_ms": delay_ms,
                    },
                },
            )
            await _retry_sleep(delay)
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
