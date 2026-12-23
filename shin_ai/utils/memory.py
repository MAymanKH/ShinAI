import asyncio
import time
import uuid
from datetime import datetime

from shin_ai.services.embeddings import encode_embedding, get_embedding_service
from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.db import get_chroma_client
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory_lookup_filters import normalize_memory_name

# Lazy-initialized to avoid import-time side effects
_memory_collection = None


def _get_memory_collection():
    """Return the chat memories collection, creating it on first use."""
    global _memory_collection
    if _memory_collection is None:
        _memory_collection = get_chroma_client().get_or_create_collection("chat_memories")
    return _memory_collection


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
    """Save a user-bot interaction to the vector database for on-demand memory_lookup_tool queries."""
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
    embed_started = time.monotonic()
    embedding_tensor = await encode_embedding(get_embedding_service(), searchable_text, background=True)
    embed_ms = max(0, round((time.monotonic() - embed_started) * 1_000))
    embedding = embedding_tensor.tolist()

    write_started = time.monotonic()
    collection = await asyncio.to_thread(_get_memory_collection)
    await asyncio.to_thread(
        collection.add,
        ids=[mem_id],
        documents=[memory_text],
        embeddings=[embedding],
        metadatas=[meta],
    )
    write_ms = max(0, round((time.monotonic() - write_started) * 1_000))
    duration_ms = max(0, round((time.monotonic() - started) * 1_000))
    logger.info(
        "Memory saved — platform=%s embed_ms=%d write_ms=%d duration_ms=%d",
        platform,
        embed_ms,
        write_ms,
        duration_ms,
        extra={
            "event_name": "memory.saved",
            "event_fields": {
                "platform": platform,
                "embed_ms": embed_ms,
                "write_ms": write_ms,
                "duration_ms": duration_ms,
            },
        },
    )
