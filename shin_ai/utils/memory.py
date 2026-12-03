import asyncio
import time
import uuid
from datetime import datetime

from shin_ai.services.embeddings import get_embedding_service
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.db import get_chroma_client
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory_lookup_filters import (
    fetch_newest_memories,
    memory_chat_filter,
    memory_name_filter,
    normalize_memory_name,
)
from shin_ai.utils.memory_time import detect_time_filter
from shin_ai.utils.similarity import select_mmr_indices_async, within_distance

# Lazy-initialized to avoid import-time side effects
_memory_collection = None


def _get_memory_collection():
    """Return the chat memories collection, creating it on first use."""
    global _memory_collection
    if _memory_collection is None:
        _memory_collection = get_chroma_client().get_or_create_collection("chat_memories")
    return _memory_collection


# Memory Storage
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
    """
    Saves a user-bot interaction to the vector database.
    """
    try:
        if not response or not prompt:
            return

        # Get formatted timestamp
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

        # Format the memory text.
        speaker = display_name or username or str(user_id)
        if (
            username
            and display_name
            and normalize_memory_name(username) != normalize_memory_name(display_name)
        ):
            speaker = f"{display_name} (@{username.lstrip('@')})"
        if context:
            # If there is context (previous reply), include it so the memory stands on its own
            memory_text = f"User ({speaker}) said: {prompt}\nBot replied: {response}\nContext: {context}"
        else:
            memory_text = f"User ({speaker}) said: {prompt}\nBot replied: {response}"

        # Clean up reaction responses for better reading in future
        if response.startswith("react:"):
            reaction = response.split(":")[1]
            memory_text = f"User ({speaker}) said: {prompt}\nBot reacted with: {reaction}"
        elif response.startswith("sticker:"):
            memory_text = f"User ({speaker}) said: {prompt}\nBot sent a sticker."

        # Add timestamp and chat title to the readable memory text
        chat_prefix = (
            f" [Chat: {chat_title} on {platform.title()}]"
            if chat_title
            else f" [Platform: {platform.title()}]"
        )
        memory_text = f"[{now_str}]{chat_prefix}\n{memory_text}"

        # Metadata for filtering/context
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

        # Unique Memory ID
        mem_id = str(uuid.uuid4())

        # Create embedding.
        # Only the interaction itself is embedded. The timestamp/chat header is
        # identical across every memory, so including it pulls all documents
        # toward each other and measurably flattens retrieval separation --
        # time and chat are filterable through metadata instead.
        # E5 requires the "passage: " prefix for stored documents.
        searchable_text = f"passage: User ({speaker}) said: {prompt}\nBot replied: {response}"
        # Off-thread to avoid blocking event loop
        embedding_tensor = await get_embedding_service().encode(searchable_text)
        embedding = embedding_tensor.tolist()

        await asyncio.to_thread(
            _get_memory_collection().add,
            ids=[mem_id],
            documents=[memory_text],
            embeddings=[embedding],
            metadatas=[meta],
        )
        logger.debug("Memory saved for user %s (chat=%s platform=%s)", username, chat_id, platform)
    except Exception as e:
        logger.error("Failed to save memory for user %s: %s", username, e, exc_info=True)


# Memory Retrieval


async def _familiarity_samples(collection, where: dict, *, limit: int = 12) -> list[tuple[str, dict]]:
    recent = {"$and": [where, {"timestamp": {"$gte": int(time.time()) - 30 * 86400}}]}
    pairs = await fetch_newest_memories(collection, recent, limit)
    if not pairs:
        pairs = await fetch_newest_memories(collection, where, limit)
    return pairs


async def retrieve_familiarity(
    platform: str,
    chat_id: int | str,
    *,
    person: str | None = None,
    user_id: int | str | None = None,
) -> list[str]:
    """Get a small sample of actual interactions for person or group questions."""
    scope = memory_chat_filter(platform, chat_id)
    name_filter = None
    where = scope
    if user_id is not None:
        where = {"$and": [scope, {"user_id": str(user_id)}]}
    elif person is not None:
        name_filter = memory_name_filter(
            "username", [person], aliases=("display_name_normalized", "first_name_normalized")
        )
        if name_filter is None:
            return []
        where = {"$and": [scope, name_filter]}

    collection = await asyncio.to_thread(_get_memory_collection)
    active_where = where
    check_user_collision = person is not None and user_id is None
    pairs = await _familiarity_samples(collection, active_where)

    if not pairs and name_filter is not None:
        same_platform = {"$and": [{"platform": platform}, name_filter]}
        pairs = await _familiarity_samples(collection, same_platform)
        if pairs:
            active_where = same_platform
        else:
            pairs = await _familiarity_samples(collection, name_filter)
            if pairs:
                active_where = name_filter
                check_user_collision = False
    elif not pairs and user_id is not None:
        same_platform_user = {"$and": [{"platform": platform}, {"user_id": str(user_id)}]}
        pairs = await _familiarity_samples(collection, same_platform_user)

    if not pairs:
        return []
    if check_user_collision:
        matched_id = pairs[0][1].get("user_id")
        if matched_id is not None:
            other = await asyncio.to_thread(
                collection.get,
                where={"$and": [active_where, {"user_id": {"$ne": matched_id}}]},
                limit=1,
                include=[],
            )
            if other["ids"]:
                return [f"More than one participant has the name {person!r}. Ask which one they mean."]
    return [document[:700] for document, _ in pairs[:3]]


async def retrieve_named_group_familiarity(
    platform: str, title: str, user_id: int | str | None = None
) -> list[str]:
    """Recall a named group's exchanges from any chat or platform."""
    _ = user_id
    title_filter = memory_name_filter("chat_title", [title])
    if title_filter is None:
        return []
    group_types = {"chat_type": {"$in": ["GROUP", "SUPERGROUP"]}}
    same_platform = {"$and": [title_filter, {"platform": platform}, group_types]}
    collection = await asyncio.to_thread(_get_memory_collection)
    active_where = same_platform
    pairs = await _familiarity_samples(collection, active_where)
    if not pairs:
        cross_platform = {"$and": [title_filter, group_types]}
        pairs = await _familiarity_samples(collection, cross_platform)
        if pairs:
            active_where = cross_platform
    if not pairs:
        return []
    chat_id = pairs[0][1].get("chat_id")
    if chat_id is None:
        return []
    other = await asyncio.to_thread(
        collection.get, where={"$and": [active_where, {"chat_id": {"$ne": chat_id}}]}, limit=1, include=[]
    )
    if other["ids"]:
        return ["More than one group matches that name. Ask which group they mean."]
    return [document[:700] for document, _ in pairs[:3]]


def _filter_by_relevance(results: dict, max_cosine_distance: float) -> tuple[list, list]:
    """Keep only candidates whose distance passes the relevance gate."""
    if not results.get("documents"):
        return [], []

    documents = results["documents"][0]
    distances = results["distances"][0]
    embeddings = results["embeddings"][0]

    kept_documents = []
    kept_embeddings = []
    for document, distance, embedding in zip(documents, distances, embeddings, strict=False):
        if within_distance(distance, max_cosine_distance):
            kept_documents.append(document)
            kept_embeddings.append(embedding)

    if len(documents) and not kept_documents:
        logger.debug(
            "All %d memory candidates failed the relevance gate (max_distance=%.3f)",
            len(documents),
            max_cosine_distance,
        )
    return kept_documents, kept_embeddings


async def _rank_diverse(query_embedding: list, documents: list, embeddings: list, limit: int) -> list:
    """Re-rank relevant candidates for diversity, off the event loop."""
    if not documents:
        return []
    indices = await select_mmr_indices_async(query_embedding, embeddings, limit)
    return [documents[index] for index in indices]


async def retrieve_memories(query: str, *, platform: str, chat_id: int | str, limit: int = 4):
    """
    Retrieves semantically relevant past interactions.
    If the query contains a time reference (e.g. "2 days ago", "قبل ساعة"),
    results are constrained to that time window via ChromaDB metadata filtering.
    """
    try:
        # E5 requires "query: " prefix for search queries, off-thread
        query_emb_tensor = await get_embedding_service().encode(f"query: {query}")
        query_emb = query_emb_tensor.tolist()

        # Check for time references in the query
        start_epoch, end_epoch = await detect_time_filter(query)

        chat_filter = memory_chat_filter(platform, chat_id)
        where_filter = chat_filter
        has_time_filter = start_epoch is not None and end_epoch is not None
        if has_time_filter:
            where_filter = {
                "$and": [
                    chat_filter,
                    {"timestamp": {"$gte": start_epoch}},
                    {"timestamp": {"$lte": end_epoch}},
                ]
            }
            logger.debug("Time-filtered memory search: %s → %s", start_epoch, end_epoch)

        # Fetch a large pool for MMR deduplication
        results = await asyncio.to_thread(
            _get_memory_collection().query,
            query_embeddings=[query_emb],
            n_results=20,
            where=where_filter,
            include=["documents", "distances", "embeddings"],
        )

        # A time-filtered search has already narrowed candidates by metadata, so
        # relevance can be graded a little more loosely there.
        max_distance = get_settings().retrieval.memory_max_distance * (1.25 if has_time_filter else 1.0)
        filtered_docs, filtered_embs = _filter_by_relevance(results, max_distance)

        final_memories = await _rank_diverse(query_emb, filtered_docs, filtered_embs, limit)

        return [memory[:700] for memory in final_memories]
    except Exception as e:
        logger.error("Failed to retrieve memories: %s", e, exc_info=True)
        return []
