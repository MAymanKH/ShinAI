"""
Social Context Service

Manages semantic retrieval of member information for contextual responses.
"""

import asyncio
import re
import unicodedata

from shin_ai.core.response_policy import _TRIVIAL_LAUGH_PATTERN
from shin_ai.data.loader import MEMBERS
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.services.embeddings import encode_embedding, get_embedding_service
from shin_ai.settings import get_settings
from shin_ai.utils.db import collection_count, get_chroma_client
from shin_ai.utils.logger_config import logger
from shin_ai.utils.similarity import within_distance

_MENTION_OR_BOT_TOKEN = re.compile(
    r"<@!?\d+>|<@&\d+>|<#\d+>|@\S+|يالبوتة?|يا\s*بوت",
    re.IGNORECASE,
)
_TRIVIAL_SOCIAL_FILLERS = frozenset(
    {
        "ok",
        "okay",
        "k",
        "kk",
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "nah",
        "hi",
        "hey",
        "hello",
        "yo",
        "sup",
        "thx",
        "thanks",
        "ty",
        "bye",
        "hmm",
        "hm",
        "uh",
        "um",
        "اه",
        "آه",
        "ايوه",
        "أيوة",
        "ايوا",
        "لا",
        "لأ",
        "تمام",
        "ماشي",
        "اوك",
        "اوكي",
        "شكرا",
        "شكراً",
        "يسلمو",
        "هلا",
        "الو",
        "ألو",
    }
)


def _should_run_social_semantic_lookup(semantic_text: str) -> bool:
    """Skip semantic member search on empty, mention-only, or trivial filler inputs."""
    stripped = " ".join(_MENTION_OR_BOT_TOKEN.sub(" ", semantic_text or "").split())
    if not stripped:
        return False
    word_chars = "".join(ch for ch in stripped if unicodedata.category(ch)[0] in ("L", "N"))
    if len(word_chars) < 3:
        return False
    if _TRIVIAL_LAUGH_PATTERN.fullmatch(word_chars):
        return False
    normalized_phrase = stripped.strip(".,!?؟،…~-_ ").casefold()
    if normalized_phrase in _TRIVIAL_SOCIAL_FILLERS:
        return False
    return True


# --- SEMANTIC SOCIAL CONTEXT SETUP ---
# Lazy-initialized to avoid import-time side effects
_social_collection = None


def _get_social_collection():
    """Return the social context collection, creating it on first use."""
    global _social_collection
    if _social_collection is None:
        _social_collection = get_chroma_client().get_or_create_collection("social_context_members")
    return _social_collection


def _username_field_for_platform(platform: str) -> str:
    """Returns the member dict key holding the username for a given platform."""
    if platform == "discord":
        return "discord_username"
    if platform == "whatsapp":
        return "whatsapp_username"
    return "telegram_username"


def resolve_username_to_key(username: str, platform: str = "") -> str | None:
    """
    Resolve a platform username to a MEMBERS dict key.

    If platform is provided, check the platform-specific username field first.
    Falls back to checking both fields and the names list.
    """
    clean = username.lower().strip().lstrip("@")

    # 1. Platform-specific field (prioritised)
    if platform:
        field = _username_field_for_platform(platform)
        for key, data in MEMBERS.items():
            if data.get(field, "").lower() == clean:
                return key

    # 2. Check both platform fields
    for key, data in MEMBERS.items():
        if data.get("telegram_username", "").lower() == clean:
            return key
        if data.get("discord_username", "").lower() == clean:
            return key
        if data.get("whatsapp_username", "").lower() == clean:
            return key

    # 3. Fallback: names list and dict key
    for key, data in MEMBERS.items():
        if clean in [n.lower().lstrip("@") for n in data.get("names", [])]:
            return key
        if key.lower() == clean:
            return key

    return None


def get_platform_username_for_member(member_key: str, platform: str) -> str | None:
    """Given a member key, return the username they use on the specified platform."""
    data = MEMBERS.get(member_key)
    if not data:
        return None
    field = _username_field_for_platform(platform)
    username = data.get(field, "")
    return username if username else None


async def index_social_context() -> None:
    """Indexes members into ChromaDB for semantic retrieval.

    Upserts current members and removes stale IDs without recreating a shared
    collection while another bot instance may be using it.
    """
    global _social_collection

    ids = []
    documents = []
    metadatas = []

    for key, data in MEMBERS.items():
        # Create a rich text representation for semantic matching
        # blending keywords, role, names, usernames, and backstory
        keywords = " ".join(data.get("trigger_keywords", []))
        names = " ".join(data.get("names", []))
        tg_user = data.get("telegram_username", "")
        dc_user = data.get("discord_username", "")
        wa_user = data.get("whatsapp_username", "")

        # We index the 'meaning' of the person relative to the bot
        text = f"{names} {tg_user} {dc_user} {wa_user} {data['preferred_name']} {data['role']} {keywords} {data.get('backstory', '')}"

        ids.append(key)
        documents.append(text)
        metadatas.append({"preferred_name": data["preferred_name"]})

    # Upsert (update or insert)
    if ids:
        # E5 requires "passage: " prefix for stored documents
        prefixed_documents = [f"passage: {doc}" for doc in documents]
        keywords_embeddings = (
            await encode_embedding(get_embedding_service(), prefixed_documents, background=True)
        ).tolist()
        collection = _get_social_collection()
        existing = await asyncio.to_thread(collection.get, include=["metadatas"])
        stale_ids = list(set(existing.get("ids") or []) - set(ids))
        if stale_ids:
            await asyncio.to_thread(collection.delete, ids=stale_ids)
        await asyncio.to_thread(
            collection.upsert,
            ids=ids,
            embeddings=keywords_embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Indexed %s members for social context.", len(ids))


async def get_social_context(msg: UnifiedMessage, reply_chain_text: str = "") -> str:
    """
    Analyzes the message and reply chain to decide which members' lore to inject.
    Returns a string containing the relevant social context.
    """
    platform = msg.platform

    active_keys = set()
    sender_key = None
    target_key = None

    # 1. Add the Sender & Identify (platform-aware)
    if msg.from_user:
        if msg.from_user.username:
            resolved = resolve_username_to_key(msg.from_user.username, platform)
            if resolved:
                active_keys.add(resolved)
                sender_key = resolved

        # Fallback Name Check if username didn't match
        if not sender_key and msg.from_user.first_name:
            fname = msg.from_user.first_name.lower().strip()
            if listbox := [k for k, v in MEMBERS.items() if fname in [n.lower() for n in v["names"]]]:
                active_keys.add(listbox[0])
                sender_key = listbox[0]

    # 2. Add the Reply Target (if any) & Identify (platform-aware)
    if msg.reply_to_message and msg.reply_to_message.from_user:
        if msg.reply_to_message.from_user.username:
            resolved = resolve_username_to_key(msg.reply_to_message.from_user.username, platform)
            if resolved:
                active_keys.add(resolved)
                target_key = resolved

        if not target_key and msg.reply_to_message.from_user.first_name:
            fname = msg.reply_to_message.from_user.first_name.lower().strip()
            if listbox := [k for k, v in MEMBERS.items() if fname in [n.lower() for n in v["names"]]]:
                active_keys.add(listbox[0])
                target_key = listbox[0]

    # 2b. Resolve explicit mention entities (including WhatsApp LID/phone mentions)
    for entity in msg.entities + msg.caption_entities:
        if entity.type not in {"MENTION", "TEXT_MENTION"} or entity.user is None or entity.user.is_self:
            continue
        if entity.user.username:
            resolved = resolve_username_to_key(entity.user.username, platform)
            if resolved:
                active_keys.add(resolved)
                continue
        if entity.user.first_name:
            resolved = resolve_username_to_key(entity.user.first_name, platform)
            if resolved:
                active_keys.add(resolved)

    if not MEMBERS:
        return ""

    # 3. Scan text for mentions (Exact Match)
    base_text = (msg.text or msg.caption or "").strip()
    reply_clean = (reply_chain_text or "").strip()
    combined_text = f"{base_text} {reply_clean}".strip() if reply_clean else base_text

    # Check all names/aliases for explicit mentions
    lowered_combined = combined_text.lower()
    for key, data in MEMBERS.items():
        if key in active_keys:
            continue
        for name in data["names"]:
            if re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", lowered_combined):
                active_keys.add(key)
                break

    # 4. Semantic Search (The Smart Trigger)
    normalized_query = " ".join(combined_text.split())
    if len(active_keys) < len(MEMBERS) and _should_run_social_semantic_lookup(normalized_query):
        try:
            async with asyncio.timeout(get_settings().runtime.context_lookup_timeout_seconds):
                collection = await asyncio.to_thread(_get_social_collection)
                count = await collection_count(collection)
                if count is None or count > 0:
                    # We query using the message content to find conceptually related members
                    # e.g. "Who is your creator?" -> matches "creator" in MaymanKH's doc
                    # E5 requires "query: " prefix
                    query_emb = await get_embedding_service().encode(f"query: {normalized_query}")
                    query_vector = query_emb.tolist() if hasattr(query_emb, "tolist") else query_emb

                    # We fetch up to 2 most relevant members
                    n_results = min(2, count) if count is not None else 2
                    results = await asyncio.to_thread(
                        collection.query,
                        query_embeddings=[query_vector],
                        n_results=n_results,
                        include=["distances"],
                    )

                    if results.get("ids"):
                        ids = results["ids"][0]
                        dists = results["distances"][0]

                        for i, member_id in enumerate(ids):
                            if within_distance(dists[i], get_settings().retrieval.social_max_distance):
                                active_keys.add(member_id)

        except TimeoutError:
            logger.warning(
                "Skipping slow social search, keeping exact matches",
                extra={"event_name": "context.lookup_timeout", "event_fields": {"stage": "social"}},
            )
        except Exception as e:
            logger.error("Semantic context search failed: %s", e)

    if not active_keys:
        return ""

    # Build the output string
    context_lines = ["SOCIAL CONTEXT (RELEVANT MEMBERS PRESENT):"]
    for key in sorted(active_keys):
        if key not in MEMBERS:
            continue
        member = MEMBERS[key]

        # Add aliases to context so the bot knows who is who
        aliases = [n for n in member["names"] if n.lower() not in member["preferred_name"].lower()]
        aliases_str = f" (aka: {', '.join(aliases)})" if aliases else ""

        line = f"- {member['preferred_name']}{aliases_str}: {member['role']}"
        if member.get("location"):
            line += f". Location: {member['location']}"
        if member.get("backstory"):
            line += f". Backstory: {member['backstory']}"
        context_lines.append(line)

    # Explicit Identification Section
    context_lines.append("\nCURRENT INTERACTION IDENTITIES (STRICT MAPPING):")
    if sender_key and sender_key in MEMBERS:
        s_mem = MEMBERS[sender_key]
        context_lines.append(
            f"The triggering sender ({msg.from_user.first_name} / @{msg.from_user.username or 'NoUser'}) is {s_mem['preferred_name']}."
        )

    if target_key and target_key in MEMBERS:
        t_mem = MEMBERS[target_key]
        if msg.reply_to_message:
            context_lines.append(
                f"THE USER BEING REPLIED TO ({msg.reply_to_message.from_user.first_name}) IS: {t_mem['preferred_name']}."
            )

    context_lines.append("\nSTRICT RULES FOR CONTEXT:")
    context_lines.append(
        "1. NAMING: You MUST address the members above using ONLY their 'preferred_name' (e.g. use '{preferred_name}' instead of @username)."
    )
    context_lines.append(
        "2. BACKSTORY & LOCATION: The 'Backstory' and 'Location' fields are HIDDEN KNOWLEDGE. DO NOT mention them unless the conversation TOPIC explicitly requires it (e.g. asking 'where are you from?' or 'what do you study?'). If we are just joking around, DO NOT bring up their university or history. Keep it natural."
    )

    return "\n".join(context_lines)
