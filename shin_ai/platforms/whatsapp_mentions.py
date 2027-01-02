"""WhatsApp participant identity resolution and incoming/outgoing mention formatting."""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

from shin_ai.core.response_policy import unwrap_backticked_mentions
from shin_ai.platforms.models import UnifiedUser
from shin_ai.platforms.whatsapp_helpers import extract_local_user_id, normalize_jid_identity

# Matches @+201234567890, @201234567890, @u:201234567890, @201234567890@s.whatsapp.net, @45776516415716@lid,
# or @DisplayName (without matching inside emails like foo@example.com or foo@123456.com).
_NUMERIC_MENTION_RE = re.compile(
    r"(?<![\w.])@(?:u:)?\+?(\d{5,20})(?:@(s\.whatsapp\.net|lid))?(?![\w.])",
    re.IGNORECASE,
)
_NAME_MENTION_RE = re.compile(r"(?<![\w.])@([^\s@`.,!?;:()\[\]{}\"'«»]+)")


def _is_digits_only(value: str | None) -> bool:
    return bool(value and value.strip().lstrip("+").isdigit())


def _canonical_jid(pn_jid: str | None, lid_jid: str | None, routing_jid: str | None) -> str:
    return pn_jid or lid_jid or routing_jid or ""


@dataclass(slots=True)
class WhatsAppContact:
    pn_jid: str | None = None
    lid_jid: str | None = None
    routing_jid: str | None = None
    display_name: str | None = None
    is_self: bool = False

    @property
    def canonical_id(self) -> str:
        return _canonical_jid(self.pn_jid, self.lid_jid, self.routing_jid)

    @property
    def username(self) -> str | None:
        local = extract_local_user_id(self.canonical_id)
        return local or None

    @property
    def best_name(self) -> str:
        if self.display_name:
            return self.display_name
        return self.username or self.canonical_id or "unknown"

    def merge(
        self,
        *,
        pn_jid: str | None = None,
        lid_jid: str | None = None,
        routing_jid: str | None = None,
        display_name: str | None = None,
        is_self: bool = False,
    ) -> None:
        if pn_jid:
            self.pn_jid = pn_jid
        if lid_jid:
            self.lid_jid = lid_jid
        if routing_jid:
            self.routing_jid = routing_jid
        if display_name:
            clean = display_name.strip()
            # Never replace a human pushname with a bare numeric fallback.
            if clean and (not _is_digits_only(clean) or not self.display_name):
                self.display_name = clean
        if is_self:
            self.is_self = True

    def outgoing_jid(self, *, group_mode: str | None = None) -> str:
        """Select the JID WhatsApp expects in contextInfo.mentionedJID for this chat."""
        if self.routing_jid:
            return self.routing_jid
        if group_mode == "lid" and self.lid_jid:
            return self.lid_jid
        if group_mode == "pn" and self.pn_jid:
            return self.pn_jid
        return self.pn_jid or self.lid_jid or ""

    def to_unified_user(self, *, fallback_jid: str = "") -> UnifiedUser:
        cid = self.canonical_id or normalize_jid_identity(fallback_jid) or fallback_jid
        local = extract_local_user_id(cid)
        return UnifiedUser(
            id=cid,
            username=local or None,
            first_name=self.display_name or local or cid or "unknown",
            is_self=self.is_self,
        )


def _classify_jids(*raw_jids: str | None) -> tuple[str | None, str | None, list[str]]:
    pn_jid: str | None = None
    lid_jid: str | None = None
    normalized: list[str] = []
    for raw in raw_jids:
        if not raw:
            continue
        jid = normalize_jid_identity(raw)
        if not jid:
            continue
        normalized.append(jid)
        if jid.endswith("@s.whatsapp.net") and pn_jid is None:
            pn_jid = jid
        elif jid.endswith("@lid") and lid_jid is None:
            lid_jid = jid
    return pn_jid, lid_jid, normalized


def _alias_keys(jid: str | None) -> set[str]:
    if not jid:
        return set()
    norm = normalize_jid_identity(jid)
    if not norm:
        return set()
    keys = {norm}
    local = extract_local_user_id(norm)
    if local:
        keys.add(local)
    return keys


class WhatsAppParticipantDirectory:
    """Bounded in-memory index mapping WhatsApp LID, phone JID, routing JID, and display name."""

    def __init__(self, *, max_chats: int = 256, max_global_contacts: int = 2_048) -> None:
        self._lock = RLock()
        self._max_chats = max_chats
        self._max_global_contacts = max_global_contacts
        self._chat_aliases: OrderedDict[str, dict[str, WhatsAppContact]] = OrderedDict()
        self._chat_modes: OrderedDict[str, str] = OrderedDict()
        self._indexed_groups: OrderedDict[str, bool] = OrderedDict()
        self._global_aliases: OrderedDict[str, WhatsAppContact] = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._chat_aliases.clear()
            self._chat_modes.clear()
            self._indexed_groups.clear()
            self._global_aliases.clear()

    def mark_group_indexed(self, chat_id: str) -> None:
        key = normalize_jid_identity(chat_id) or str(chat_id)
        with self._lock:
            self._indexed_groups[key] = True
            self._indexed_groups.move_to_end(key)
            while len(self._indexed_groups) > self._max_chats:
                self._indexed_groups.popitem(last=False)

    def is_group_indexed(self, chat_id: str) -> bool:
        key = normalize_jid_identity(chat_id) or str(chat_id)
        with self._lock:
            return key in self._indexed_groups

    def set_chat_mode(self, chat_id: str, mode: str) -> None:
        if mode not in {"lid", "pn"}:
            return
        key = normalize_jid_identity(chat_id) or str(chat_id)
        with self._lock:
            self._chat_modes[key] = mode
            self._chat_modes.move_to_end(key)
            while len(self._chat_modes) > self._max_chats:
                self._chat_modes.popitem(last=False)

    def get_chat_mode(self, chat_id: str) -> str | None:
        key = normalize_jid_identity(chat_id) or str(chat_id)
        with self._lock:
            return self._chat_modes.get(key)

    def record(
        self,
        *,
        chat_id: str | None = None,
        routing_jid: str | None = None,
        pn_jid: str | None = None,
        lid_jid: str | None = None,
        alt_jid: str | None = None,
        display_name: str | None = None,
        is_self: bool = False,
    ) -> WhatsAppContact | None:
        detected_pn, detected_lid, all_jids = _classify_jids(pn_jid, lid_jid, routing_jid, alt_jid)
        norm_routing = normalize_jid_identity(routing_jid) if routing_jid else None
        if not all_jids:
            return None

        aliases: set[str] = set()
        for jid in all_jids:
            aliases.update(_alias_keys(jid))

        chat_key = (normalize_jid_identity(chat_id) or str(chat_id)) if chat_id else None

        with self._lock:
            if chat_key and norm_routing:
                if norm_routing.endswith("@lid"):
                    self._chat_modes[chat_key] = "lid"
                    self._chat_modes.move_to_end(chat_key)
                elif norm_routing.endswith("@s.whatsapp.net"):
                    self._chat_modes.setdefault(chat_key, "pn")

            # Global contact (keeps PN <-> LID <-> display_name unified across chats).
            existing_globals: list[WhatsAppContact] = []
            seen_global_ids: set[int] = set()
            for alias in aliases:
                candidate = self._global_aliases.get(alias)
                if candidate is not None and id(candidate) not in seen_global_ids:
                    seen_global_ids.add(id(candidate))
                    existing_globals.append(candidate)
            global_contact = existing_globals[0] if existing_globals else WhatsAppContact()
            merged_global_aliases = set(aliases)
            for other in existing_globals[1:]:
                global_contact.merge(
                    pn_jid=other.pn_jid,
                    lid_jid=other.lid_jid,
                    display_name=other.display_name,
                    is_self=other.is_self,
                )
                merged_global_aliases |= _alias_keys(other.pn_jid) | _alias_keys(other.lid_jid)
            global_contact.merge(
                pn_jid=detected_pn,
                lid_jid=detected_lid,
                display_name=display_name,
                is_self=is_self,
            )
            for alias in (
                merged_global_aliases
                | _alias_keys(global_contact.pn_jid)
                | _alias_keys(global_contact.lid_jid)
            ):
                self._global_aliases[alias] = global_contact
                self._global_aliases.move_to_end(alias)
            while len(self._global_aliases) > self._max_global_contacts:
                self._global_aliases.popitem(last=False)

            if not chat_key:
                return global_contact

            chat_map = self._chat_aliases.get(chat_key)
            if chat_map is None:
                chat_map = {}
                self._chat_aliases[chat_key] = chat_map
            self._chat_aliases.move_to_end(chat_key)
            while len(self._chat_aliases) > self._max_chats:
                self._chat_aliases.popitem(last=False)

            existing_chats: list[WhatsAppContact] = []
            seen_chat_ids: set[int] = set()
            for alias in aliases:
                candidate = chat_map.get(alias)
                if candidate is not None and id(candidate) not in seen_chat_ids:
                    seen_chat_ids.add(id(candidate))
                    existing_chats.append(candidate)
            if existing_chats:
                chat_contact = existing_chats[0]
                for other in existing_chats[1:]:
                    chat_contact.merge(
                        pn_jid=other.pn_jid,
                        lid_jid=other.lid_jid,
                        routing_jid=other.routing_jid,
                        display_name=other.display_name,
                        is_self=other.is_self,
                    )
            else:
                chat_contact = WhatsAppContact(
                    pn_jid=global_contact.pn_jid,
                    lid_jid=global_contact.lid_jid,
                    display_name=global_contact.display_name,
                    is_self=global_contact.is_self,
                )
            chat_contact.merge(
                pn_jid=detected_pn or global_contact.pn_jid,
                lid_jid=detected_lid or global_contact.lid_jid,
                routing_jid=norm_routing,
                display_name=display_name or global_contact.display_name,
                is_self=is_self or global_contact.is_self,
            )
            # Propagate any newly learned display_name or PN/LID back to global.
            global_contact.merge(
                pn_jid=chat_contact.pn_jid,
                lid_jid=chat_contact.lid_jid,
                display_name=chat_contact.display_name,
                is_self=chat_contact.is_self,
            )
            all_chat_aliases = (
                aliases
                | _alias_keys(chat_contact.pn_jid)
                | _alias_keys(chat_contact.lid_jid)
                | _alias_keys(chat_contact.routing_jid)
            )
            for alias in all_chat_aliases:
                chat_map[alias] = chat_contact
            return chat_contact

    def lookup(self, identifier: str, *, chat_id: str | None = None) -> WhatsAppContact | None:
        raw = (identifier or "").strip().lstrip("@").lstrip("+")
        if not raw:
            return None
        candidates = _alias_keys(raw) | {raw.lower()}
        chat_key = (normalize_jid_identity(chat_id) or str(chat_id)) if chat_id else None

        with self._lock:
            if chat_key and chat_key in self._chat_aliases:
                chat_map = self._chat_aliases[chat_key]
                for key in candidates:
                    if key in chat_map:
                        return chat_map[key]
            for key in candidates:
                if key in self._global_aliases:
                    return self._global_aliases[key]
        return None

    def lookup_by_name(self, name: str, *, chat_id: str) -> WhatsAppContact | None:
        """Resolve an @DisplayName mention ONLY if it uniquely matches one participant in this chat."""
        target = " ".join(name.strip().lstrip("@").casefold().split())
        if not target:
            return None
        chat_key = normalize_jid_identity(chat_id) or str(chat_id)
        with self._lock:
            chat_map = self._chat_aliases.get(chat_key)
            if not chat_map:
                return None
            seen_ids: set[int] = set()
            matches: list[WhatsAppContact] = []
            for contact in chat_map.values():
                obj_id = id(contact)
                if obj_id in seen_ids:
                    continue
                seen_ids.add(obj_id)
                if not contact.display_name:
                    continue
                full_norm = " ".join(contact.display_name.casefold().split())
                first_norm = full_norm.split()[0] if full_norm else ""
                if target in {full_norm, first_norm}:
                    matches.append(contact)
            if len(matches) == 1:
                return matches[0]
        return None


def contains_bot_text_mention(text: str, bot_tokens: set[str]) -> bool:
    """Boundary-aware check for @<bot_token> in message text."""
    if not text or not bot_tokens:
        return False
    lowered = text.lower()
    for token in bot_tokens:
        clean = token.strip().lstrip("@").lstrip("+").lower()
        if not clean:
            continue
        prefix = r"@\+?" if clean.isdigit() else r"@"
        if re.search(rf"(?<![\w.]){prefix}{re.escape(clean)}(?![\w.])", lowered):
            return True
    return False


def replace_mention_token(text: str, raw_local: str, canonical_local: str) -> str:
    """Replace @<raw_local> with @<canonical_local> at token boundaries only."""
    if not text or not raw_local or not canonical_local or raw_local == canonical_local:
        return text
    pattern = re.compile(rf"(?<![\w.])@{re.escape(raw_local)}(?![\w.])", re.IGNORECASE)
    return pattern.sub(f"@{canonical_local}", text)


def prepare_outgoing_mentions(
    text: str,
    *,
    chat_id: str,
    directory: WhatsAppParticipantDirectory,
) -> tuple[str, list[str]]:
    """Rewrite outgoing @mentions to WhatsApp's expected @<local> format and collect mentionedJID."""
    if not text or "@" not in text:
        return text, []

    text = unwrap_backticked_mentions(text)
    group_mode = directory.get_chat_mode(chat_id)
    mentioned_jids: list[str] = []

    def _replace_numeric(match: re.Match[str]) -> str:
        digits = match.group(1)
        explicit_server = (match.group(2) or "").lower()
        lookup_key = f"{digits}@{explicit_server}" if explicit_server else digits

        contact = directory.lookup(lookup_key, chat_id=chat_id) or directory.lookup(digits, chat_id=chat_id)
        if contact is not None:
            target_jid = contact.outgoing_jid(group_mode=group_mode)
            if target_jid:
                mentioned_jids.append(target_jid)
                local = extract_local_user_id(target_jid) or digits
                return f"@{local}"

        server = explicit_server or "s.whatsapp.net"
        target_jid = f"{digits}@{server}"
        mentioned_jids.append(target_jid)
        return f"@{digits}"

    updated = _NUMERIC_MENTION_RE.sub(_replace_numeric, text)

    def _replace_name(match: re.Match[str]) -> str:
        token = match.group(1)
        if _is_digits_only(token):
            return match.group(0)
        contact = directory.lookup_by_name(token, chat_id=chat_id)
        if contact is None:
            return match.group(0)
        target_jid = contact.outgoing_jid(group_mode=group_mode)
        if not target_jid:
            return match.group(0)
        mentioned_jids.append(target_jid)
        local = extract_local_user_id(target_jid)
        return f"@{local}" if local else match.group(0)

    updated = _NAME_MENTION_RE.sub(_replace_name, updated)
    return updated, list(dict.fromkeys(mentioned_jids))
