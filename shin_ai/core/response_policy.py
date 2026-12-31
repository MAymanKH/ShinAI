"""Pure parsing and filtering rules for model responses and trivial inputs."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from shin_ai.platforms.models import UnifiedMessage

ResponseMessage = tuple[str, str | None]


@dataclass(frozen=True, slots=True)
class ResponseDecision:
    skip_token_found: bool
    messages: tuple[ResponseMessage, ...]
    filtered_meta_messages: int = 0
    stripped_leaked_tags: int = 0

    @property
    def skips_all_text(self) -> bool:
        return self.skip_token_found and not self.messages


_REPLY_TO_TAG_PATTERN = re.compile(
    r"^\s*(?:\*\*|`)*\s*(?:"
    r"\[\s*REPLY\s*(?:[_-]\s*|\s+)?TO\s*[:=]\s*([^\[\]]{0,256})\]"
    r"|\[\s*REPLY\s*_\s*TO\s+(#?[A-Za-z0-9_-]{1,128})\s*\]"
    r"|\[?\s*REPLY\s*_\s*TO\s*[:=]\s*(#?[A-Za-z0-9_-]+)\]?"
    r")(?:\s*,)?(?:\*\*|`)*\s*[:.\-]*[ \t]*\n?",
    re.IGNORECASE,
)
_LINE_START_REPLY_TO_SPLIT = re.compile(
    r"\n+(?=[ \t]*(?:\*\*|`)*\s*\[\s*REPLY(?:"
    r"\s*(?:[_-]\s*|\s+)?TO\s*[:=]"
    r"|\s*_\s*TO\s+#?[A-Za-z0-9_-]{1,128}\s*\]"
    r"))",
    re.IGNORECASE,
)
_INLINE_REPLY_TO_TAG_PATTERN = re.compile(
    r"(?:\*\*|`)*(?:"
    r"\[\s*REPLY\s*(?:[_-]\s*|\s+)?TO\s*[:=]\s*([^\[\]]{0,256})\]"
    r"|\[\s*REPLY\s*_\s*TO\s+(#?[A-Za-z0-9_-]{1,128})\s*\]"
    r")(?:\*\*|`)*",
    re.IGNORECASE,
)
_BRACKETED_SKIP_AFTER = re.compile(
    r"(?:\*\*|`)*\[\s*SKIP\s*\](?:\*\*|`)*,?[.,!?\s]*$",
    re.IGNORECASE,
)
_BRACKETED_SKIP_BEFORE = re.compile(
    r"^[.,!?\s]*(?:\*\*|`)*\[\s*SKIP\s*\](?:\*\*|`)*,?",
    re.IGNORECASE,
)
_INLINE_BRACKETED_SKIP = re.compile(
    r"(?:\*\*|`)*\[\s*SKIP\s*\](?:\*\*|`)*",
    re.IGNORECASE,
)
_BARE_SKIP = re.compile(r"^[.,!?\s]*SKIP[.,!?\s]*$", re.IGNORECASE)
_MEMORY_CALL_NAME = r"(?:(?:functions|tools|tool|default_api)\.)?update_memory"
# Remove complete or incomplete update_memory calls before parsing reply separators or tags.
_DIRECT_MEMORY_CALL = (
    rf"(?<!\w){_MEMORY_CALL_NAME}(?:\*\*|`)*\s*(?::\s*\{{|[\(\{{])"
    rf"|\[\s*{_MEMORY_CALL_NAME}\s*\][ \t]*(?::[ \t]*\{{|[\(\{{])"
    rf"|\[\s*{_MEMORY_CALL_NAME}\b"
)
_LEAKED_MEMORY_CALL_START = re.compile(
    rf"(?:\*\*|`)*(?:{_DIRECT_MEMORY_CALL}"
    r"|(?P<json>\{\s*[\"']|\[\s*[\{\[])"
    r")",
    re.IGNORECASE,
)
_JSON_MEMORY_CALL_MARKER = re.compile(
    rf"{_DIRECT_MEMORY_CALL}|"
    r"[{,]\s*(?:"
    rf"[\"'](?:name|tool(?:_name)?|function)[\"']\s*:\s*[\"']{_MEMORY_CALL_NAME}(?:[\"']|\r?\n|$)"
    rf"|[\"']{_MEMORY_CALL_NAME}[\"']\s*:\s*\{{"
    r")",
    re.IGNORECASE,
)
_TRAILING_WRAPPER = re.compile(r"(?:\*\*|`)*")
_LEAKED_ACTION_TAG_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Legacy action:<kind>:<arg> text syntax (must run before unbracketed sticker/file_id patterns).
    re.compile(
        r"(?<![A-Za-z0-9_])action\s*:\s*(?:sticker|react(?:ion)?|kick|ban|unban|mute|unmute|add|pin|unpin|rename)\s*[:=]\s*[^\s\]`]+",
        re.IGNORECASE,
    ),
    # Raw function-call syntax for side-effect action tools.
    re.compile(
        r"(?:\*\*|`)*(?<![A-Za-z0-9_])(?:send_sticker|send_reaction|moderate_user|pin_group_message|unpin_group_message|rename_group)\s*\([^()\n]{0,300}\)(?:\*\*|`)*",
        re.IGNORECASE,
    ),
    # Bracketed sticker / send_sticker / Sent Sticker tags, including wrapped IDs.
    re.compile(
        r"(?:\*\*|`)*\[\s*(?:(?:send_)?sticker|sent\s+sticker)\s*(?:[:=]|\s+|\()[^\[\]]{1,512}\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
    # Unclosed or unbracketed sticker tags carrying a Telegram file_id or .webp filename.
    re.compile(
        r"(?:\*\*|`)*\[?\s*(?:send_)?sticker\s*(?:[:=]\s*|\s+)(?:CAAC[A-Za-z0-9_-]{20,}|[A-Za-z0-9_.-]+\.webp)\]?(?:\*\*|`)*",
        re.IGNORECASE,
    ),
    # Bare Telegram sticker file_id leaked verbatim in text.
    re.compile(r"(?<![A-Za-z0-9_-])CAACAg[A-Za-z0-9_-]{30,}(?![A-Za-z0-9_-])"),
    # Bracketed reaction / send_reaction / Reacted tags.
    re.compile(
        r"(?:\*\*|`)*\[\s*(?:(?:send_)?react(?:ion)?|reacted)\s*[:=][^\[\]]{1,128}\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\*\*|`)*\[\s*send_reaction\b[^\[\]]{0,256}\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\*\*|`)*\[\s*react(?:ion)?\s+(?:#?[A-Za-z0-9_-]+\s+)?[^\w\s\[\]][^\[\]]{0,64}\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
    # Bracketed moderation, group action, and internal status markers.
    re.compile(
        r"(?:\*\*|`)*\[\s*(?:moderate_user|pin_group_message|unpin_group_message|rename_group)\b[^\[\]]{0,256}\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\*\*|`)*\[\s*(?:group\s+action|action)\s*[:=][^\[\]]{1,256}\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\*\*|`)*\[\s*action\s+queued\s*\](?:\*\*|`)*",
        re.IGNORECASE,
    ),
)
# Exclude indexing expressions and Markdown link labels. IDs may wrap mid-token.
_TRANSCRIPT_MARKER = re.compile(
    r"(?<![\w\\])(?:\*\*)?\[\s*(?:respect|you|u\s*:\s*[\w@.+:-](?:\s*[\w@.+:-]){0,79})\s*\]"
    r"(?!\(|\[(?!\s*(?:respect|you|u\s*:)))"
    r"(?:[ \t]*[:：])?(?:\*\*(?!\w))?(?:[ \t]*[:：])?",
    re.IGNORECASE,
)
_TRANSCRIPT_TOKEN = re.compile(
    r"(?P<ticks>`{1,2})(?P<code>[^`\n]+)(?P=ticks)(?:[ \t]*[:：])?|" + _TRANSCRIPT_MARKER.pattern,
    re.IGNORECASE,
)
_CLOSING_PUNCTUATION = frozenset(".,!?;:،؛)]}")
_FENCED_CODE_BLOCK_PATTERN = re.compile(r"(```[\s\S]*?```)")
_FENCE_OPEN_PATTERN = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)$")
# Any token that parse_model_response(..., has_actions=False) could strip without setting skip_token_found.
_MAY_STRIP_TO_EMPTY = re.compile(
    r"---|update_memory|reply|\[\s*(?:respect|you|u\s*:)|sticker|react|action|moderate_user|pin_group_message|rename_group|CAACAg",
    re.IGNORECASE,
)
_BACKTICKED_MENTION_PATTERN = re.compile(
    r"(?<!`)(`{1,2})[ \t]*("
    r"<@!?u?:?\d{5,25}>"
    r"|@(?:u:)?\+?\d{5,20}(?:@(?:s\.whatsapp\.net|lid))?"
    r"|@[A-Za-z0-9_]{3,64}"
    r"|@[^\s@`.,!?;:()\[\]{}\"'«»<>/\\=+*#~^|]{2,64}"
    r")[ \t]*\1(?!`)",
    re.IGNORECASE,
)
_TRIVIAL_LAUGH_PATTERN = re.compile(
    r"^[هح\s]+$"
    r"|^h[ha]+$"
    r"|^lo+l+$"
    r"|^lma+o+$"
    r"|^x+d+$"
    r"|^😂+$|^🤣+$|^😭+$"
    r"|^ك+$",
    re.IGNORECASE,
)
_ACTION_META_COMMENTARY_PATTERN = re.compile(
    r"^\s*\(?("
    r"no\s+(further|additional)\s+(action|response|message|reply)"
    r"|sticker\s+(was|has been)\s+sent"
    r"|reaction\s+(was|has been)\s+(sent|added|applied)"
    r"|already\s+(sent|reacted|responded)"
    r"|nothing\s+(else|more)\s+(to|needed)"
    r"|action\s+(completed|done|taken)"
    r"|that'?s?\s+(all|it)\b"
    r")\b",
    re.IGNORECASE,
)


def is_platform_action(action: dict) -> bool:
    return action.get("type") != "memory_update"


def has_provider_reply(answer: str | None, pending_actions: Sequence[dict]) -> bool:
    """Return True when the provider gave visible text, an intentional skip, or a platform action."""
    if not isinstance(answer, str):
        return False
    if any(is_platform_action(action) for action in pending_actions):
        return True
    if not answer.strip():
        return False
    if _MAY_STRIP_TO_EMPTY.search(answer) is None:
        return True
    decision = parse_model_response(answer, has_actions=False)
    return bool(decision.messages) or decision.skip_token_found


def parse_model_response(answer: str, *, has_actions: bool) -> ResponseDecision:
    """Remove control syntax and return only user-visible response messages."""
    answer, stripped_leaked_tags = _strip_leaked_memory_calls(answer or "")
    skip_found, remaining = extract_skip_token(answer)
    raw_messages = split_reply_messages(remaining)

    messages: list[ResponseMessage] = []
    for text, target in raw_messages:
        clean_text, stripped = _strip_leaked_action_tags(text)
        stripped_leaked_tags += stripped
        if clean_text:
            clean_text = unwrap_backticked_mentions(clean_text)
            messages.append((clean_text, target))

    filtered_count = 0
    if has_actions and messages:
        visible_messages = tuple(
            message for message in messages if not _ACTION_META_COMMENTARY_PATTERN.search(message[0])
        )
        filtered_count = len(messages) - len(visible_messages)
        messages = list(visible_messages)

    return ResponseDecision(skip_found, tuple(messages), filtered_count, stripped_leaked_tags)


def filter_already_replied_targets(
    messages: Sequence[ResponseMessage],
    *,
    already_replied_ids: set[str] | frozenset[str],
    trigger_msg_id: int | str | None = None,
) -> tuple[tuple[ResponseMessage, ...], int]:
    """Drop explicit `[REPLY_TO:<id>]` segments targeting messages the bot already replied to.

    Untagged follow-up parts inherit the preceding message's target, so when a
    blocked `[REPLY_TO:<id>]` starts a segment, its untagged continuation parts
    are dropped with it until an allowed explicit `[REPLY_TO:...]` begins a new
    segment. The current triggering message is never blocked here.
    """
    if not messages or not already_replied_ids:
        return tuple(messages), 0

    trigger_key = str(trigger_msg_id) if trigger_msg_id is not None else None
    blocked = {str(mid) for mid in already_replied_ids if mid is not None and str(mid) != trigger_key}
    if not blocked:
        return tuple(messages), 0

    kept: list[ResponseMessage] = []
    dropped = 0
    dropping_segment = False
    for text, target in messages:
        if target is not None:
            if str(target) in blocked:
                dropping_segment = True
                dropped += 1
                continue
            dropping_segment = False
            kept.append((text, target))
        elif dropping_segment:
            dropped += 1
        else:
            kept.append((text, None))
    return tuple(kept), dropped


def extract_skip_token(answer: str) -> tuple[bool, str]:
    """Strip standalone or leaked `[SKIP]` control tokens."""
    text = (answer or "").strip()
    if not text:
        return False, ""

    found = False
    while True:
        match = _BRACKETED_SKIP_AFTER.search(text)
        if match:
            found = True
            text = text[: match.start()].strip()
            continue
        match = _BRACKETED_SKIP_BEFORE.match(text)
        if match:
            found = True
            text = text[match.end() :].strip()
            continue
        break

    stripped, inline_count = _strip_pattern(text, _INLINE_BRACKETED_SKIP)
    if inline_count:
        found = True
        text = stripped

    if not found:
        bare_skip = _BARE_SKIP.fullmatch(text) is not None
        return bare_skip, "" if bare_skip else text

    if not text or all(character in "-–—`[].,!? \n" for character in text):
        return True, ""
    return True, text


def split_reply_messages(answer: str) -> list[ResponseMessage]:
    """Split multi-message output and extract optional reply targets."""
    messages: list[ResponseMessage] = []
    for raw_part in (answer or "").split("---"):
        raw_part = raw_part.strip()
        if not raw_part:
            continue
        for part in _LINE_START_REPLY_TO_SPLIT.split(raw_part):
            part = part.strip()
            if not part:
                continue
            target, clean_text = _parse_reply_to_tag(part)
            if clean_text:
                messages.append((clean_text, target))
    return messages


def _normalize_reply_target_token(raw: str | None) -> str | None:
    target = "".join((raw or "").split())
    if target.startswith("#"):
        target = target[1:]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", target):
        return None
    return target


def _parse_reply_to_tag(text: str) -> tuple[str | None, str]:
    remaining = text or ""
    target: str | None = None
    while True:
        match = _REPLY_TO_TAG_PATTERN.match(remaining)
        if not match:
            break
        # Consume the entire bracketed tag before validating a line-wrapped ID.
        parsed_target = _normalize_reply_target_token(match.group(1) or match.group(2) or match.group(3))
        if parsed_target is not None:
            target = parsed_target
        remaining = remaining[match.end() :].strip()

    if not remaining:
        return target, ""

    def _on_inline_match(match: re.Match[str]) -> None:
        nonlocal target
        parsed_target = _normalize_reply_target_token(match.group(1) or match.group(2))
        if target is None and parsed_target is not None:
            target = parsed_target

    cleaned, _ = _strip_pattern(remaining, _INLINE_REPLY_TO_TAG_PATTERN, on_match=_on_inline_match)
    return target, cleaned


def unwrap_backticked_mentions(text: str) -> str:
    """Remove inline code backticks wrapping bare mentions while leaving fenced code blocks intact."""
    if not text or "`" not in text or "@" not in text:
        return text
    segments = _FENCED_CODE_BLOCK_PATTERN.split(text)
    for index in range(0, len(segments), 2):
        segments[index] = _BACKTICKED_MENTION_PATTERN.sub(r"\2", segments[index])
    return "".join(segments)


def _strip_leaked_action_tags(text: str) -> tuple[str, int]:
    cleaned, total_stripped = _strip_transcript_markers(text)
    for pattern in _LEAKED_ACTION_TAG_PATTERNS:
        cleaned, stripped = _strip_pattern(cleaned, pattern)
        total_stripped += stripped
        if not cleaned:
            break
    return cleaned, total_stripped


def _strip_transcript_markers(text: str) -> tuple[str, int]:
    if "[" not in text or not _TRANSCRIPT_MARKER.search(text):
        return text, 0

    spans: list[tuple[int, int]] = []

    def scan_prose(start: int, end: int) -> None:
        for match in _TRANSCRIPT_TOKEN.finditer(text, start, end):
            if match["code"] is None or not _TRANSCRIPT_MARKER.sub("", match["code"]).strip():
                spans.append(match.span())

    cursor = 0
    for start, body_start, body_end, end in _find_fenced_blocks(text):
        scan_prose(cursor, start)
        # Keep literal brackets in examples, but discard a fence containing only metadata.
        body = text[body_start:body_end]
        if body.strip() and not _TRANSCRIPT_MARKER.sub("", body).strip():
            spans.append((start, end))
        cursor = end
    scan_prose(cursor, len(text))
    cleaned, count = _strip_spans(text, spans)
    if count and not cleaned.strip(" \t\r\n.:：،"):
        return "", count
    return cleaned, count


def _find_leaked_memory_call_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    length = len(text)
    while match := _LEAKED_MEMORY_CALL_START.search(text, cursor):
        start, idx = match.span()
        json_start = match.start("json")
        if json_start != -1:
            open_idx = json_start
            scan_start = idx = open_idx + 1
        elif text[idx - 1] in "({":
            open_idx = idx - 1
            scan_start = idx
        else:
            open_idx = text.index("[", start, idx)
            scan_start = idx
        open_ch = text[open_idx]
        close_ch = {"(": ")", "{": "}", "[": "]"}[open_ch]
        depth = 1
        quote: str | None = None
        while idx < length and depth > 0:
            ch = text[idx]
            if quote is not None:
                if ch == "\\":
                    idx += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch == '"' or (ch == "'" and (idx == scan_start or not text[idx - 1].isalnum())):
                quote = ch
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
            idx += 1
        if json_start != -1 and _JSON_MEMORY_CALL_MARKER.search(text, open_idx, idx) is None:
            cursor = idx
            continue
        if depth == 0:
            trailing = _TRAILING_WRAPPER.match(text, idx)
            end = trailing.end() if trailing else idx
        else:
            # Strip truncated or unclosed calls through the end so note text and control tags never leak.
            end = length
        spans.append((start, end))
        cursor = end
    return spans


def _strip_leaked_memory_calls(text: str) -> tuple[str, int]:
    if not text or "update_memory" not in text.lower():
        return text, 0
    return _strip_spans(text, _find_leaked_memory_call_spans(text))


def _strip_pattern(
    text: str,
    pattern: re.Pattern[str],
    *,
    on_match: Callable[[re.Match[str]], None] | None = None,
) -> tuple[str, int]:
    matches = list(pattern.finditer(text))
    if not matches:
        return text, 0
    if on_match is not None:
        for match in matches:
            on_match(match)
    return _strip_spans(text, [match.span() for match in matches])


def _find_fenced_blocks(text: str) -> list[tuple[int, int, int, int]]:
    """Return (block_start, content_start, content_end, block_end) for Markdown fenced code blocks."""
    blocks: list[tuple[int, int, int, int]] = []
    open_block: tuple[int, int, str, int] | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        line_start = offset
        offset += len(line)
        line_body = line.rstrip("\r\n")
        if open_block is None:
            match = _FENCE_OPEN_PATTERN.match(line_body)
            if match:
                marker, info = match.group(1), match.group(2)
                if marker[0] == "`" and "`" in info:
                    continue
                open_block = (line_start, offset, marker[0], len(marker))
            continue
        stripped = line_body.strip(" \t")
        block_start, content_start, fence_char, fence_len = open_block
        if len(stripped) >= fence_len and set(stripped) == {fence_char}:
            blocks.append((block_start, content_start, line_start, line_start + len(line_body)))
            open_block = None
    if open_block is not None:
        block_start, content_start, _, _ = open_block
        blocks.append((block_start, content_start, len(text), len(text)))
    return blocks


def _expand_emptied_fences(text: str, spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Include enclosing Markdown fences when stripping spans leaves a fenced block empty."""
    if "```" not in text and "~~~" not in text:
        return list(spans)
    blocks = _find_fenced_blocks(text)
    if not blocks:
        return list(spans)

    expanded = list(spans)
    for block_start, content_start, content_end, block_end in blocks:
        overlapping = [(start, end) for start, end in spans if start < content_end and end > content_start]
        if not overlapping:
            continue
        pos = content_start
        has_other_content = False
        for start, end in overlapping:
            if start > pos and text[pos:start].strip():
                has_other_content = True
                break
            if end > pos:
                pos = min(end, content_end)
        if not has_other_content and pos < content_end and text[pos:content_end].strip():
            has_other_content = True
        if not has_other_content:
            expanded.append((block_start, block_end))

    expanded.sort()
    merged: list[tuple[int, int]] = []
    for start, end in expanded:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _strip_spans(text: str, spans: Sequence[tuple[int, int]]) -> tuple[str, int]:
    if not spans:
        return text, 0

    # Only normalize the seam left by a removed token. Reformatting the entire
    # reply here would also change indentation, string literals and blank lines.
    parts: list[str] = []
    cursor = 0
    groups: list[tuple[int, int]] = []
    for start, end in _expand_emptied_fences(text, spans):
        if groups and not text[groups[-1][1] : start].strip(" \t"):
            groups[-1] = (groups[-1][0], end)
        else:
            groups.append((start, end))

    for start, end in groups:
        before = text[cursor:start]
        left = before.rstrip(" \t")
        if left:
            parts.append(left)
        cursor = end
        while cursor < len(text) and text[cursor] in " \t":
            cursor += 1
        prev = parts[-1][-1] if parts else ""
        following = text[cursor : cursor + 1]
        if not prev or prev == "\n":
            if text.startswith("\r\n", cursor):
                cursor += 2
            elif following == "\n":
                cursor += 1
            elif indent := before[len(left) :]:
                parts.append(indent)
        elif following and not following.isspace() and following not in _CLOSING_PUNCTUATION:
            parts.append(" ")

    parts.append(text[cursor:])
    return "".join(parts).strip(), len(spans)


def is_trivial_message(msg: UnifiedMessage) -> bool:
    """Return whether an input is too low-content to justify model work."""
    text = (msg.text or msg.caption or "").strip()
    if msg.sticker and not text:
        return True
    if not text:
        return False

    if all(
        unicodedata.category(character).startswith(("So", "Sk", "Sm"))
        or unicodedata.category(character) == "Zs"
        or character in "\ufe0f\u200d"
        for character in text
    ):
        return True

    cleaned = re.sub(r"[\s.,!?]+", "", text)
    return bool(cleaned and _TRIVIAL_LAUGH_PATTERN.fullmatch(cleaned))
