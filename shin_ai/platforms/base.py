import hashlib
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, Awaitable, Sequence
from typing import Any, Literal

from shin_ai.platforms.models import UnifiedMedia, UnifiedMessage, UnifiedUser

HistoryRecoveryMode = Literal[
    "authoritative_live",
    "merge_live_and_persisted",
    "persisted_with_local_sync",
    "persisted_only",
]


class HistoryLookupError(RuntimeError):
    """Raised when a platform history fetch fails transiently and may be retried."""


async def collect_media_bytes(chunks: AsyncIterable[bytes], max_bytes: int) -> bytes:
    """Stop reading once a chunk would put the attachment over its byte limit."""
    data = bytearray()
    async for chunk in chunks:
        if len(data) + len(chunk) > max_bytes:
            return b""
        data.extend(chunk)
    return bytes(data)


class PlatformAdapter(ABC):
    """Abstract base class for all platform adapters."""

    @property
    @abstractmethod
    def platform_name(self) -> str:
        """Name of the platform (e.g. 'telegram', 'discord')."""
        pass

    @property
    @abstractmethod
    def supports_stickers(self) -> bool:
        """Whether the platform supports sending native stickers by ID."""
        pass

    @property
    def supports_member_restrictions(self) -> bool:
        """Whether the platform supports per-user mute/unmute operations."""
        return True

    @property
    def supported_moderation_actions(self) -> frozenset[str]:
        """Moderation actions this adapter implements with correct semantics.

        An action left out here is never offered to the model, so it cannot be
        told an action succeeded that the adapter would drop or fail.
        """
        return frozenset({"kick", "ban", "unban", "mute", "unmute", "add"})

    @property
    def supported_group_actions(self) -> frozenset[str]:
        """Names of group management tools supported by the adapter."""
        return frozenset()

    async def set_message_pinned(self, chat_id: int | str, message_id: int | str, *, pinned: bool) -> None:
        """Pin or unpin a message in this chat. Raise on failure."""
        raise NotImplementedError

    async def set_chat_title(self, chat_id: int | str, title: str) -> None:
        """Set the title of this group or channel. Raise on failure."""
        raise NotImplementedError

    @property
    def uses_integer_message_ids(self) -> bool:
        """Whether message ids are numeric and must be coerced to int.

        Telegram and Discord number their messages; WhatsApp uses opaque
        string stanza ids that must be passed through untouched.
        """
        return True

    @property
    def sticker_id_prefix(self) -> str:
        """Prefix the adapter expects on sticker identifiers, if any."""
        return ""

    @property
    def prefers_native_reply(self) -> bool:
        """Whether an untagged first reply should use reply_to_message().

        WhatsApp quotes correctly only when replying through the native event
        it just ingested, rather than by looking the id up in a cache.
        """
        return False

    @property
    def history_recovery_mode(self) -> HistoryRecoveryMode:
        """How cold-start recovery reconciles live platform history and persisted SQLite context."""
        return "merge_live_and_persisted"

    @property
    def coordination_scope(self) -> str:
        """Stable, non-secret identity used to coordinate duplicate events.

        Credential-backed adapters should override this with a credential or
        account fingerprint. The platform-only fallback keeps custom adapters
        compatible and is appropriate for one bot account.
        """
        return self.platform_name

    @staticmethod
    def credential_fingerprint(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

    @abstractmethod
    def to_unified_message(self, native_message: Any) -> UnifiedMessage | Awaitable[UnifiedMessage]:
        """Translate a platform-native message into the unified model.

        WhatsApp must query group metadata to build a chat title, so its
        implementation is a coroutine; callers await the result when the
        adapter returns one.
        """

    @abstractmethod
    async def get_bot_user(self) -> UnifiedUser:
        """Returns the bot's user object."""
        pass

    @abstractmethod
    async def start(self) -> None:
        """Starts the platform client."""
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Stops the platform client and cleans up resources."""
        pass

    @abstractmethod
    async def send_message(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        """Sends a text message and returns its ID."""
        pass

    async def send_message_with_target(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> tuple[int | str, int | str | None]:
        """Return the sent ID and the reply target used for outgoing history."""
        sent_id = await self.send_message(chat_id, text, reply_to_message_id)
        return sent_id, reply_to_message_id

    async def send_thread_message(
        self, chat_id: int | str, thread_id: int | str, text: str, reply_to_message_id: int | str | None
    ) -> int | str:
        """Send in a topic on adapters that populate UnifiedChat.thread_id."""
        raise NotImplementedError(f"{self.platform_name} does not support topic routing")

    async def reply_to_message(self, message: UnifiedMessage, text: str) -> int | str:
        """Replies using the platform-native trigger message when available."""
        return await self.send_message(message.chat.id, text, message.id)

    @abstractmethod
    async def send_sticker(
        self, chat_id: int | str, sticker_id: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        """Sends a sticker and returns its message ID. If unsupported natively, should handle degradation."""
        pass

    @abstractmethod
    async def react(self, chat_id: int | str, message_id: int | str, reaction: str) -> None:
        """Reacts to a message."""
        pass

    @abstractmethod
    async def send_chat_action(self, chat_id: int | str, action: str) -> None:
        """Sends a chat action (e.g., 'typing', 'cancel')."""
        pass

    @abstractmethod
    async def download_media(self, media: UnifiedMedia, *, max_bytes: int) -> bytes:
        """Download media into memory. Return empty bytes if it exceeds max_bytes."""
        pass

    async def get_recent_messages_before(
        self, message: UnifiedMessage, *, limit: int = 30
    ) -> list[UnifiedMessage]:
        """Return recent messages preceding `message` in chronological order when supported."""
        _ = (message, limit)
        return []

    async def get_recent_media_before(self, message: UnifiedMessage) -> list[UnifiedMessage]:
        """Return recent media metadata the platform can fetch for this chat."""
        return []

    @abstractmethod
    async def get_message(self, chat_id: int | str, message_id: int | str) -> UnifiedMessage | None:
        """Fetches a specific message."""
        pass

    @abstractmethod
    async def get_user_by_username(self, username: str) -> UnifiedUser | None:
        """Resolves a username to a UnifiedUser."""
        pass

    @abstractmethod
    async def get_chat_member_status(self, chat_id: int | str, user_id: int | str) -> str:
        """Gets member status (e.g. 'ADMINISTRATOR', 'MEMBER', 'OWNER'). Returns 'Unknown' if unavailable."""
        pass

    async def get_chat_member_statuses(
        self, chat_id: int | str, user_ids: Sequence[int | str]
    ) -> dict[str, str]:
        """Resolve member statuses for multiple users in one chat; adapters may batch."""
        statuses: dict[str, str] = {}
        for user_id in user_ids:
            key = str(user_id)
            if key not in statuses:
                statuses[key] = await self.get_chat_member_status(chat_id, user_id)
        return statuses

    @abstractmethod
    async def ban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        """Bans a user from the chat."""
        pass

    @abstractmethod
    async def kick_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        """Kicks a user from the chat (they can rejoin)."""
        pass

    @abstractmethod
    async def unban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        """Unbans a user."""
        pass

    @abstractmethod
    async def restrict_chat_member(
        self, chat_id: int | str, user_id: int | str, can_send_messages: bool
    ) -> None:
        """Mutes or unmutes a user."""
        pass

    @abstractmethod
    async def create_chat_invite_link(self, chat_id: int | str) -> str:
        """Creates an invite link for the chat."""
        pass
