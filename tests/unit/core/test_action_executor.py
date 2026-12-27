import asyncio

from shin_ai.core.action_executor import (
    _resolve_mod_target,
    execute_pending_actions,
    execute_text_messages,
    save_interaction_memory,
)
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser


def run(coro):
    return asyncio.run(coro)


def _message() -> UnifiedMessage:
    return UnifiedMessage(
        platform="telegram",
        id=10,
        chat=UnifiedChat(id=20, title="Test", type="GROUP"),
        from_user=UnifiedUser(id=30, username="user", first_name="User", is_self=False),
        text="hello",
    )


class _Platform:
    platform_name = "telegram"
    supports_stickers = True

    def __init__(self, *, fail_reaction: bool = False) -> None:
        self.fail_reaction = fail_reaction

    async def react(self, _chat_id, _message_id, _emoji) -> None:
        if self.fail_reaction:
            raise RuntimeError("reaction failed")


def test_action_result_contains_only_completed_actions() -> None:
    async def scenario() -> None:
        action = {"type": "reaction", "emoji": "👍"}
        succeeded = await execute_pending_actions(_Platform(), _message(), [action], 10)
        failed = await execute_pending_actions(
            _Platform(fail_reaction=True),
            _message(),
            [action],
            10,
        )

        assert succeeded.completed_actions == [action]
        assert failed.completed_actions == []

    run(scenario())


def test_interaction_memory_combines_text_and_actions_once() -> None:
    async def scenario() -> None:
        saved: list[dict] = []

        async def save(**kwargs) -> None:
            saved.append(kwargs)

        await save_interaction_memory(
            platform="telegram",
            msg=_message(),
            messages=["sent text"],
            completed_actions=[{"type": "reaction", "emoji": "👍"}],
            original_prompt="hello",
            reply_text="",
            memory_saver=save,
            trigger="mention",
        )

        assert len(saved) == 1
        assert saved[0]["response"] == "sent text [Reacted: 👍]"
        assert saved[0]["trigger"] == "mention"
        assert saved[0]["deliveries"] == "reaction,text"

    run(scenario())


def test_interaction_memory_skips_when_nothing_was_delivered() -> None:
    async def scenario() -> None:
        calls = 0

        async def save(**_kwargs) -> None:
            nonlocal calls
            calls += 1

        await save_interaction_memory(
            platform="telegram",
            msg=_message(),
            messages=[],
            completed_actions=[],
            original_prompt="hello",
            reply_text="",
            memory_saver=save,
        )
        assert calls == 0

    run(scenario())


def test_unicode_superscript_message_ids_never_raise_value_error() -> None:
    class _StrictIntPlatform:
        platform_name = "telegram"
        supports_stickers = True
        sticker_id_prefix = ""
        uses_integer_message_ids = True
        prefers_native_reply = False
        coordination_scope = "telegram:test"

        async def react(self, _chat_id, message_id, _emoji) -> None:
            int(message_id)

        async def send_sticker(self, _chat_id, _sticker_id, reply_to_id) -> int:
            assert reply_to_id is None
            return 0

        async def send_message_with_target(self, _chat_id, _text, reply_to_id) -> tuple[int, None]:
            assert reply_to_id is None
            return 0, None

    async def scenario() -> None:
        platform = _StrictIntPlatform()
        msg = _message()
        result = await execute_pending_actions(
            platform,
            msg,
            [
                {"type": "reaction", "emoji": "👍", "message_id": "²"},
                {"type": "sticker", "sticker_id": "stk1", "reply_to_message_id": "²"},
            ],
            10,
        )
        assert result.completed_actions == []
        sent = await execute_text_messages(platform, msg, [("hi", "²")], 10)
        assert sent == []

    run(scenario())


def test_resolve_mod_target_rejects_cross_topic_and_mismatched_id_message() -> None:
    topic_a = UnifiedChat(-1001, "Forum", "SUPERGROUP", thread_id=10)
    topic_b = UnifiedChat(-1001, "Forum", "SUPERGROUP", thread_id=20)
    requester = UnifiedUser(10, "admin", "Admin", False)
    victim_b = UnifiedUser(20, "victim_b", "VictimB", False)
    trigger = UnifiedMessage("telegram", 50, topic_a, requester, text="kick")

    cross_topic_msg = UnifiedMessage("telegram", 40, topic_b, victim_b, text="in topic B")
    wrong_id_msg = UnifiedMessage("telegram", 99, topic_a, victim_b, text="wrong id")

    class _ModPlatform:
        platform_name = "telegram"

        def __init__(self, returned: UnifiedMessage) -> None:
            self.returned = returned

        async def get_message(self, _chat_id, _message_id) -> UnifiedMessage:
            return self.returned

    async def scenario() -> None:
        for bad_msg in (cross_topic_msg, wrong_id_msg):
            resolved = await _resolve_mod_target(_ModPlatform(bad_msg), trigger, None, "40")
            assert resolved is requester

    run(scenario())
