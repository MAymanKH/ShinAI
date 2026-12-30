"""Exercise learned notes through provider dispatch, delivery, and the next chat turn."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletionMessage

from shin_ai.coordination.store import InMemoryCoordinationStore
from shin_ai.core import handler
from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.core.provider_router import call_ai_provider
from shin_ai.core.request_context import InteractionHistory
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.providers import gemini, openai_compatible, tool_loop
from shin_ai.providers.gemini_scheduler import GeminiScheduler
from shin_ai.services.memory_admin import backup
from shin_ai.settings import ProviderSettings
from shin_ai.utils import db
from shin_ai.utils.learned_memory import (
    MAX_WRITES_PER_TURN,
    commit_memory_updates,
    load_learned_memory_context,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def interaction(monkeypatch):
    platform = SimpleNamespace(
        platform_name="telegram",
        coordination_scope="test",
        uses_integer_message_ids=True,
        supports_stickers=False,
        supported_moderation_actions=set(),
        react=AsyncMock(),
    )
    msg = UnifiedMessage(
        "telegram",
        10,
        UnifiedChat(42, None, "PRIVATE"),
        UnifiedUser(42, "old_name", "Alex", False),
        text="Call me Sam",
    )
    history = InteractionHistory("telegram", "42", "test", None)
    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=history))
    monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
    monkeypatch.setattr(handler, "start_typing", AsyncMock())
    monkeypatch.setattr(handler, "stop_typing", AsyncMock())
    monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=["Sure!"]))
    return platform, msg


async def test_name_survives_a_handle_change_and_backup_without_indexing_notes(
    interaction, monkeypatch, memory_archive, tmp_path, override_settings
):
    platform, msg = interaction
    call = {
        "id": "1",
        "type": "function",
        "function": {
            "name": "update_memory",
            "arguments": '{"action":"remember","key":"preferred_name","scope":"user","value":"Sam","importance":"core"}',
        },
    }

    def reply(content, calls=None):
        message = ChatCompletionMessage(role="assistant", content=content, tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    generate = AsyncMock(side_effect=[reply(None, [call]), reply("Sure!"), reply("[SKIP]")])

    async def provider(*, system_prompt, prompt, **kwargs):
        return await tool_loop.run_tool_calling_chat(
            provider_name="test",
            create_completion=generate,
            system_prompt=system_prompt,
            prompt=prompt,
            model="test",
            tool_context=(platform, msg),
        )

    monkeypatch.setattr(handler, "call_ai_provider", provider)
    assert await handler._run_interaction(platform, msg) == ("delivered", None)
    assert memory_archive.status() == {"total": 1, "pending": 1, "vectors": 0}
    copy = tmp_path / "backup.sqlite3"
    backup(memory_archive, copy)
    override_settings(db, "memory", database_path=copy)
    msg.id, msg.text, msg.from_user.username = 11, "See you tomorrow", "new_name"
    assert await handler._run_interaction(platform, msg) == ("skipped", "model_skipped")
    prompt = generate.await_args.kwargs["messages"][1]["content"]
    assert "Sam" in prompt.split("<context>")[1] and "new_name" in prompt


@pytest.mark.parametrize(
    ("answer", "delivered", "reaction", "saved"),
    [
        ("[SKIP]", [], False, False),
        ("Okay", [], False, False),
        ("A---B", ["A"], False, False),
        ("[SKIP]", [], True, True),
    ],
)
async def test_only_successful_delivery_commits_notes(
    interaction, monkeypatch, answer, delivered, reaction, saved
):
    platform, msg = interaction
    call = SimpleNamespace(
        name="update_memory",
        args=dict(action="remember", scope="user", key="name", value="Sam", importance="core"),
    )
    _, note = await gemini._dispatch_gemini_tool(call, interaction)
    assert note
    actions = [note]
    if reaction:
        actions.append({"type": "reaction", "emoji": "👍"})
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=(answer, actions)))
    handler.execute_text_messages.return_value = delivered
    await handler._run_interaction(platform, msg)
    assert ("Sam" in await load_learned_memory_context(msg)) is saved


async def test_broken_archive_does_not_break_delivery(interaction, monkeypatch, memory_archive, caplog):
    def broken_connect():
        raise OSError("private note content")

    monkeypatch.setattr(memory_archive, "connect", broken_connect)
    monkeypatch.setattr(
        handler, "call_ai_provider", AsyncMock(return_value=("Sure!", [{"type": "memory_update"}]))
    )
    assert await handler._run_interaction(*interaction) == ("delivered", None)
    assert "private note content" not in caplog.text


async def test_late_delivery_in_another_group_cannot_restore_a_forgotten_note(interaction):
    platform, msg = interaction
    first = replace(msg, chat=UnifiedChat(-1, "Club", "GROUP"))
    second = replace(msg, chat=UnifiedChat(-2, "Cafe", "GROUP"))

    async def stage(message, value=None):
        args = {"scope": "user", "key": "nickname", "action": "forget"}
        if value:
            args.update(action="remember", value=value)
        _, pending = await dispatch_tool("test", "update_memory", args, (platform, message))
        assert pending
        return [pending]

    delayed = await stage(first, "Sammy")
    await commit_memory_updates(second, await stage(second))
    await commit_memory_updates(first, delayed)
    assert await load_learned_memory_context(second) == ""
    await commit_memory_updates(first, await stage(first, "Sami"))
    assert "Sami" in await load_learned_memory_context(second)


async def test_model_can_correct_a_core_name_without_downgrading_it(interaction):
    platform, msg = interaction

    async def edit(value, **options):
        args = dict(action="remember", scope="user", key="name", value=value, **options)
        return await dispatch_tool("test", "update_memory", args, (platform, msg))

    _, name = await edit("Sam", importance="core")
    await commit_memory_updates(msg, [name])
    reason, rejected = await edit("guess", importance="impression")
    assert rejected is None and "core" in reason
    _, correction = await edit("Sami")
    await commit_memory_updates(msg, [correction])
    assert "[core] name: Sami" in await load_learned_memory_context(msg)


async def test_another_speaker_cannot_cancel_a_chat_note_or_claim_its_key(interaction):
    platform, msg = interaction
    alice = replace(msg, chat=UnifiedChat(-1, "Club", "GROUP"))
    bob = replace(alice, from_user=UnifiedUser(75, "bob", "Bob", False))
    args = dict(scope="chat", key="meetup")
    create = dict(args, action="remember", value="Friday")
    forget = dict(args, action="forget")

    _, pending = await dispatch_tool("test", "update_memory", create, (platform, alice))
    _, cancellation = await dispatch_tool("test", "update_memory", forget, (platform, bob))
    if cancellation:
        await commit_memory_updates(bob, [cancellation])
    await commit_memory_updates(alice, [pending])
    assert "Friday" in await load_learned_memory_context(bob)
    for request in (forget, dict(create, value="Monday")):
        _, rejected = await dispatch_tool("test", "update_memory", request, (platform, bob))
        assert rejected is None


async def test_list_finds_notes_in_the_original_language(interaction):
    platform, msg = interaction
    args = dict(action="remember", scope="user", key="practice", value="Übung im Café")
    _, note = await dispatch_tool("test", "update_memory", args, (platform, msg))
    await commit_memory_updates(msg, [note])
    result, _ = await dispatch_tool(
        "test", "update_memory", {"action": "list", "query": "üBUNG"}, interaction
    )
    assert "practice" in result


async def test_speaker_impressions_cannot_crowd_out_core_chat_memories(interaction):
    platform, msg = interaction
    group = replace(msg, chat=UnifiedChat(-1, "Club", "GROUP"))
    for scope, weight, count in (("user", "impression", 32), ("chat", "core", 3)):
        for start in range(0, count, 8):
            pending = []
            for i in range(start, min(start + 8, count)):
                args = dict(
                    action="remember", scope=scope, importance=weight, key=f"{scope}_{i}", value="x" * 230
                )
                _, note = await dispatch_tool("test", "update_memory", args, (platform, group))
                pending.append(note)
            await commit_memory_updates(group, pending)
    context = await load_learned_memory_context(group)
    listed, _ = await dispatch_tool("test", "update_memory", {"action": "list"}, (platform, group))
    for key in ("chat_0", "chat_1", "chat_2"):
        assert key in context and key in listed


@pytest.mark.parametrize(
    ("newer_action", "expected_fragment"),
    [
        ({"action": "forget", "scope": "user", "key": "nickname"}, ""),
        (
            {"action": "remember", "scope": "user", "key": "nickname", "value": "Sami"},
            "nickname: Sami",
        ),
    ],
)
async def test_stale_group_a_invocation_after_retry_cannot_clobber_group_b_forget_or_correction(
    interaction, monkeypatch, newer_action, expected_fragment
):
    platform, msg = interaction
    group_a = replace(msg, id=101, chat=UnifiedChat(-10, "Group A", "GROUP"))
    group_b = replace(msg, id=102, chat=UnifiedChat(-20, "Group B", "GROUP"))
    monkeypatch.setattr(handler, "check_group_rate_limit_shared", AsyncMock(return_value=True))

    group_a_started = asyncio.Event()
    group_b_committed = asyncio.Event()
    group_a_timestamps: list[int] = []

    async def provider_for(*, msg, system_prompt, prompt, platform=None, **_kwargs):
        if msg.chat.id == group_a.chat.id:

            async def execute(provider, current_msg, *_args, **_kw):
                if provider.name == "primary":
                    group_a_started.set()
                    await group_b_committed.wait()
                    _, staged = await dispatch_tool(
                        provider.name,
                        "update_memory",
                        {"action": "remember", "scope": "user", "key": "nickname", "value": "Attempt1"},
                        (platform, current_msg),
                    )
                    assert staged
                    group_a_timestamps.append(staged["staged_at"])
                    raise RuntimeError("transient provider failure")
                _, staged = await dispatch_tool(
                    provider.name,
                    "update_memory",
                    {"action": "remember", "scope": "user", "key": "nickname", "value": "StaleSammy"},
                    (platform, current_msg),
                )
                assert staged
                group_a_timestamps.append(staged["staged_at"])
                return "Got it!", [staged]

            return await call_ai_provider(
                msg=msg,
                system_prompt=system_prompt,
                prompt=prompt,
                platform=platform,
                provider_chain=[
                    SimpleNamespace(name="primary", type="openai"),
                    SimpleNamespace(name="fallback", type="openai"),
                ],
                executor=execute,
                max_retries=1,
            )

        _, newer = await dispatch_tool("fast", "update_memory", newer_action, (platform, msg))
        assert newer
        return "Done!", [newer]

    monkeypatch.setattr(handler, "call_ai_provider", provider_for)

    task_a = asyncio.create_task(handler._run_interaction(platform, group_a))
    await group_a_started.wait()

    # Group B starts after Group A snapshotted, invokes update_memory, and commits first.
    assert await handler._run_interaction(platform, group_b) == ("delivered", None)
    group_b_committed.set()

    # Group A now invokes remember on both primary and fallback AFTER Group B committed.
    assert await task_a == ("delivered", None)
    assert len(group_a_timestamps) == 2
    assert group_a_timestamps[0] == group_a_timestamps[1]

    context = await load_learned_memory_context(group_b)
    assert "StaleSammy" not in context
    if expected_fragment:
        assert expected_fragment in context
    else:
        assert context == ""


def _openai_memory_call(call_id: str, **args) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "update_memory", "arguments": json.dumps(args)},
    }


def _openai_reply(content: str | None, calls: list[dict] | None = None):
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


async def test_openai_loop_enforces_write_cap_across_same_turn_retries_and_fallback(interaction, monkeypatch):
    platform, msg = interaction

    # 1. Same turn: 8 remembers accepted, 9th forget rejected before ack, list still allowed.
    same_turn_calls = [
        _openai_memory_call(f"r{i}", action="remember", scope="user", key=f"k_{i}", value=f"val {i}")
        for i in range(MAX_WRITES_PER_TURN)
    ] + [
        _openai_memory_call("f9", action="forget", scope="user", key="k_0"),
        _openai_memory_call("l10", action="list", scope="user"),
    ]
    seen_tool_messages: list[dict] = []

    async def complete_same_turn(*, messages, **_kwargs):
        if len(messages) == 2:
            return _openai_reply(None, same_turn_calls)
        seen_tool_messages.extend(m for m in messages if m.get("role") == "tool")
        return _openai_reply("Done")

    answer, actions = await tool_loop.run_tool_calling_chat(
        provider_name="test",
        create_completion=complete_same_turn,
        system_prompt="sys",
        prompt="hi",
        model="m",
        tool_context=(platform, msg),
    )
    assert answer == "Done"
    assert len(actions) == MAX_WRITES_PER_TURN
    results_by_id = {m["tool_call_id"]: json.loads(m["content"]) for m in seen_tool_messages}
    assert all(results_by_id[f"r{i}"]["status"] == "staged" for i in range(MAX_WRITES_PER_TURN))
    assert results_by_id["f9"]["status"] == "rejected"
    assert results_by_id["l10"]["status"] == "ok"

    # 2. Failed mid-turn retry does not leak staged count; completed round 1 + retry round 2 enforces 8.
    conversation = tool_loop.OpenAIConversation()
    round1_calls = [
        _openai_memory_call(f"a{i}", action="remember", scope="user", key=f"a_{i}", value=f"v{i}")
        for i in range(5)
    ]
    round2_calls = [
        _openai_memory_call(f"b{i}", action="remember", scope="user", key=f"b_{i}", value=f"v{i}")
        for i in range(3)
    ] + [_openai_memory_call("b_forget", action="forget", scope="user", key="a_0")]

    attempt = 0
    retry_results: list[dict] = []

    async def complete_with_retry(*, messages, **_kwargs):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return _openai_reply(None, round1_calls)
        if attempt == 2:
            raise TimeoutError("transient")
        if attempt == 3:
            return _openai_reply(None, round2_calls)
        retry_results.extend(m for m in messages if m.get("role") == "tool")
        return _openai_reply("Recovered")

    with pytest.raises(TimeoutError):
        await tool_loop.run_tool_calling_chat(
            provider_name="test",
            create_completion=complete_with_retry,
            system_prompt="sys",
            prompt="hi",
            model="m",
            tool_context=(platform, msg),
            conversation=conversation,
        )
    answer, actions = await tool_loop.run_tool_calling_chat(
        provider_name="test",
        create_completion=complete_with_retry,
        system_prompt="sys",
        prompt="hi",
        model="m",
        tool_context=(platform, msg),
        conversation=conversation,
    )
    assert answer == "Recovered"
    assert len(actions) == MAX_WRITES_PER_TURN
    retry_by_id = {m["tool_call_id"]: json.loads(m["content"]) for m in retry_results}
    assert all(retry_by_id[f"b{i}"]["status"] == "staged" for i in range(3))
    assert retry_by_id["b_forget"]["status"] == "rejected"

    # 3. Failed primary provider after 8 writes does not consume fallback provider's write budget.
    primary = ProviderSettings(name="primary", type="openai", base_url="url", api_key="k", model="m1")
    fallback = ProviderSettings(name="fallback", type="openai", base_url="url", api_key="k", model="m2")
    primary_calls = [
        _openai_memory_call(f"p{i}", action="remember", scope="user", key=f"p_{i}", value=f"v{i}")
        for i in range(MAX_WRITES_PER_TURN)
    ]
    fallback_calls = [
        _openai_memory_call(f"fb{i}", action="remember", scope="user", key=f"fb_{i}", value=f"v{i}")
        for i in range(MAX_WRITES_PER_TURN)
    ]
    primary_turns = 0
    fallback_turns = 0

    async def complete_chain(*, model, **_kwargs):
        nonlocal primary_turns, fallback_turns
        if model == "m1":
            primary_turns += 1
            if primary_turns == 1:
                return _openai_reply(None, primary_calls)
            raise RuntimeError("primary died")
        fallback_turns += 1
        if fallback_turns == 1:
            return _openai_reply(None, fallback_calls)
        return _openai_reply("Fallback ok")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete_chain)))
    monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
    fb_answer, fb_actions = await call_ai_provider(
        msg=msg,
        platform=platform,
        system_prompt="sys",
        prompt="hi",
        provider_chain=[primary, fallback],
        max_retries=1,
    )
    assert fb_answer == "Fallback ok"
    assert len(fb_actions) == MAX_WRITES_PER_TURN
    assert [a["key"] for a in fb_actions] == [f"fb_{i}" for i in range(MAX_WRITES_PER_TURN)]


async def test_gemini_loop_enforces_write_cap_across_same_turn_key_retry_and_model_rotation(
    interaction, monkeypatch
):
    from google.genai import types

    platform, msg = interaction

    def fn_response(calls: list[SimpleNamespace]):
        content = types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=c.name, args=c.args)) for c in calls],
        )
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=content)],
            function_calls=calls,
            usage_metadata=None,
        )

    def text_response(text: str):
        content = types.Content(role="model", parts=[types.Part(text=text)])
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=content)],
            function_calls=None,
            usage_metadata=None,
        )

    # 1. Same turn: 8 remembers + 9th forget + list.
    same_turn_calls = [
        SimpleNamespace(
            name="update_memory",
            args={"action": "remember", "scope": "user", "key": f"g_{i}", "value": f"val {i}"},
        )
        for i in range(MAX_WRITES_PER_TURN)
    ] + [
        SimpleNamespace(name="update_memory", args={"action": "forget", "scope": "user", "key": "g_0"}),
        SimpleNamespace(name="update_memory", args={"action": "list", "scope": "user"}),
    ]
    recorded_results: list[dict] = []

    async def generate_same_turn(*, contents, **_kwargs):
        if len(contents) == 1:
            return fn_response(same_turn_calls)
        for item in contents[2:]:
            for part in getattr(item, "parts", []) or []:
                fr = getattr(part, "function_response", None)
                if fr is not None:
                    recorded_results.append(json.loads(fr.response["result"]))
        return text_response("Gemini done")

    scheduler = GeminiScheduler({"k1": "s1"}, ["m1"], InMemoryCoordinationStore())
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_same_turn)))
    monkeypatch.setattr(gemini, "_get_genai_client", lambda _: client)

    answer, actions = await gemini.gemini_api("sys", "hi", tool_context=(platform, msg), scheduler=scheduler)
    assert answer == "Gemini done"
    assert len(actions) == MAX_WRITES_PER_TURN
    assert [r["status"] for r in recorded_results] == ["staged"] * MAX_WRITES_PER_TURN + ["rejected", "ok"]

    # 2. Model 1 stages 8 writes and fails on round 2 -> rotates to Model 2 with a clean 8-write budget;
    #    Model 2 stages 5 writes, hits 429 on key 1, resumes on key 2, accepts 3 more and rejects 9th.
    m1_calls = [
        SimpleNamespace(
            name="update_memory",
            args={"action": "remember", "scope": "user", "key": f"m1_{i}", "value": f"v{i}"},
        )
        for i in range(MAX_WRITES_PER_TURN)
    ]
    m2_round1 = [
        SimpleNamespace(
            name="update_memory",
            args={"action": "remember", "scope": "user", "key": f"m2_{i}", "value": f"v{i}"},
        )
        for i in range(5)
    ]
    m2_round2 = [
        SimpleNamespace(
            name="update_memory",
            args={"action": "remember", "scope": "user", "key": f"m2_b{i}", "value": f"v{i}"},
        )
        for i in range(3)
    ] + [SimpleNamespace(name="update_memory", args={"action": "forget", "scope": "user", "key": "m2_0"})]
    m2_round2_results: list[dict] = []
    m2_round2_failed_once = False

    def client_for_key(api_key: str):
        async def generate(*, model, contents, **_kwargs):
            nonlocal m2_round2_failed_once
            if model == "m1":
                if len(contents) == 1:
                    return fn_response(m1_calls)
                raise RuntimeError("500 internal error")
            # model == "m2"
            if len(contents) == 1:
                return fn_response(m2_round1)
            if len(contents) == 1 + 1 + 5:
                if not m2_round2_failed_once:
                    m2_round2_failed_once = True
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")
                return fn_response(m2_round2)
            for item in contents[-4:]:
                for part in getattr(item, "parts", []) or []:
                    fr = getattr(part, "function_response", None)
                    if fr is not None:
                        m2_round2_results.append(json.loads(fr.response["result"]))
            return text_response(f"Model 2 via {api_key}")

        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))

    scheduler2 = GeminiScheduler({"k1": "s1", "k2": "s2"}, ["m1", "m2"], InMemoryCoordinationStore())
    monkeypatch.setattr(gemini, "_get_genai_client", client_for_key)

    answer2, actions2 = await gemini.gemini_api(
        "sys", "hi", tool_context=(platform, msg), scheduler=scheduler2
    )
    assert answer2.startswith("Model 2 via ")
    assert len(actions2) == MAX_WRITES_PER_TURN
    assert all(a["key"].startswith("m2_") for a in actions2)
    assert [r["status"] for r in m2_round2_results] == ["staged", "staged", "staged", "rejected"]


@pytest.mark.parametrize(
    "leaked_reply",
    [
        'update_memory(action="remember", scope="user", key="name", value="Sam")',
        'update_memory(action="remember", scope="user", key="name", value="Sam --- [SKIP] [REPLY_TO:99]',
        '```python\nupdate_memory(key="name", value="Sam")\n```',
        '```\n[update_memory key="name" value="Sam"]\n```',
    ],
)
async def test_literal_or_incomplete_memory_call_falls_back_in_handler_and_never_leaks(
    interaction, monkeypatch, leaked_reply
):
    platform, msg = interaction
    sent: list[list] = []

    async def capture_send(*, messages, **_kwargs):
        sent.append(list(messages))
        return [text for text, _ in messages]

    monkeypatch.setattr(handler, "execute_text_messages", capture_send)

    async def routed_provider(*, msg, system_prompt, prompt, platform=None, **_kwargs):
        async def execute(provider, *_args, **_kw):
            if provider.name == "primary":
                return leaked_reply, []
            return "Sure, Sam!", []

        return await call_ai_provider(
            msg=msg,
            system_prompt=system_prompt,
            prompt=prompt,
            platform=platform,
            provider_chain=[
                SimpleNamespace(name="primary", type="openai"),
                SimpleNamespace(name="fallback", type="openai"),
            ],
            executor=execute,
            max_retries=1,
        )

    monkeypatch.setattr(handler, "call_ai_provider", routed_provider)
    assert await handler._run_interaction(platform, msg) == ("delivered", None)
    assert sent == [[("Sure, Sam!", None)]]


async def test_empty_text_reaction_with_staged_note_succeeds_through_router_and_commits(
    interaction, monkeypatch
):
    platform, msg = interaction

    async def routed_provider(*, msg, system_prompt, prompt, platform=None, **_kwargs):
        async def execute(_provider, current_msg, *_args, **_kw):
            _, staged = await dispatch_tool(
                "primary",
                "update_memory",
                {"action": "remember", "scope": "user", "key": "name", "value": "Sam"},
                (platform, current_msg),
            )
            assert staged
            return "", [{"type": "reaction", "emoji": "👍"}, staged]

        return await call_ai_provider(
            msg=msg,
            system_prompt=system_prompt,
            prompt=prompt,
            platform=platform,
            provider_chain=[SimpleNamespace(name="primary", type="openai")],
            executor=execute,
            max_retries=1,
        )

    monkeypatch.setattr(handler, "call_ai_provider", routed_provider)
    assert await handler._run_interaction(platform, msg) == ("delivered", None)
    platform.react.assert_awaited_once_with(msg.chat.id, msg.id, "👍")
    assert "name: Sam" in await load_learned_memory_context(msg)
