from shin_ai.core.response_policy import (
    has_provider_reply,
    is_trivial_message,
    parse_model_response,
    split_reply_messages,
)
from shin_ai.platforms.models import (
    UnifiedChat,
    UnifiedMedia,
    UnifiedMessage,
    UnifiedUser,
)


def _message(text: str | None = None, *, sticker: bool = False) -> UnifiedMessage:
    return UnifiedMessage(
        platform="telegram",
        id=1,
        chat=UnifiedChat(id=2, title="Test", type="GROUP"),
        from_user=UnifiedUser(id=3, username="user", first_name="User", is_self=False),
        text=text,
        sticker=UnifiedMedia(type="STICKER", id="sticker") if sticker else None,
    )


def test_respect_marker_is_private_even_in_multipart_replies() -> None:
    decision = parse_model_response(
        "[REPLY_TO:42] ده تماتم أبو مراتي---[respect] يا باشمهندس", has_actions=True
    )
    assert decision.messages == (("ده تماتم أبو مراتي", "42"), ("يا باشمهندس", None))
    assert decision.stripped_leaked_tags == 1
    assert not has_provider_reply("**[ RESPECT ]**", [])
    assert parse_model_response("I respect [Sam]", has_actions=False).messages == (("I respect [Sam]", None),)


def test_speaker_markers_are_not_delivered_as_mentions() -> None:
    decision = parse_model_response("[u:10] هو اللي عملها---[YOU] عارف", has_actions=False)
    assert decision.messages == (("هو اللي عملها", None), ("عارف", None))
    assert not has_provider_reply("[u:123456@lid]", [])
    assert not has_provider_reply("[YOU]", [])
    assert has_provider_reply("<@123456>", [])


def test_transcript_prefixes_and_wrapped_ids_do_not_count_as_replies() -> None:
    for prefix in (
        "[YOU] [u:42]:",
        "[YOU]:",
        "**[YOU] [u:42]:**",
        "`[YOU] [u:42]:`",
        "[u:unknown]",
        "[u:self]",
        "[u:1234\n5678@lid]",
        "[u: -100 234 567]",
        "**[YOU]** ``[u:12 34]``:",
        "[respect] [u:1234@lid]：",
    ):
        assert not has_provider_reply(prefix, []), prefix
        assert not has_provider_reply(prefix, [{"type": "memory_update"}]), prefix
        assert parse_model_response(prefix, has_actions=False).messages == (), prefix
        decision = parse_model_response(f"[REPLY_TO:10] {prefix} أهلا", has_actions=False)
        assert decision.messages == (("أهلا", "10"),), prefix
    assert has_provider_reply("[YOU]:", [{"type": "reaction"}])
    assert not has_provider_reply("```\n[YOU] [u:42]:\n```", [])
    assert not has_provider_reply("[u:unknown].", [])
    assert parse_model_response("first [YOU] [u:42]:\nsecond", has_actions=False).messages == (
        ("first\nsecond", None),
    )


def test_speaker_filter_preserves_code_links_and_unrelated_whitespace() -> None:
    code = '```python\nif enabled:\n    print(scores[you], items[u:10], "[YOU]")\n```'
    for text in (
        code,
        '~~~python\nnames = [you]\nif names:\n    print("[respect]")\n~~~',
        "return scores[you] + items[u:10]",
        "Use `names = [you]` or `items[u:10]`",
        "Use `[you] = [1]` and `[respect] = values`",
        "See [you][reference] and [respect][docs]",
        "See [You](https://example.com) and [respect](https://example.org)",
        "one  two\n\n\n    three",
    ):
        assert parse_model_response(text, has_actions=False).messages == ((text, None),)
        decision = parse_model_response(f"[respect]\n{text}", has_actions=False)
        assert decision.messages == ((text, None),), text
        assert decision.stripped_leaked_tags == 1
    decision = parse_model_response(f"first [YOU] part\n{code}\n[respect] hello", has_actions=False)
    assert decision.messages == ((f"first part\n{code}\nhello", None),)
    assert decision.stripped_leaked_tags == 2


def test_pure_skip_variants_never_become_visible_text() -> None:
    for answer in ("[SKIP]", "[skip].", "`[skip]`.", "SKIP"):
        decision = parse_model_response(answer, has_actions=False)
        assert decision.skip_token_found is True
        assert decision.skips_all_text is True
        assert decision.messages == ()


def test_skip_token_with_real_text_preserves_the_text() -> None:
    leading = parse_model_response("[SKIP] Still send this", has_actions=True)
    trailing = parse_model_response("Still send this [SKIP]", has_actions=True)

    assert leading.messages == (("Still send this", None),)
    assert trailing.messages == (("Still send this", None),)
    assert not leading.skips_all_text
    assert not trailing.skips_all_text


def test_natural_use_of_skip_is_not_treated_as_a_control_token() -> None:
    decision = parse_model_response("Please don't skip", has_actions=False)

    assert decision.skip_token_found is False
    assert decision.messages == (("Please don't skip", None),)


def test_action_meta_commentary_is_filtered_without_dropping_real_text() -> None:
    decision = parse_model_response(
        "(No further action needed as the sticker was sent).---Hope you like it",
        has_actions=True,
    )

    assert decision.messages == (("Hope you like it", None),)
    assert decision.filtered_meta_messages == 1


def test_meta_commentary_is_not_filtered_without_an_action() -> None:
    decision = parse_model_response(
        "No further action needed",
        has_actions=False,
    )

    assert decision.messages == (("No further action needed", None),)
    assert decision.filtered_meta_messages == 0


def test_reply_targets_are_parsed_per_message() -> None:
    assert split_reply_messages("[REPLY_TO:123] First---[reply_to:ABC_9] Second---Third") == [
        ("First", "123"),
        ("Second", "ABC_9"),
        ("Third", None),
    ]


def test_trivial_input_detection_handles_stickers_laughter_and_emoji() -> None:
    assert is_trivial_message(_message(sticker=True))
    assert is_trivial_message(_message("هههههه"))
    assert is_trivial_message(_message("😂😂"))
    assert not is_trivial_message(_message("😂 that was good"))
    assert not is_trivial_message(_message("Can you help?"))


def test_split_whatsapp_id_is_one_control_tag():
    for separator in (" ", "\n", "\t"):
        tag = f"[REPLY_TO:AC123456789ABCDEF0123{separator}456789ABCDE]"
        assert split_reply_messages(tag + " معلش") == [("معلش", "AC123456789ABCDEF0123456789ABCDE")]
    assert split_reply_messages("[REPLY_TO:ABC!def] hello") == [("hello", None)]
    assert split_reply_messages("[REPLY_TO:ABC]") == []
    for partial in ("REPLY_TO:ABC hello", "[REPLY_TO:ABC hello", "REPLY_TO:ABC] hello"):
        assert split_reply_messages(partial) == [("hello", "ABC")]


def test_unclosed_reply_tag_preserves_bracketed_text():
    for text in ("hello [photo]", "check [link](https://example.com) please", "line one\n[sticker]"):
        assert split_reply_messages(f"[REPLY_TO:12345 {text}") == [(text, "12345")]


def test_wrapped_and_variant_reply_to_tags_are_parsed_and_stripped() -> None:
    wrapped = "[REPLY_\nTO:1202542] صباح الفل يا سيدي، بدري ايه بس ده الواحد بيدوبك بيبدأ يومه"
    assert split_reply_messages(wrapped) == [
        ("صباح الفل يا سيدي، بدري ايه بس ده الواحد بيدوبك بيبدأ يومه", "1202542")
    ]

    for raw in (
        "[REPLY\n_TO:1202542] hi",
        "[REPLY_ TO:1202542] hi",
        "[REPLY TO:1202542] hi",
        "[REPLY-TO:1202542] hi",
        "[REPLY_TO\n:1202542] hi",
        "[REPLY_TO:\n1202542] hi",
        "[REPLY_TO 1202542] hi",
        "[REPLY_\nTO 1202542] hi",
        "[REPLY_TO:#1202542] hi",
        "[REPLY_TO:#1202542 hi",
        "`[REPLY_TO:1202542]` hi",
        "**[REPLY_TO:1202542]** hi",
        "[REPLY_TO:1202542] [REPLY_TO:1202542] hi",
    ):
        assert split_reply_messages(raw) == [("hi", "1202542")], raw


def test_misplaced_and_multiline_reply_to_tags_never_leak_into_text() -> None:
    assert split_reply_messages("[REPLY_TO:111] first\n[REPLY_TO:222] second") == [
        ("first", "111"),
        ("second", "222"),
    ]
    assert split_reply_messages("first\n[REPLY_\nTO:222] second") == [
        ("first", None),
        ("second", "222"),
    ]
    assert split_reply_messages("صباح الفل [REPLY_TO:1202542]") == [("صباح الفل", "1202542")]
    assert split_reply_messages("صباح الفل [REPLY_TO:1202542] يا سيدي") == [("صباح الفل يا سيدي", "1202542")]
    assert split_reply_messages("[REPLY_TO:111] hello [REPLY_TO:222]") == [("hello", "111")]


def test_leaked_sticker_and_action_syntax_is_stripped_from_normal_text() -> None:
    file_id = "CAACAgQAAx0CbyuUsQACEfxpYq9-VgxIiVV8x2HsX7zRsAkFSAACAxMAAohdWVByi_sDAR-Qgh4E"

    only_sticker = parse_model_response(f"[sticker {file_id}]", has_actions=False)
    assert only_sticker.messages == ()
    assert only_sticker.stripped_leaked_tags == 1

    combined = parse_model_response(
        f"[REPLY_TO:100] يعني قصدت إنك عايش على قفا جوجل\n---\n[REPLY_TO:100] [sticker {file_id}]",
        has_actions=False,
    )
    assert combined.messages == (("يعني قصدت إنك عايش على قفا جوجل", "100"),)
    assert combined.stripped_leaked_tags == 1

    for leaked in (
        f"[sticker\n{file_id[:20]}\n{file_id[20:]}]",
        f"[sticker: {file_id}]",
        f"[sticker {file_id}",
        f"sticker: {file_id}",
        file_id,
        "[sticker clown.webp]",
        "[sticker: clown.webp]",
        "[sticker: Laughing]",
        f"[send_sticker: {file_id}]",
        f'send_sticker(sticker_id="{file_id}")',
        "[Sent Sticker: Laughing / Joy]",
        "[reaction: 👍]",
        "[react 🔥]",
        "[reaction 12345 ❤️]",
        "[Reacted: 👍]",
        'send_reaction(emoji="👍")',
        '[moderate_user action="kick"]',
        '[update_memory key="preferred_name" value="Sam"]',
        'update_memory(key="preferred_name", value="Sam")',
        'update_memory(key="hobby", value="Cycling (road) --- [SKIP]")',
        "[update_memory key='hobby' value='Cycling [road]']",
        r'update_memory(value="bike \"(red)\"")',
        "[Group action: pin]",
        "[ACTION QUEUED]",
        f"action:sticker:{file_id}",
        "action:reaction:👍",
    ):
        alone = parse_model_response(leaked, has_actions=False)
        assert alone.messages == (), leaked
        assert alone.stripped_leaked_tags >= 1, leaked

        inline = parse_model_response(f"معلش {leaked} يا عم", has_actions=False)
        assert inline.messages == (("معلش يا عم", None),), leaked
        assert inline.stripped_leaked_tags >= 1, leaked


def test_duplicate_and_inline_skip_tokens_never_leak() -> None:
    for empty_case in ("[SKIP]\n[SKIP]", "[SKIP] --- [SKIP]", "[REPLY_TO:123] [SKIP]", "**[SKIP]**"):
        decision = parse_model_response(empty_case, has_actions=False)
        assert decision.skip_token_found is True, empty_case
        assert decision.skips_all_text is True, empty_case
        assert decision.messages == (), empty_case

    mid = parse_model_response("[REPLY_TO:123] first --- [SKIP] --- second", has_actions=False)
    assert mid.skip_token_found is True
    assert mid.messages == (("first", "123"), ("second", None))

    after_reply = parse_model_response("[REPLY_TO:123] [SKIP] hello", has_actions=False)
    assert after_reply.skip_token_found is True
    assert after_reply.messages == (("hello", "123"),)


def test_normal_chat_text_and_brackets_are_not_falsely_stripped() -> None:
    for text in (
        "nice sticker bro",
        "Please don't skip",
        "[reply to him]",
        "[react to this]",
        "hello [photo]",
        "check [link](https://example.com) please",
        "line one\n[sticker]",
    ):
        decision = parse_model_response(text, has_actions=False)
        assert decision.messages == ((text, None),), text
        assert decision.stripped_leaked_tags == 0, text


def test_backticked_mentions_are_unwrapped_without_touching_code_blocks() -> None:
    tg = parse_model_response(
        "من ساعة ما اتولدنا يا برعي، الأجهزة بتهتم بصحتها برضه ولا إيه يا بابا `@MAymanKH`",
        has_actions=False,
    )
    assert tg.messages == (
        ("من ساعة ما اتولدنا يا برعي، الأجهزة بتهتم بصحتها برضه ولا إيه يا بابا @MAymanKH", None),
    )

    for raw, expected in (
        ("hey ``@MAymanKH``", "hey @MAymanKH"),
        ("ping `<@1081351186>` and `<@!1081351186>`", "ping <@1081351186> and <@!1081351186>"),
        ("ping `@201234567890` and `@Nora`", "ping @201234567890 and @Nora"),
        ("ping `@45776516415716@lid`", "ping @45776516415716@lid"),
        ("ping `@أحمد`", "ping @أحمد"),
        ('use `@app.route("/")` here', 'use `@app.route("/")` here'),
        ("mail `user@example.com`", "mail `user@example.com`"),
        (
            "```python\n@dataclass\nclass A:\n    pass\n```\nhey `@MAymanKH`",
            "```python\n@dataclass\nclass A:\n    pass\n```\nhey @MAymanKH",
        ),
    ):
        decision = parse_model_response(raw, has_actions=False)
        assert decision.messages == ((expected, None),), raw


def test_filter_already_replied_targets_drops_blocked_segments_and_continuations() -> None:
    from shin_ai.core.response_policy import filter_already_replied_targets

    messages = (
        ("dup part 1", "OLD_1"),
        ("dup part 2", None),
        ("real reply", "NEW_2"),
        ("real follow-up", None),
        ("dup again", "OLD_3"),
    )
    kept, dropped = filter_already_replied_targets(
        messages,
        already_replied_ids={"OLD_1", "OLD_3", "NEW_2"},
        trigger_msg_id="NEW_2",
    )
    assert kept == (("real reply", "NEW_2"), ("real follow-up", None))
    assert dropped == 3

    # Leading untagged messages target the trigger and remain intact even when later parts are dropped.
    kept_leading, dropped_leading = filter_already_replied_targets(
        (("answer trigger", None), ("dup old", "OLD_1"), ("dup old part 2", None)),
        already_replied_ids={"OLD_1"},
        trigger_msg_id="NEW_2",
    )
    assert kept_leading == (("answer trigger", None),)
    assert dropped_leading == 2


def test_incomplete_leaked_memory_calls_strip_note_text_and_control_tags() -> None:
    incomplete_cases = (
        'update_memory(action="remember", scope="user", key="secret", value="private note',
        'update_memory(action="remember", key="secret", value="private --- [SKIP]',
        'update_memory(action="remember", key="secret", value="private [REPLY_TO:99] extra',
        'update_memory(key="secret", value="unclosed quote)',
        '[update_memory action="remember" key="secret" value="private --- [SKIP]',
        'update_memory{"action": "remember", "value": "private [SKIP]',
        '`update_memory(action="remember", value="private note',
    )
    for leaked in incomplete_cases:
        alone = parse_model_response(leaked, has_actions=False)
        assert alone.messages == (), leaked
        assert alone.skip_token_found is False, leaked
        assert alone.stripped_leaked_tags == 1, leaked
        assert has_provider_reply(leaked, []) is False, leaked

        prefixed = parse_model_response(f"Got it!\n{leaked}", has_actions=False)
        assert prefixed.messages == (("Got it!", None),), leaked
        assert prefixed.skip_token_found is False, leaked
        assert prefixed.stripped_leaked_tags == 1, leaked
        assert has_provider_reply(f"Got it!\n{leaked}", []) is True, leaked

        with_skip = parse_model_response(f"[SKIP]\n{leaked}", has_actions=False)
        assert with_skip.skip_token_found is True, leaked
        assert with_skip.skips_all_text is True, leaked
        assert has_provider_reply(f"[SKIP]\n{leaked}", []) is True, leaked


def test_has_provider_reply_rejects_literal_tool_only_output_and_keeps_valid_replies() -> None:
    # Literal tool calls with no visible text, no intentional SKIP, and no platform action must fail.
    for literal_only in (
        'update_memory(action="remember", scope="user", key="name", value="Sam")',
        '[update_memory key="name" value="Sam"]',
        'update_memory(key="hobby", value="Cycling --- [SKIP]")',
        'update_memory(action="remember", key="name", value="Sam',
        'send_reaction(emoji="👍")',
        "[REPLY_TO:123]",
    ):
        assert has_provider_reply(literal_only, []) is False, literal_only
        assert has_provider_reply(literal_only, [{"type": "memory_update"}]) is False, literal_only

    # Intentional SKIP, other visible text, normal prose, and platform actions remain valid replies.
    assert has_provider_reply("[SKIP]", []) is True
    assert has_provider_reply('update_memory(key="name", value="Sam") [SKIP]', []) is True
    assert has_provider_reply('Sure! update_memory(key="name", value="Sam")', []) is True
    assert has_provider_reply("Mentioning update_memory in prose is fine", []) is True
    assert has_provider_reply("", [{"type": "reaction", "emoji": "👍"}]) is True
    assert (
        has_provider_reply(
            'update_memory(key="name", value="Sam")',
            [{"type": "reaction", "emoji": "👍"}],
        )
        is True
    )


def test_fenced_leaked_calls_strip_empty_code_fences_and_preserve_real_code_or_skip() -> None:
    fenced_only_cases = (
        '```python\nupdate_memory(key="name", value="Sam")\n```',
        '```\nupdate_memory(action="remember", scope="user", key="name", value="Sam")\n```',
        '```tool_code\nupdate_memory(key="name", value="Sam")\n```',
        '```json\nupdate_memory{"action": "remember", "key": "name", "value": "Sam"}\n```',
        '```\n[update_memory key="name" value="Sam"]\n```',
        '```markdown\n[update_memory key="name" value="Sam"]\n```',
        '~~~python\nupdate_memory(key="name", value="Sam")\n~~~',
        '```python\nupdate_memory(key="a", value="1")\nupdate_memory(key="b", value="2")\n```',
        '```python\nupdate_memory(action="remember", key="secret", value="private --- [SKIP]\n```',
        '```python\nupdate_memory(action="remember", key="secret", value="private',
        '```python\r\nupdate_memory(key="name", value="Sam")\r\n```',
        '```python\nsend_reaction(emoji="👍")\n```',
    )
    for fenced in fenced_only_cases:
        decision = parse_model_response(fenced, has_actions=False)
        assert decision.messages == (), fenced
        assert decision.skip_token_found is False, fenced
        assert decision.stripped_leaked_tags >= 1, fenced
        assert has_provider_reply(fenced, []) is False, fenced
        assert has_provider_reply(fenced, [{"type": "memory_update"}]) is False, fenced
        # Platform actions still count as a valid provider reply without sending an empty fence.
        assert has_provider_reply(fenced, [{"type": "reaction", "emoji": "👍"}]) is True, fenced

    # Real prose before or after a fenced leaked call is preserved without empty fence leftovers.
    with_prose = parse_model_response(
        'Got it, Sam!\n```python\nupdate_memory(key="name", value="Sam")\n```',
        has_actions=False,
    )
    assert with_prose.messages == (("Got it, Sam!", None),)
    assert with_prose.stripped_leaked_tags == 1
    assert has_provider_reply('Got it, Sam!\n```python\nupdate_memory(key="name", value="Sam")\n```', [])

    # Intentional SKIP with a fenced leaked call (outside or inside the fence) remains a valid skip.
    for with_skip in (
        '```python\nupdate_memory(key="name", value="Sam")\n```\n[SKIP]',
        '```python\nupdate_memory(key="name", value="Sam")\n[SKIP]\n```',
    ):
        decision = parse_model_response(with_skip, has_actions=False)
        assert decision.skip_token_found is True, with_skip
        assert decision.skips_all_text is True, with_skip
        assert decision.messages == (), with_skip
        assert has_provider_reply(with_skip, []) is True, with_skip

    # Real code blocks (with or without mixed leaked call or separate leaked fence) stay intact.
    real_code = '```python\nprint("hello")\n```'
    real_decision = parse_model_response(real_code, has_actions=False)
    assert real_decision.messages == ((real_code, None),)
    assert real_decision.stripped_leaked_tags == 0
    assert has_provider_reply(real_code, []) is True

    mixed_code = '```python\nx = 1\nupdate_memory(key="name", value="Sam")\n```'
    mixed_decision = parse_model_response(mixed_code, has_actions=False)
    assert mixed_decision.messages == (("```python\nx = 1\n```", None),)
    assert mixed_decision.stripped_leaked_tags == 1
    assert has_provider_reply(mixed_code, []) is True

    leaked_then_real = '```python\nupdate_memory(key="name", value="Sam")\n```\n```python\nprint("real")\n```'
    separate_decision = parse_model_response(leaked_then_real, has_actions=False)
    assert separate_decision.messages == (('```python\nprint("real")\n```', None),)
    assert separate_decision.stripped_leaked_tags == 1


def test_has_provider_reply_skips_full_parse_for_normal_text_without_blind_spots(monkeypatch) -> None:
    from shin_ai.core import response_policy

    # Normal text without control/leaked-call tokens avoids invoking parse_model_response.
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("parse_model_response should not run for normal replies")

    monkeypatch.setattr(response_policy, "parse_model_response", fail_if_called)
    for normal in (
        "Hey! How are you doing?",
        "[SKIP]",
        "SKIP",
        "```python\nprint('hello')\n```",
    ):
        assert response_policy.has_provider_reply(normal, []) is True, normal
    assert response_policy.has_provider_reply("   \n\t  ", []) is False
    assert response_policy.has_provider_reply(None, [{"type": "reaction", "emoji": "👍"}]) is False

    monkeypatch.undo()
    # Edge cases that strip to empty still go through the full parser and return False.
    for empty_after_parse in (
        "---",
        "--- ---",
        "[REPLY_TO:123]",
        '```python\nupdate_memory(key="name", value="Sam")\n```',
        'send_reaction(emoji="👍")',
    ):
        decision = parse_model_response(empty_after_parse, has_actions=False)
        assert has_provider_reply(empty_after_parse, []) is (
            bool(decision.messages) or decision.skip_token_found
        )
        assert has_provider_reply(empty_after_parse, []) is False


def test_extended_leaked_memory_call_shapes_strip_cleanly_including_fenced_and_truncated() -> None:
    complete_cases = (
        '[[update_memory key="name" value="secret"]]',
        '{"content":"update_memory(value=\'secret\')"}',
        '{"name":"update_memory","arguments":{"value":"secret"}}',
        '{\n  "name": "update_memory",\n  "arguments": {\n    "value": "secret --- [SKIP]"\n  }\n}',
        r'{"name": "update_memory", "arguments": "{\"value\": \"secret\"}"}',
        '{"name":"functions.update_memory","arguments":{"value":"secret"}}',
        'update_memory: {"value":"secret"}',
        'update_memory:\n{"value":"secret"}',
        '`update_memory`: {"value":"secret"}',
        '{"update_memory":{"value":"secret"}}',
        '{\n  "update_memory": {\n    "value": "secret"\n  }\n}',
        '[update_memory](value="secret")',
        '[update_memory](key="hobby", value="Cycling (road) --- [SKIP]")',
        'functions.update_memory(key="name", value="Sam")',
        'functions.update_memory(value="secret")',
        'default_api.update_memory(value="secret")',
        'functions.update_memory: {"value":"secret"}',
        '`functions.update_memory(value="secret")`',
        '`{"name":"update_memory","arguments":{"value":"secret"}}`',
        '{"arguments":{"value":"secret"},"name":"update_memory"}',
        '{"arguments":{"value":"secret --- [SKIP]"},"name":"update_memory"}',
        '[ {"name":"update_memory","arguments":{"value":"secret"}} ]',
        '{"function":{"name":"update_memory","arguments":{"value":"secret"}}}',
        '{"tool_calls":[{"type":"function","function":{"name":"update_memory","arguments":{"value":"secret"}}}]}',
        '{"tool_calls":[{"type":"function","function":{"arguments":{"value":"secret"},"name":"update_memory"}}]}',
        '[{"update_memory":{"value":"secret"}}]',
        '`{"arguments":{"value":"secret"},"name":"update_memory"}`',
        '`[{"name":"update_memory","arguments":{"value":"secret"}}]`',
    )
    for leaked in complete_cases:
        alone = parse_model_response(leaked, has_actions=False)
        assert alone.messages == (), leaked
        assert alone.skip_token_found is False, leaked
        assert alone.stripped_leaked_tags == 1, leaked
        assert has_provider_reply(leaked, []) is False, leaked
        assert has_provider_reply(leaked, [{"type": "memory_update"}]) is False, leaked
        assert has_provider_reply(leaked, [{"type": "reaction", "emoji": "👍"}]) is True, leaked

        inline = parse_model_response(f"معلش {leaked} يا عم", has_actions=False)
        assert inline.messages == (("معلش يا عم", None),), leaked
        assert inline.stripped_leaked_tags == 1, leaked
        assert has_provider_reply(f"معلش {leaked} يا عم", []) is True, leaked

        with_skip = parse_model_response(f"{leaked}\n[SKIP]", has_actions=False)
        assert with_skip.skip_token_found is True, leaked
        assert with_skip.skips_all_text is True, leaked
        assert with_skip.messages == (), leaked
        assert has_provider_reply(f"{leaked}\n[SKIP]", []) is True, leaked

    truncated_cases = (
        '{"name":"update_memory","arguments":{"value":"secret --- [SKIP]',
        'update_memory: {"value":"secret --- [SKIP]',
        '{"update_memory":{"value":"secret [REPLY_TO:99]',
        '[update_memory](value="secret --- [SKIP]',
        'functions.update_memory(action="remember", value="secret --- [SKIP]',
        '{"arguments":{"value":"secret --- [SKIP]"},"name":"update_memory',
        '[ {"name":"update_memory","arguments":{"value":"secret --- [SKIP]',
        '{"function":{"name":"update_memory","arguments":{"value":"secret --- [SKIP]',
        '{"tool_calls":[{"type":"function","function":{"name":"update_memory","arguments":{"value":"secret --- [SKIP]',
    )
    for leaked in truncated_cases:
        alone = parse_model_response(leaked, has_actions=False)
        assert alone.messages == (), leaked
        assert alone.skip_token_found is False, leaked
        assert alone.stripped_leaked_tags == 1, leaked
        assert has_provider_reply(leaked, []) is False, leaked

        prefixed = parse_model_response(f"Got it!\n{leaked}", has_actions=False)
        assert prefixed.messages == (("Got it!", None),), leaked
        assert prefixed.skip_token_found is False, leaked
        assert has_provider_reply(f"Got it!\n{leaked}", []) is True, leaked

    fenced_cases = (
        '```json\n{"name":"update_memory","arguments":{"value":"secret"}}\n```',
        '```json\nupdate_memory: {"value":"secret"}\n```',
        '```json\n{"update_memory":{"value":"secret"}}\n```',
        '```markdown\n[update_memory](value="secret")\n```',
        '```python\nfunctions.update_memory(value="secret")\n```',
        '```json\n{"name":"update_memory","arguments":{"value":"secret\n```',
        '```json\n{"update_memory":{"value":"secret',
        '```python\nfunctions.update_memory(value="secret --- [SKIP]\n```',
        '```\n[update_memory](value="secret',
        '```json\nupdate_memory: {"value":"secret',
        '```json\n{"arguments":{"value":"secret"},"name":"update_memory"}\n```',
        '```json\n[ {"name":"update_memory","arguments":{"value":"secret"}} ]\n```',
        '```json\n{"function":{"name":"update_memory","arguments":{"value":"secret"}}}\n```',
        '```json\n{"tool_calls":[{"type":"function","function":{"name":"update_memory","arguments":{"value":"secret"}}}]}\n```',
        '```json\n{"tool_calls":[{"type":"function","function":{"name":"update_memory","arguments":{"value":"secret\n```',
    )
    for fenced in fenced_cases:
        decision = parse_model_response(fenced, has_actions=False)
        assert decision.messages == (), fenced
        assert decision.skip_token_found is False, fenced
        assert decision.stripped_leaked_tags == 1, fenced
        assert has_provider_reply(fenced, []) is False, fenced
        assert has_provider_reply(fenced, [{"type": "memory_update"}]) is False, fenced
        assert has_provider_reply(fenced, [{"type": "reaction", "emoji": "👍"}]) is True, fenced

        with_prose = parse_model_response(f"Got it!\n{fenced}", has_actions=False)
        assert with_prose.messages == (("Got it!", None),), fenced
        assert has_provider_reply(f"Got it!\n{fenced}", []) is True, fenced


def test_unrelated_json_and_prose_around_memory_terms_remain_intact() -> None:
    intact_cases = (
        '{"status": "ok", "count": 2}',
        '{"name": "Alice", "arguments": {"value": "hi"}}',
        '{"note": "update_memory is mentioned here"}',
        '{"update_memory": true}',
        '{"update_memory": "enabled"}',
        '[{"name": "Alice", "arguments": {"value": "hi"}}]',
        '{"tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"note": "update_memory"}}}]}',
        '{"config": {"update_memory": true}}',
        '{"note": "don\'t emit {\\"name\\": \\"update_memory\\"}"}',
        '{"status": "ok"} Mentioning update_memory in prose is fine',
        '```json\n{"name": "Alice", "arguments": {"value": "hi"}}\n```',
        "Mentioning functions.update_memory in prose is fine",
        "Note about update_memory: it saves facts",
    )
    for text in intact_cases:
        decision = parse_model_response(text, has_actions=False)
        assert decision.messages == ((text, None),), text
        assert decision.stripped_leaked_tags == 0, text
        assert has_provider_reply(text, []) is True, text

    for mixed_json, expected in (
        (
            '```json\n{"status": "ok"}\n{"name":"update_memory","arguments":{"value":"secret"}}\n```',
            '```json\n{"status": "ok"}\n```',
        ),
        (
            '```json\n{"status": "ok"}\n{"arguments":{"value":"secret"},"name":"update_memory"}\n```',
            '```json\n{"status": "ok"}\n```',
        ),
        (
            '{"status": "ok"}\n{"tool_calls":[{"type":"function","function":{"name":"update_memory","arguments":{"value":"secret"}}}]}',
            '{"status": "ok"}',
        ),
    ):
        mixed_decision = parse_model_response(mixed_json, has_actions=False)
        assert mixed_decision.messages == ((expected, None),), mixed_json
        assert mixed_decision.stripped_leaked_tags == 1, mixed_json
        assert has_provider_reply(mixed_json, []) is True, mixed_json
