import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from shin_ai.coordination import InMemoryCoordinationStore
from shin_ai.providers import gemini_decision
from shin_ai.providers import registry as registry_module
from shin_ai.settings import PreflightSettings, ProviderSettings, get_settings


@pytest.fixture(autouse=True)
def _reset_decision_state(monkeypatch):
    gemini_decision._decision_schedulers.clear()
    store = InMemoryCoordinationStore("decision-test")
    monkeypatch.setattr(gemini_decision, "get_coordination_store", lambda: store)
    yield
    gemini_decision._decision_schedulers.clear()


def test_gemini_decision_sends_noul_payload_rotates_on_429_and_logs_usage(monkeypatch, caplog) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            ai=replace(
                base.ai,
                preflight=PreflightSettings(
                    enabled=True,
                    backend="gemini_decision",
                    model="gemini-decision-2",
                    api_keys={"k1": "secret-1", "k2": "secret-2"},
                ),
            ),
        )
        monkeypatch.setattr(gemini_decision, "get_settings", lambda: settings)

        requests_seen: list[tuple[str, dict]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert str(request.url) == gemini_decision.GEMINI_DECISIONS_URL
            api_key = request.headers["x-goog-api-key"]
            body = json.loads(request.content.decode("utf-8"))
            requests_seen.append((api_key, body))
            if api_key == "secret-1":
                return httpx.Response(429, headers={"Retry-After": "30"}, text="rate limited")
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "addressed_to_shinai": {
                            "type": "noul",
                            "noul": 0.91,
                            "confidence": 0.87,
                        }
                    },
                    "usage": {"total_input_tokens": 42, "total_output_tokens": 0},
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(gemini_decision, "_http_client", client)
        monkeypatch.setattr(gemini_decision, "_http_client_loop", asyncio.get_running_loop())

        with caplog.at_level("INFO", logger="shin_ai"):
            result = await gemini_decision.evaluate_gemini_decision(
                input_text="<input_message>you sure?</input_message>",
                question_id="addressed_to_shinai",
                instructions="Is this aimed at ShinAI?",
                true_description="Addressed to ShinAI.",
                false_description="Addressed elsewhere.",
            )

        await client.aclose()

        assert result.probability == pytest.approx(0.91)
        assert result.confidence == pytest.approx(0.87)
        assert result.input_tokens == 42
        assert result.model == "gemini-decision-2"
        assert {key for key, _ in requests_seen} == {"secret-1", "secret-2"}

        payload = requests_seen[-1][1]
        assert payload["model"] == "gemini-decision-2"
        assert payload["questions"]["addressed_to_shinai"]["type"] == "noul"
        assert payload["questions"]["addressed_to_shinai"]["criteria"]["true_description"] == (
            "Addressed to ShinAI."
        )
        assert "stage=preflight turn=1 input=42 cached=0 output=0" in caplog.text

    asyncio.run(scenario())


def test_gemini_decision_fails_fast_on_400_without_burning_keys(monkeypatch) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            ai=replace(
                base.ai,
                preflight=PreflightSettings(
                    backend="gemini_decision",
                    api_keys={"k1": "s1", "k2": "s2", "k3": "s3"},
                ),
            ),
        )
        monkeypatch.setattr(gemini_decision, "get_settings", lambda: settings)

        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(400, text="invalid input")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(gemini_decision, "_http_client", client)
        monkeypatch.setattr(gemini_decision, "_http_client_loop", asyncio.get_running_loop())

        with pytest.raises(RuntimeError, match="invalid input"):
            await gemini_decision.evaluate_gemini_decision(
                input_text="bad",
                question_id="q",
                instructions="i",
                true_description="t",
                false_description="f",
            )
        await client.aclose()
        assert calls == 1

    asyncio.run(scenario())


def test_gemini_decision_respects_chat_scoped_provider(monkeypatch) -> None:
    async def scenario() -> None:
        providers = {
            "shared": ProviderSettings(
                name="shared",
                type="gemini",
                models=("gemini-3.5-flash",),
                api_keys={"sk": "shared-secret"},
            ),
            "dedicated": ProviderSettings(
                name="dedicated",
                type="gemini",
                models=("gemini-3.5-flash",),
                api_keys={"dk": "dedicated-secret"},
                chats={"telegram": ("77",)},
            ),
        }
        base = get_settings()
        settings = replace(
            base,
            ai=replace(
                base.ai,
                providers=providers,
                primary="shared",
                fallbacks=(),
                preflight=PreflightSettings(backend="gemini_decision"),
            ),
        )
        monkeypatch.setattr(registry_module, "get_settings", lambda: settings)
        monkeypatch.setattr(gemini_decision, "get_settings", lambda: settings)
        monkeypatch.setattr(
            gemini_decision,
            "get_api_keys",
            lambda: {"sk": "shared-secret", "dk": "dedicated-secret"},
        )

        used_keys: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            used_keys.append(request.headers["x-goog-api-key"])
            return httpx.Response(
                200,
                json={"answers": {"q": {"noul": 0.8}}},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(gemini_decision, "_http_client", client)
        monkeypatch.setattr(gemini_decision, "_http_client_loop", asyncio.get_running_loop())

        await gemini_decision.evaluate_gemini_decision(
            input_text="hi",
            question_id="q",
            instructions="i",
            true_description="t",
            false_description="f",
            platform="telegram",
            chat_id=77,
        )
        await gemini_decision.evaluate_gemini_decision(
            input_text="hi",
            question_id="q",
            instructions="i",
            true_description="t",
            false_description="f",
            platform="telegram",
            chat_id=99,
        )
        await client.aclose()
        assert used_keys == ["dedicated-secret", "shared-secret"]

    asyncio.run(scenario())


def test_preflight_leaves_room_for_a_second_key(monkeypatch):
    base = get_settings()
    preflight = PreflightSettings(backend="gemini_decision", api_keys={"a": "one", "b": "two"})
    settings = replace(base, ai=replace(base.ai, preflight=preflight))
    monkeypatch.setattr(gemini_decision, "get_settings", lambda: settings)
    attempts = []

    async def post(key, _payload, *, timeout_seconds):
        attempts.append((key, timeout_seconds))
        if key == "one":
            raise TimeoutError()
        return {"answers": {"q": {"noul": 0.8}}}

    monkeypatch.setattr(gemini_decision, "_post_decision", post)
    result = asyncio.run(
        gemini_decision.evaluate_gemini_decision(
            input_text="hi",
            question_id="q",
            instructions="i",
            true_description="t",
            false_description="f",
            timeout_seconds=6,
        )
    )
    assert result.probability == 0.8
    assert attempts[0] == ("one", 3)
    assert attempts[1][0] == "two"
