import asyncio

from shin_ai.coordination import InMemoryCoordinationStore, SQLiteCoordinationStore
from shin_ai.providers.gemini_errors import GeminiFailure, GeminiFailureKind
from shin_ai.providers.gemini_scheduler import GeminiReservation, GeminiScheduler, ReservationMiss


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def failure(kind: GeminiFailureKind, retry_after: float | None = None) -> GeminiFailure:
    return GeminiFailure(kind, None, retry_after, kind.value)


def run(coro):
    return asyncio.run(coro)


def test_failed_key_does_not_cool_healthy_keys_or_model() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        store = InMemoryCoordinationStore("test", clock=clock)
        scheduler = GeminiScheduler(
            {"key-a": "secret-a", "key-b": "secret-b"},
            ["model"],
            store,
            clock=clock,
        )

        first = await scheduler.reserve("model")
        assert first is not None
        await first.failed(failure(GeminiFailureKind.RATE_LIMIT, retry_after=60))

        second = await scheduler.reserve("model", excluded_keys={first.key_name})
        assert second is not None
        assert second.key_name != first.key_name
        busy = (await scheduler.health_snapshot()).models["model"]
        assert busy.eligible_keys == 0
        assert busy.cooling_keys == 1
        assert busy.busy_keys == 1
        await second.release()
        snapshot = await scheduler.health_snapshot()
        assert snapshot.models["model"].available is True
        assert snapshot.models["model"].eligible_keys == 1

    run(scenario())


def test_model_becomes_unavailable_only_after_every_pair_fails() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        scheduler = GeminiScheduler(
            {"a": "one", "b": "two", "c": "three"},
            ["model"],
            InMemoryCoordinationStore("test", clock=clock),
            clock=clock,
        )
        tried: set[str] = set()
        for remaining in (2, 1, 0):
            reservation = await scheduler.reserve("model", excluded_keys=tried)
            assert reservation is not None
            tried.add(reservation.key_name)
            await reservation.failed(failure(GeminiFailureKind.TRANSIENT))
            snapshot = await scheduler.health_snapshot()
            assert snapshot.models["model"].eligible_keys == remaining

        assert await scheduler.reserve("model") is None
        assert (await scheduler.health_snapshot()).models["model"].available is False

    run(scenario())


def test_pair_is_eligible_again_after_cooldown() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        scheduler = GeminiScheduler(
            {"a": "one"},
            ["model"],
            InMemoryCoordinationStore("test", clock=clock),
            clock=clock,
        )
        reservation = await scheduler.reserve("model")
        assert reservation is not None
        await reservation.failed(failure(GeminiFailureKind.RATE_LIMIT, retry_after=10))
        assert await scheduler.reserve("model") is None

        clock.advance(11)
        retry = await scheduler.reserve("model")
        assert retry is not None
        await retry.succeeded()
        assert (await scheduler.pair_health("model", "a")).status == "healthy"

    run(scenario())


def test_concurrent_reservations_do_not_share_pairs() -> None:
    async def scenario() -> None:
        keys = {f"key-{index}": f"secret-{index}" for index in range(10)}
        scheduler = GeminiScheduler(
            keys,
            ["model"],
            InMemoryCoordinationStore("test"),
        )
        reservations = await asyncio.gather(*(scheduler.reserve("model") for _ in keys))
        names = [reservation.key_name for reservation in reservations if reservation]
        assert len(names) == len(keys)
        assert len(set(names)) == len(keys)
        await asyncio.gather(*(reservation.release() for reservation in reservations if reservation))

    run(scenario())


def test_auth_failure_temporarily_disables_key_for_every_model() -> None:
    async def scenario() -> None:
        scheduler = GeminiScheduler(
            {"bad": "secret"},
            ["model-a", "model-b"],
            InMemoryCoordinationStore("test"),
        )
        reservation = await scheduler.reserve("model-a")
        assert reservation is not None
        await reservation.failed(failure(GeminiFailureKind.AUTHENTICATION))

        assert await scheduler.reserve("model-b") is None

    run(scenario())


def test_two_process_stores_reserve_different_pairs(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "coordination.sqlite3"
        first_store = SQLiteCoordinationStore(path, "shared")
        second_store = SQLiteCoordinationStore(path, "shared")
        keys = {"a": "one", "b": "two"}
        first = GeminiScheduler(keys, ["model"], first_store, owner_id="process-1")
        second = GeminiScheduler(keys, ["model"], second_store, owner_id="process-2")
        try:
            first_reservation, second_reservation = await asyncio.gather(
                first.reserve("model"), second.reserve("model")
            )
            assert first_reservation is not None
            assert second_reservation is not None
            assert first_reservation.key_name != second_reservation.key_name
            await first_reservation.release()
            await second_reservation.release()
        finally:
            await first_store.close()
            await second_store.close()

    run(scenario())


def test_different_credentials_with_the_same_label_do_not_interfere(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "coordination.sqlite3"
        first_store = SQLiteCoordinationStore(path, "shared")
        second_store = SQLiteCoordinationStore(path, "shared")
        first = GeminiScheduler(
            {"key-1": "first-secret"},
            ["model"],
            first_store,
            owner_id="process-1",
        )
        second = GeminiScheduler(
            {"key-1": "second-secret"},
            ["model"],
            second_store,
            owner_id="process-2",
        )
        try:
            first_reservation, second_reservation = await asyncio.gather(
                first.reserve("model"),
                second.reserve("model"),
            )
            assert first_reservation is not None
            assert second_reservation is not None
            await first_reservation.release()
            await second_reservation.release()
        finally:
            await first_store.close()
            await second_store.close()

    run(scenario())


def test_same_credential_with_different_labels_shares_one_lease(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "coordination.sqlite3"
        first_store = SQLiteCoordinationStore(path, "shared")
        second_store = SQLiteCoordinationStore(path, "shared")
        first = GeminiScheduler(
            {"primary": "shared-secret"},
            ["model"],
            first_store,
            owner_id="process-1",
        )
        second = GeminiScheduler(
            {"renamed": "shared-secret"},
            ["model"],
            second_store,
            owner_id="process-2",
        )
        try:
            reservations = await asyncio.gather(
                first.reserve("model"),
                second.reserve("model"),
            )
            assert sum(reservation is not None for reservation in reservations) == 1
            for reservation in reservations:
                if reservation is not None:
                    await reservation.release()
        finally:
            await first_store.close()
            await second_store.close()

    run(scenario())


def test_duplicate_credentials_in_one_file_are_deduplicated() -> None:
    scheduler = GeminiScheduler(
        {"first": "same-secret", "duplicate": "same-secret"},
        ["model"],
        InMemoryCoordinationStore("test"),
    )

    assert scheduler.keys == {"first": "same-secret"}


def test_partially_overlapping_pools_coordinate_only_the_shared_key(tmp_path) -> None:
    async def scenario() -> None:
        path = tmp_path / "coordination.sqlite3"
        first_store = SQLiteCoordinationStore(path, "shared")
        second_store = SQLiteCoordinationStore(path, "shared")
        first = GeminiScheduler(
            {"shared-a": "shared-secret", "only-first": "first-secret"},
            ["model"],
            first_store,
            owner_id="process-1",
        )
        second = GeminiScheduler(
            {"shared-b": "shared-secret", "only-second": "second-secret"},
            ["model"],
            second_store,
            owner_id="process-2",
        )
        try:
            shared_reservation = await first.reserve(
                "model",
                excluded_keys={"only-first"},
            )
            assert shared_reservation is not None
            assert (
                await second.reserve(
                    "model",
                    excluded_keys={"only-second"},
                )
                is None
            )

            independent_reservation = await second.reserve(
                "model",
                excluded_keys={"shared-b"},
            )
            assert independent_reservation is not None
            await shared_reservation.release()
            await independent_reservation.release()
        finally:
            await first_store.close()
            await second_store.close()

    run(scenario())


def test_daily_quota_stays_cool_until_pacific_midnight():
    from datetime import UTC, datetime

    from shin_ai.providers.gemini_errors import classify_gemini_error

    async def scenario():
        clock = FakeClock()
        clock.now = datetime(2026, 7, 7, 6, 30, tzinfo=UTC).timestamp()
        scheduler = GeminiScheduler({"a": "one"}, ["m"], InMemoryCoordinationStore(clock=clock), clock=clock)
        pair = await scheduler.reserve("m")
        await pair.failed(
            classify_gemini_error(
                RuntimeError(
                    "429 RESOURCE_EXHAUSTED {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'retryDelay': '30s'}"
                )
            )
        )
        clock.advance(1799)
        assert await scheduler.reserve("m") is None
        clock.advance(1)
        assert await scheduler.reserve("m") is not None

    run(scenario())


def test_slow_model_is_demoted_temporarily_without_disabling_it():
    async def scenario():
        clock = FakeClock()
        scheduler = GeminiScheduler(
            {"a": "one"}, ["first", "second"], InMemoryCoordinationStore(clock=clock), clock=clock
        )
        first = await scheduler.reserve("first")
        await first.succeeded(first_turn_seconds=8)
        assert await scheduler.model_order() == ["second", "first"]
        clock.advance(61)
        assert await scheduler.model_order() == ["first", "second"]

    run(scenario())


def test_model_permission_denied_does_not_disable_the_key_for_chat():
    from google.genai.errors import ClientError

    from shin_ai.providers.gemini_errors import classify_gemini_error

    async def scenario():
        scheduler = GeminiScheduler({"a": "one"}, ["decision", "chat"], InMemoryCoordinationStore())
        pair = await scheduler.reserve("decision")
        await pair.failed(classify_gemini_error(ClientError(403, {"message": "PERMISSION_DENIED"})))
        assert await scheduler.reserve("decision") is None
        assert await scheduler.reserve("chat") is not None

    run(scenario())


def test_cross_model_auth_report_uses_key_expiry_and_recovers():
    async def scenario():
        clock = FakeClock()
        scheduler = GeminiScheduler(
            {"a": "one"}, ["first", "second"], InMemoryCoordinationStore(clock=clock), clock=clock
        )
        first = await scheduler.reserve("first")
        await first.failed(failure(GeminiFailureKind.AUTHENTICATION, retry_after=120))
        snapshot = await scheduler.health_snapshot()
        pair = snapshot.models["second"].pairs[0]
        assert pair.status == "authentication"
        assert pair.cooldown_until == clock.now + 120
        clock.advance(120)
        assert await scheduler.model_order() == ["first", "second"]

    run(scenario())


def test_snapshot_tracks_shared_lease_expiry_without_changing_rotation(tmp_path):
    async def scenario():
        clock = FakeClock()
        path = tmp_path / "health.sqlite3"
        first = SQLiteCoordinationStore(path, "shared", clock=clock)
        second = SQLiteCoordinationStore(path, "shared", clock=clock)
        try:
            worker = GeminiScheduler({"alias": "one"}, ["m"], first, clock=clock, reservation_seconds=5)
            reader = GeminiScheduler({"a": "one", "b": "two"}, ["m"], second, clock=clock)
            assert await worker.reserve("m") is not None
            snapshot = await reader.health_snapshot()
            assert snapshot.models["m"].eligible_keys == 1
            assert snapshot.models["m"].pairs[0].busy
            clock.advance(5)
            assert (await reader.health_snapshot()).models["m"].eligible_keys == 2
            assert (await reader.reserve("m")).key_name == "a"
        finally:
            await first.close()
            await second.close()

    run(scenario())


def test_busy_keys_keep_model_in_order_and_preserve_slow_and_healthy_status() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        store = InMemoryCoordinationStore(clock=clock)
        scheduler = GeminiScheduler({"a": "one", "b": "two"}, ["first", "second"], store, clock=clock)

        # Slow key stays slow/degraded even while busy on another request.
        first_a = await scheduler.reserve("first")
        await first_a.succeeded(first_turn_seconds=8.0)
        busy_first_a = await scheduler.reserve("first", excluded_keys={"b"})
        assert busy_first_a is not None
        snapshot = await scheduler.health_snapshot()
        assert snapshot.models["first"].slow is True
        assert list(snapshot.model_order) == ["second", "first"]
        await busy_first_a.release()

        # When every key on "second" is momentarily busy, it moves to the end instead of disappearing.
        second_a = await scheduler.reserve("second")
        second_b = await scheduler.reserve("second")
        assert second_a is not None and second_b is not None
        assert await scheduler.model_order() == ["first", "second"]
        await second_a.release()
        await second_b.release()

        # A healthy key in-flight prevents false demotion to limited when another key is rate-limited.
        clock.advance(65)
        first_ok = await scheduler.reserve("first")
        await first_ok.succeeded(first_turn_seconds=1.0)
        first_rl = await scheduler.reserve("first")
        await first_rl.failed(failure(GeminiFailureKind.RATE_LIMIT, retry_after=60))
        in_flight = await scheduler.reserve("first")
        assert in_flight is not None
        # Add a third key so "first" still has an eligible unknown key alongside the busy healthy key.
        wider = GeminiScheduler(
            {"a": "one", "b": "two", "c": "three"}, ["first", "second"], store, clock=clock
        )
        assert await wider.model_order() == ["first", "second"]
        await in_flight.release()

    run(scenario())


def test_record_failure_redacts_api_keys_before_persisting() -> None:
    async def scenario() -> None:
        from shin_ai.providers.gemini_errors import classify_gemini_error

        store = InMemoryCoordinationStore()
        scheduler = GeminiScheduler({"a": "super-secret-key"}, ["m"], store)
        pair = await scheduler.reserve("m")
        assert pair is not None
        await pair.failed(
            classify_gemini_error(
                RuntimeError("429 quota for super-secret-key at https://x?key=AIzaSy1234567890abcd")
            )
        )
        health = await scheduler.pair_health("m", "a")
        assert health.last_error is not None
        assert "super-secret-key" not in health.last_error
        assert "AIzaSy" not in health.last_error
        assert "[REDACTED]" in health.last_error

    run(scenario())


def test_in_flight_success_cannot_clear_a_newer_invalid_key_block():
    from shin_ai.providers.gemini_errors import classify_gemini_error

    async def scenario():
        clock = FakeClock()
        scheduler = GeminiScheduler(
            {"key": "secret"}, ["a", "b", "c"], InMemoryCoordinationStore(clock=clock), clock=clock
        )
        older = await scheduler.reserve("a")
        newer = await scheduler.reserve("b")
        error = RuntimeError("API key expired")
        error.status_code = 403
        await newer.failed(classify_gemini_error(error))
        await older.succeeded()
        clock.advance(3599)
        assert await scheduler.reserve("c") is None
        clock.advance(1)
        assert await scheduler.reserve("c") is not None

    run(scenario())


def test_transient_cooldown_scales_with_pool_redundancy() -> None:
    async def scenario() -> None:
        clock = FakeClock()

        # 1 key x 1 model: 5s -> 15s -> 30s
        solo = GeminiScheduler({"k1": "s1"}, ["m1"], InMemoryCoordinationStore(clock=clock), clock=clock)
        for expected in (5.0, 15.0, 30.0):
            pair = await solo.reserve("m1")
            assert pair is not None
            await pair.failed(failure(GeminiFailureKind.TRANSIENT))
            health = await solo.pair_health("m1", "k1")
            assert health.cooldown_until == clock.now + expected
            clock.advance(expected + 1.0)

        # 1 key x 4 models: 15s -> 30s -> 60s
        single_key_multi = GeminiScheduler(
            {"k1": "s1"}, ["m1", "m2", "m3", "m4"], InMemoryCoordinationStore(clock=clock), clock=clock
        )
        for expected in (15.0, 30.0, 60.0):
            pair = await single_key_multi.reserve("m1")
            assert pair is not None
            await pair.failed(failure(GeminiFailureKind.TRANSIENT))
            health = await single_key_multi.pair_health("m1", "k1")
            assert health.cooldown_until == clock.now + expected
            clock.advance(expected + 1.0)

        # 3+ keys: 30s -> 60s -> 120s
        wide = GeminiScheduler(
            {"k1": "s1", "k2": "s2", "k3": "s3"},
            ["m1"],
            InMemoryCoordinationStore(clock=clock),
            clock=clock,
        )
        for expected in (30.0, 60.0, 120.0):
            pair = await wide.reserve("m1", excluded_keys={"k2", "k3"})
            assert pair is not None
            await pair.failed(failure(GeminiFailureKind.TIMEOUT))
            health = await wide.pair_health("m1", "k1")
            assert health.cooldown_until == clock.now + expected
            clock.advance(expected + 1.0)

    run(scenario())


def test_reclaim_prefers_previous_key_and_falls_back_when_busy() -> None:
    async def scenario() -> None:
        store = InMemoryCoordinationStore()
        scheduler = GeminiScheduler({"k1": "s1", "k2": "s2"}, ["m"], store)

        first = await scheduler.reserve("m")
        assert first is not None and first.key_name == "k1"
        await first.release()

        reclaimed = await scheduler.try_reserve("m", preferred_key="k1")
        assert isinstance(reclaimed, GeminiReservation) and reclaimed.key_name == "k1"

        # While k1 is busy, another caller reclaiming k1 falls back to k2.
        fallback = await scheduler.try_reserve("m", preferred_key="k1")
        assert isinstance(fallback, GeminiReservation) and fallback.key_name == "k2"

        await reclaimed.release()
        await fallback.release()

    run(scenario())


def test_reservation_distinguishes_busy_from_excluded_and_cooling_pairs() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        scheduler = GeminiScheduler({"k1": "s1"}, ["m"], InMemoryCoordinationStore(clock=clock), clock=clock)

        pair = await scheduler.reserve("m")
        assert pair is not None
        assert await scheduler.try_reserve("m") is ReservationMiss.BUSY
        assert await scheduler.try_reserve("m", excluded_keys={"k1"}) is ReservationMiss.UNAVAILABLE

        await pair.failed(failure(GeminiFailureKind.TRANSIENT))
        assert await scheduler.try_reserve("m") is ReservationMiss.UNAVAILABLE

    run(scenario())


def test_cooldown_set_during_claim_prevents_use_and_releases_lease(monkeypatch):
    async def scenario():
        clock = FakeClock()
        store = InMemoryCoordinationStore(clock=clock)
        scheduler = GeminiScheduler({"k": "secret"}, ["m"], store, clock=clock)
        held = await scheduler.reserve("m")
        claim = store.claim

        async def finish_before_claim(*args, **kwargs):
            await held.failed(failure(GeminiFailureKind.TRANSIENT, retry_after=60))
            return await claim(*args, **kwargs)

        monkeypatch.setattr(store, "claim", finish_before_claim)
        assert await scheduler.try_reserve("m") is ReservationMiss.UNAVAILABLE
        clock.advance(60)
        assert await scheduler.reserve("m") is not None

    run(scenario())
