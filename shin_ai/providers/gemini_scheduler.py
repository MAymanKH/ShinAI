"""Fast, coordinated Gemini key/model pair scheduling."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from dateutil.tz import gettz

from shin_ai.coordination.store import CoordinationStore
from shin_ai.providers.gemini_errors import GeminiFailure, GeminiFailureKind

_QUERY_KEY_RE = re.compile(r"([?&]key=)[^&\s\"']+")
_API_KEY_TOKEN_RE = re.compile(r"AIza[0-9A-Za-z_-]{10,}")


def _redact_secrets(message: str, secrets: Iterable[str]) -> str:
    redacted = message
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _QUERY_KEY_RE.sub(r"\1[REDACTED]", redacted)
    return _API_KEY_TOKEN_RE.sub("[REDACTED]", redacted)


@dataclass(frozen=True, slots=True)
class PairSnapshot:
    key: str
    status: str
    eligible: bool
    busy: bool
    cooling: bool
    cooldown_until: float
    last_error: str | None
    slow: bool


@dataclass(frozen=True, slots=True)
class ModelHealthSnapshot:
    model: str
    pairs: tuple[PairSnapshot, ...]
    total_keys: int
    eligible_keys: int
    busy_keys: int
    cooling_keys: int
    healthy_keys: int
    unknown_keys: int
    retryable_keys: int
    slow: bool

    @property
    def available(self) -> bool:
        return self.eligible_keys > 0

    @property
    def has_active_keys(self) -> bool:
        return self.eligible_keys > 0 or self.busy_keys > 0


@dataclass(frozen=True, slots=True)
class SchedulerHealthSnapshot:
    models: dict[str, ModelHealthSnapshot]
    total_keys: int
    model_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PairHealth:
    status: str = "unknown"
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    last_error: str | None = None
    last_success_at: float | None = None
    slow_until: float = 0.0

    @classmethod
    def decode(cls, raw: str | None) -> PairHealth:
        if not raw:
            return cls()
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                return cls()
            return cls(
                status=str(data.get("status", "unknown")),
                cooldown_until=float(data.get("cooldown_until", 0.0)),
                consecutive_failures=int(data.get("consecutive_failures", 0)),
                last_error=data.get("last_error"),
                last_success_at=data.get("last_success_at"),
                slow_until=float(data.get("slow_until", 0.0)),
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            return cls()

    def encode(self) -> str:
        return json.dumps(
            {
                "status": self.status,
                "cooldown_until": self.cooldown_until,
                "consecutive_failures": self.consecutive_failures,
                "last_error": self.last_error,
                "last_success_at": self.last_success_at,
                "slow_until": self.slow_until,
            },
            separators=(",", ":"),
        )


@dataclass(slots=True)
class GeminiReservation:
    scheduler: GeminiScheduler
    key_name: str
    api_key: str
    model: str
    token: str
    _released: bool = False

    async def succeeded(self, *, first_turn_seconds: float = 0.0) -> None:
        if self._released:
            return
        await self.scheduler.record_success(self, first_turn_seconds=first_turn_seconds)
        self._released = True

    async def failed(self, failure: GeminiFailure) -> None:
        if self._released:
            return
        await self.scheduler.record_failure(self, failure)
        self._released = True

    async def release(self) -> None:
        if self._released:
            return
        await self.scheduler.release(self)
        self._released = True


class GeminiScheduler:
    """Reserve healthy pairs fairly across threads and local bot processes."""

    def __init__(
        self,
        keys: dict[str, str],
        models: list[str] | tuple[str, ...],
        store: CoordinationStore,
        *,
        clock=time.time,
        owner_id: str | None = None,
        reservation_seconds: float = 75.0,
    ) -> None:
        self.keys: dict[str, str] = {}
        self._key_ids: dict[str, str] = {}
        seen_credentials: set[str] = set()
        for name, value in keys.items():
            if not value:
                continue
            credential_id = self._credential_id(value)
            if credential_id in seen_credentials:
                continue
            seen_credentials.add(credential_id)
            self.keys[name] = value
            self._key_ids[name] = credential_id
        self.models = tuple(dict.fromkeys(models))
        self.store = store
        self.clock = clock
        self.owner_id = owner_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self.reservation_seconds = reservation_seconds
        pool_identity = "|".join(sorted(self._key_ids.values()))
        self.pool_id = hashlib.sha256(pool_identity.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _safe_component(value: str) -> str:
        return value.replace(":", "_").replace("/", "_")

    @staticmethod
    def _credential_id(api_key: str) -> str:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:20]

    def _key_id(self, key_name: str) -> str:
        return self._key_ids[key_name]

    def _pair_key(self, prefix: str, model: str, key_name: str) -> str:
        return f"gemini:{prefix}:{self._safe_component(model)}:{self._key_id(key_name)}"

    def _key_health_key(self, key_name: str) -> str:
        return f"gemini:key-health:{self._key_id(key_name)}"

    async def pair_health(self, model: str, key_name: str) -> PairHealth:
        return PairHealth.decode(await self.store.get(self._pair_key("health", model, key_name)))

    async def model_order(self) -> list[str]:
        """Try unaffected models first. A service failure never disables other keys."""
        snapshot = await self.health_snapshot()
        return list(snapshot.model_order)

    @staticmethod
    def _model_order(models: dict[str, ModelHealthSnapshot]) -> tuple[str, ...]:
        ready, limited, degraded, busy_only = [], [], [], []
        for model, state in models.items():
            if not state.has_active_keys:
                continue
            if not state.available:
                busy_only.append(model)
                continue
            cooling = {pair.status for pair in state.pairs if pair.cooling}
            active = [pair for pair in state.pairs if not pair.cooling]
            if cooling & {GeminiFailureKind.TRANSIENT, GeminiFailureKind.TIMEOUT} or state.slow:
                degraded.append(model)
            elif GeminiFailureKind.RATE_LIMIT in cooling and not any(
                pair.status == "healthy" for pair in active
            ):
                limited.append(model)
            else:
                ready.append(model)
        return tuple(ready + limited + degraded + busy_only)

    async def reserve(
        self,
        model: str,
        *,
        excluded_keys: set[str] | None = None,
        allow_transient_cooldown: bool = False,
    ) -> GeminiReservation | None:
        if model not in self.models or not self.keys:
            return None
        excluded = excluded_keys or set()
        key_names = list(self.keys)
        cursor = await self.store.increment(f"gemini:cursor:{self.pool_id}:{self._safe_component(model)}")
        start = (cursor - 1) % len(key_names)
        ordered = key_names[start:] + key_names[:start]
        now = self.clock()

        state_keys = []
        for key_name in ordered:
            if key_name in excluded:
                continue
            state_keys.append(self._key_health_key(key_name))
            state_keys.append(self._pair_key("health", model, key_name))
        state = await self.store.get_many(state_keys)

        eligible = []
        for key_name in ordered:
            if key_name in excluded or self._key_health_key(key_name) in state:
                continue
            health = PairHealth.decode(state.get(self._pair_key("health", model, key_name)))
            if health.cooldown_until > now and not (
                allow_transient_cooldown and health.status == GeminiFailureKind.TRANSIENT.value
            ):
                continue

            eligible.append((health.consecutive_failures, key_name))

        # Keep round-robin order within a tier, using recovered pairs as reserves.
        for _, key_name in sorted(eligible, key=lambda item: item[0]):
            reservation = await self._claim_pair(model, key_name)
            if reservation is not None:
                return reservation
        return None

    async def _claim_pair(self, model: str, key_name: str) -> GeminiReservation | None:
        token = f"{self.owner_id}:{uuid.uuid4().hex}"
        claimed = await self.store.claim(
            self._pair_key("lease", model, key_name),
            token,
            ttl_seconds=self.reservation_seconds,
        )
        if not claimed:
            return None
        return GeminiReservation(
            scheduler=self,
            key_name=key_name,
            api_key=self.keys[key_name],
            model=model,
            token=token,
        )

    async def reclaim(
        self,
        model: str,
        *,
        preferred_key: str | None = None,
        excluded_keys: set[str] | None = None,
        allow_transient_cooldown: bool = False,
    ) -> GeminiReservation | None:
        """Re-acquire the preferred key after a local tool without advancing the cursor."""
        if model not in self.models or not self.keys:
            return None
        excluded = excluded_keys or set()
        if preferred_key is not None and preferred_key in self.keys and preferred_key not in excluded:
            state = await self.store.get_many(
                [self._key_health_key(preferred_key), self._pair_key("health", model, preferred_key)]
            )
            if self._key_health_key(preferred_key) not in state:
                health = PairHealth.decode(state.get(self._pair_key("health", model, preferred_key)))
                if health.cooldown_until <= self.clock() or (
                    allow_transient_cooldown and health.status == GeminiFailureKind.TRANSIENT.value
                ):
                    reservation = await self._claim_pair(model, preferred_key)
                    if reservation is not None:
                        return reservation
        return await self.reserve(
            model,
            excluded_keys=excluded,
            allow_transient_cooldown=allow_transient_cooldown,
        )

    async def has_busy_pair(
        self,
        models: Iterable[str],
        *,
        excluded_by_model: dict[str, set[str]] | None = None,
        allow_transient_models: set[str] | None = None,
    ) -> bool:
        """Return True when any untried, non-cooling pair for these models is only busy."""
        targets = [model for model in models if model in self.models]
        if not targets or not self.keys:
            return False
        allow_transient = allow_transient_models or set()
        state_keys: list[str] = []
        for key_name in self.keys:
            state_keys.append(self._key_health_key(key_name))
        for model in targets:
            excluded = excluded_by_model.get(model, set()) if excluded_by_model else set()
            for key_name in self.keys:
                if key_name in excluded:
                    continue
                state_keys.append(self._pair_key("health", model, key_name))
                state_keys.append(self._pair_key("lease", model, key_name))
        state = await self.store.get_many(state_keys)
        now = self.clock()
        for model in targets:
            excluded = excluded_by_model.get(model, set()) if excluded_by_model else set()
            for key_name in self.keys:
                if key_name in excluded or self._key_health_key(key_name) in state:
                    continue
                health = PairHealth.decode(state.get(self._pair_key("health", model, key_name)))
                if health.cooldown_until > now and not (
                    model in allow_transient and health.status == GeminiFailureKind.TRANSIENT.value
                ):
                    continue
                if self._pair_key("lease", model, key_name) in state:
                    return True
        return False

    def _cooldown_seconds(self, failure: GeminiFailure, failures: int) -> float:
        if failure.daily_quota:
            pacific = gettz("America/Los_Angeles") or timezone(timedelta(hours=-8))
            now = datetime.fromtimestamp(self.clock(), pacific)
            reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            return max(reset.timestamp() - now.timestamp(), failure.retry_after_seconds or 0.0)
        if failure.retry_after_seconds is not None:
            return max(1.0, failure.retry_after_seconds)
        if failure.kind == GeminiFailureKind.RATE_LIMIT:
            return min(900.0, 60.0 * 2 ** min(failures - 1, 4))
        if failure.kind == GeminiFailureKind.AUTHENTICATION:
            return 3_600.0
        if failure.kind == GeminiFailureKind.INVALID_REQUEST:
            return 300.0
        if failure.kind in {GeminiFailureKind.TIMEOUT, GeminiFailureKind.TRANSIENT}:
            if len(self.keys) == 1 and len(self.models) == 1:
                return (5.0, 15.0, 30.0)[min(failures - 1, 2)]
            if len(self.keys) <= 2:
                return min(60.0, 15.0 * 2 ** min(failures - 1, 2))
            return min(120.0, 30.0 * 2 ** min(failures - 1, 2))
        return min(300.0, 15.0 * 2 ** min(failures - 1, 4))

    async def record_success(
        self, reservation: GeminiReservation, *, first_turn_seconds: float = 0.0
    ) -> None:
        now = self.clock()
        health = PairHealth(
            status="healthy",
            cooldown_until=0.0,
            consecutive_failures=0,
            last_error=None,
            last_success_at=now,
            slow_until=now + 60.0 if first_turn_seconds >= 6.0 else 0.0,
        )
        await self.store.set(
            self._pair_key("health", reservation.model, reservation.key_name),
            health.encode(),
            ttl_seconds=604_800.0,
        )
        # An in-flight success can predate a key-wide block. Only its TTL clears it.
        await self.release(reservation)

    async def record_failure(
        self,
        reservation: GeminiReservation,
        failure: GeminiFailure,
    ) -> None:
        previous = await self.pair_health(reservation.model, reservation.key_name)
        failures = previous.consecutive_failures + 1
        cooldown = self._cooldown_seconds(failure, failures)
        safe_error = _redact_secrets(failure.message, (reservation.api_key, *self.keys.values()))[:200]
        health = PairHealth(
            status=failure.kind.value,
            cooldown_until=self.clock() + cooldown,
            consecutive_failures=failures,
            last_error=safe_error,
            last_success_at=previous.last_success_at,
        )
        await self.store.set(
            self._pair_key("health", reservation.model, reservation.key_name),
            health.encode(),
            ttl_seconds=max(86_400.0, cooldown * 2),
        )
        if failure.disables_key:
            await self.store.set(
                self._key_health_key(reservation.key_name),
                health.encode(),
                ttl_seconds=cooldown,
            )
        await self.release(reservation)

    async def release(self, reservation: GeminiReservation) -> None:
        await self.store.delete(
            self._pair_key("lease", reservation.model, reservation.key_name),
            expected_value=reservation.token,
        )

    async def health_snapshot(self) -> SchedulerHealthSnapshot:
        """Read leases and cooldowns without claiming keys or advancing cursors."""
        state_keys = []
        for key_name in self.keys:
            state_keys.append(self._key_health_key(key_name))
            for model in self.models:
                state_keys.append(self._pair_key("health", model, key_name))
                state_keys.append(self._pair_key("lease", model, key_name))
        state = await self.store.get_many(state_keys)
        now = self.clock()
        disabled = {
            name: PairHealth.decode(state[key])
            for name in self.keys
            if (key := self._key_health_key(name)) in state
        }

        models: dict[str, ModelHealthSnapshot] = {}
        for model in self.models:
            pairs: list[PairSnapshot] = []
            for name in self.keys:
                health = PairHealth.decode(state.get(self._pair_key("health", model, name)))
                key_block = disabled.get(name)
                cooling = key_block is not None or health.cooldown_until > now
                busy = not cooling and self._pair_key("lease", model, name) in state
                # Old key-wide blocks contain only an error string. The store
                # still enforces their TTL even when the timestamp is unknown.
                status = health.status
                if key_block and (
                    health.cooldown_until <= now or key_block.cooldown_until >= health.cooldown_until
                ):
                    status = "authentication"
                    health = key_block
                pairs.append(
                    PairSnapshot(
                        key=name,
                        status=status,
                        eligible=not cooling and not busy,
                        busy=busy,
                        cooling=cooling,
                        cooldown_until=health.cooldown_until if cooling else 0.0,
                        last_error=health.last_error,
                        slow=health.slow_until > now,
                    )
                )
            eligible = [pair for pair in pairs if pair.eligible]
            healthy = sum(pair.status == "healthy" for pair in eligible)
            unknown = sum(pair.status == "unknown" for pair in eligible)
            models[model] = ModelHealthSnapshot(
                model=model,
                pairs=tuple(pairs),
                total_keys=len(self.keys),
                eligible_keys=len(eligible),
                busy_keys=sum(pair.busy for pair in pairs),
                cooling_keys=sum(pair.cooling for pair in pairs),
                healthy_keys=healthy,
                unknown_keys=unknown,
                retryable_keys=len(eligible) - healthy - unknown,
                slow=any(pair.slow for pair in pairs if not pair.cooling),
            )
        return SchedulerHealthSnapshot(
            models=models,
            total_keys=len(self.keys),
            model_order=self._model_order(models),
        )
