"""Shared generation deadline for provider retries, tools and fallback."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(slots=True)
class ProviderBudget:
    clock: Callable[[], float]
    deadline: float
    turn_timeout: float
    local_started: float | None = None

    def remaining(self) -> float:
        now = self.clock() if self.local_started is None else self.local_started
        return self.deadline - now

    def set_local(self, local: bool) -> None:
        if local and self.local_started is None:
            self.local_started = self.clock()
        elif not local and self.local_started is not None:
            self.deadline += max(0.0, self.clock() - self.local_started)
            self.local_started = None


_current: ContextVar[ProviderBudget | None] = ContextVar("provider_budget", default=None)


def current_budget() -> ProviderBudget | None:
    return _current.get()


@contextmanager
def bind_budget(budget: ProviderBudget):
    token = _current.set(budget)
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def provider_time(*, local: bool):
    """Pause for a local tool and resume for any generation it invokes."""
    budget = current_budget()
    if budget is None:
        yield None
        return
    was_local = budget.local_started is not None
    budget.set_local(local)
    try:
        yield budget
    finally:
        budget.set_local(was_local)
