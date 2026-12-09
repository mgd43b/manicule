"""Process-local authoring timings shared by the service, barrier and SQLite writer."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


@dataclass(frozen=True, slots=True)
class WriteTiming:
    operation: str
    stage: str
    blocker: str | None
    samples: int
    total_ms: float
    longest_ms: float
    in_flight: int
    oldest_ms: float


@dataclass(slots=True)
class _Totals:
    samples: int = 0
    total_ms: float = 0
    longest_ms: float = 0
    in_flight: int = 0
    oldest_ms: float = 0


@dataclass(eq=False, slots=True)
class _Span:
    operation: str
    stage: str
    started: float
    blocker: Callable[[], str | None]


_CURRENT: ContextVar[tuple[WriteTimings, str] | None] = ContextVar(
    "authoring_write_timing", default=None
)


class WriteTimings:
    """Aggregate by operation and stage, with no document or source identifiers."""

    def __init__(self) -> None:
        self._active: set[_Span] = set()
        self._totals: dict[tuple[str, str, str | None], _Totals] = {}

    @contextmanager
    def operation(self, name: str) -> Generator[None]:
        token = _CURRENT.set((self, name))
        try:
            with timed_write_stage("end_to_end"):
                yield
        finally:
            _CURRENT.reset(token)

    @contextmanager
    def record(
        self, operation: str, stage: str, blocker: Callable[[], str | None]
    ) -> Generator[None]:
        span = _Span(operation, stage, monotonic(), blocker)
        initial = blocker()
        self._active.add(span)
        try:
            yield
        finally:
            self._active.remove(span)
            elapsed = (monotonic() - span.started) * 1000
            totals = self._totals.setdefault((operation, stage, initial), _Totals())
            totals.samples += 1
            totals.total_ms += elapsed
            totals.longest_ms = max(totals.longest_ms, elapsed)

    def snapshot(self) -> list[WriteTiming]:
        now = monotonic()
        rows = {
            key: _Totals(value.samples, value.total_ms, value.longest_ms)
            for key, value in self._totals.items()
        }
        for span in self._active:
            totals = rows.setdefault((span.operation, span.stage, span.blocker()), _Totals())
            totals.in_flight += 1
            totals.oldest_ms = max(totals.oldest_ms, (now - span.started) * 1000)
        return [
            WriteTiming(
                operation,
                stage,
                blocker,
                row.samples,
                row.total_ms,
                row.longest_ms,
                row.in_flight,
                row.oldest_ms,
            )
            for (operation, stage, blocker), row in sorted(
                rows.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or "")
            )
        ]


def current_write_operation() -> str | None:
    current = _CURRENT.get()
    return None if current is None else current[1]


@contextmanager
def timed_write_stage(
    stage: str, *, blocker: Callable[[], str | None] = lambda: None
) -> Generator[None]:
    current = _CURRENT.get()
    if current is None:
        yield
        return
    timings, operation = current
    with timings.record(operation, stage, blocker):
        yield
