from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from incidentzero.model.errors import TransientModelError

T = TypeVar("T")


class RetryPolicy:
    def __init__(
        self,
        max_attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 4.0,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.sleeper = sleeper

    def call_model(
        self,
        fn: Callable[[], T],
        on_retry: Callable[[int, float, Exception], None] | None = None,
    ) -> T:
        """Bounded retry with exponential backoff for TransientModelError only."""
        last_exc: TransientModelError | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                return fn()
            except TransientModelError as exc:
                last_exc = exc
                if attempt >= self.max_attempts:
                    raise
                delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                if on_retry is not None:
                    on_retry(attempt, delay, exc)
                self.sleeper(delay)
        assert last_exc is not None
        raise last_exc
