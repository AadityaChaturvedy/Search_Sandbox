from __future__ import annotations

from typing import Iterator, Optional

from search_sandbox.core import GridState

from .events import SearchStep


class StepExecutionEngine:
    """UI-agnostic stepping engine suitable for PyQt timer callbacks."""

    def __init__(self, grid: GridState, step_iterator: Iterator[SearchStep]) -> None:
        self._grid = grid
        self._iterator = step_iterator
        self._last_step: Optional[SearchStep] = None

    @property
    def last_step(self) -> Optional[SearchStep]:
        return self._last_step

    @property
    def is_done(self) -> bool:
        return self._last_step.done if self._last_step else False

    def step(self) -> Optional[SearchStep]:
        if self.is_done:
            return self._last_step

        try:
            next_step = next(self._iterator)
        except StopIteration:
            return self._last_step

        self._grid.apply_marks(next_step.to_marks())
        self._last_step = next_step
        return next_step
