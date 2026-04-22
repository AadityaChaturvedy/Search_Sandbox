from __future__ import annotations

import importlib
from typing import Iterator, Optional

try:
    _qtcore = importlib.import_module("PyQt6.QtCore")
except ModuleNotFoundError as exc:
    raise ImportError(
        "PyQt6 is required for PyQtSearchController. Install with: pip install PyQt6"
    ) from exc

QObject = _qtcore.QObject
QTimer = _qtcore.QTimer
pyqtSignal = _qtcore.pyqtSignal

from search_sandbox.algorithms import SearchStep, StepExecutionEngine
from search_sandbox.core import GridState


class PyQtSearchController(QObject):
    """PyQt controller for Step / Play / Pause orchestration."""

    step_emitted = pyqtSignal(object)
    finished = pyqtSignal(object)

    def __init__(self, grid: GridState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._grid = grid
        self._engine: Optional[StepExecutionEngine] = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)

    @property
    def engine(self) -> Optional[StepExecutionEngine]:
        return self._engine

    def load_iterator(self, step_iterator: Iterator[SearchStep]) -> None:
        self.pause()
        self._grid.reset_search_marks()
        self._engine = StepExecutionEngine(self._grid, step_iterator)

    def play(self, interval_ms: int = 40) -> None:
        if self._engine is None or self._engine.is_done:
            return
        self._timer.setInterval(max(1, interval_ms))
        self._timer.start()

    def pause(self) -> None:
        self._timer.stop()

    def step_once(self) -> Optional[SearchStep]:
        if self._engine is None:
            return None

        step = self._engine.step()
        if step is None:
            return None

        self.step_emitted.emit(step)

        if step.done:
            self.pause()
            self.finished.emit(step)

        return step

    def _on_tick(self) -> None:
        self.step_once()
