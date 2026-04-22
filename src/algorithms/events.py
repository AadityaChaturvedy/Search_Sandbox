from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, Set

from search_sandbox.core import Position, SearchMark

from .metrics import SearchMetrics


class SearchStatus(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"


@dataclass(slots=True)
class SearchStep:
    """Per-tick state delta consumed by the visualizer."""

    algorithm: str
    step_index: int
    status: SearchStatus
    current: Position | None = None
    frontier: Set[Position] = field(default_factory=set)
    added_to_frontier: Set[Position] = field(default_factory=set)
    expanded: Set[Position] = field(default_factory=set)
    path: Set[Position] = field(default_factory=set)
    frontier_size: int = 0
    metrics: SearchMetrics = field(default_factory=SearchMetrics)

    def to_marks(self) -> Dict[SearchMark, Iterable[Position]]:
        marks: Dict[SearchMark, Iterable[Position]] = {}
        marks[SearchMark.FRONTIER] = self.frontier
        if self.expanded:
            marks[SearchMark.EXPLORED] = self.expanded
        if self.path:
            marks[SearchMark.PATH] = self.path
        return marks

    @property
    def done(self) -> bool:
        return self.status in {SearchStatus.SUCCESS, SearchStatus.FAILURE}
