from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SearchMetrics:
    """Runtime metrics captured during a single algorithm run."""

    nodes_expanded: int = 0
    max_frontier_size: int = 0
    path_length: int = 0
    path_cost: float = 0.0
    is_optimal: bool = False
    started_ns: int = 0
    ended_ns: int = 0

    @property
    def elapsed_ms(self) -> float:
        if self.started_ns == 0 or self.ended_ns == 0:
            return 0.0
        return (self.ended_ns - self.started_ns) / 1_000_000.0

    def copy(self) -> "SearchMetrics":
        return SearchMetrics(
            nodes_expanded=self.nodes_expanded,
            max_frontier_size=self.max_frontier_size,
            path_length=self.path_length,
            path_cost=self.path_cost,
            is_optimal=self.is_optimal,
            started_ns=self.started_ns,
            ended_ns=self.ended_ns,
        )
