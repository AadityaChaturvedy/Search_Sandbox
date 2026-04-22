from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

Position = Tuple[int, int]


@dataclass(frozen=True, slots=True)
class NodeRecord:
    """A search node snapshot used by algorithms and benchmarking."""

    position: Position
    parent: Optional[Position] = None
    g_cost: int = 0
    h_cost: int = 0

    @property
    def f_cost(self) -> int:
        return self.g_cost + self.h_cost
