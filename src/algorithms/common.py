from __future__ import annotations

from typing import Dict, List

from search_sandbox.core import GridState, Position


def reconstruct_path(
    came_from: Dict[Position, Position],
    start: Position,
    goal: Position,
) -> List[Position]:
    if goal == start:
        return [start]

    path: List[Position] = [goal]
    current = goal

    while current != start:
        if current not in came_from:
            return []
        current = came_from[current]
        path.append(current)

    path.reverse()
    return path


def compute_path_cost(grid: GridState, path: List[Position]) -> float:
    if len(path) <= 1:
        return 0.0

    total = 0.0
    for idx in range(1, len(path)):
        total += grid.movement_cost(path[idx - 1], path[idx])
    return round(total, 3)
