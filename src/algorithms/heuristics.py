from __future__ import annotations

from math import sqrt
from typing import Callable

from search_sandbox.core import Position


def manhattan_distance(a: Position, b: Position) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean_distance(a: Position, b: Position) -> float:
    dr = a[0] - b[0]
    dc = a[1] - b[1]
    return sqrt(dr * dr + dc * dc)


def chebyshev_distance(a: Position, b: Position) -> float:
    return float(max(abs(a[0] - b[0]), abs(a[1] - b[1])))


def octile_distance(a: Position, b: Position) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (sqrt(2.0) - 2.0) * min(dx, dy)


def get_heuristic(name: str) -> Callable[[Position, Position], float]:
    key = name.strip().lower()
    if key == "manhattan":
        return manhattan_distance
    if key == "euclidean":
        return euclidean_distance
    if key == "chebyshev":
        return chebyshev_distance
    if key == "octile":
        return octile_distance
    raise ValueError("Unknown heuristic. Use Manhattan, Euclidean, Chebyshev, or Octile")
