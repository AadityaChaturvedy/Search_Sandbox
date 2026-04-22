from __future__ import annotations

import heapq
from collections import deque
from typing import Deque, Optional, Set

from search_sandbox.core import GridState, Position


def shortest_path_length(grid: GridState) -> Optional[int]:
    """Return shortest path length in steps using BFS, or None if unreachable."""
    if grid.start is None or grid.goal is None:
        return None

    start = grid.start
    goal = grid.goal

    if start == goal:
        return 0

    frontier: Deque[tuple[Position, int]] = deque([(start, 0)])
    visited: Set[Position] = {start}

    while frontier:
        current, depth = frontier.popleft()
        for nxt in grid.neighbors(current):
            if nxt in visited:
                continue
            if nxt == goal:
                return depth + 1
            visited.add(nxt)
            frontier.append((nxt, depth + 1))

    return None


def shortest_path_cost(grid: GridState) -> Optional[float]:
    """Return minimum movement cost using Dijkstra, or None if unreachable."""
    if grid.start is None or grid.goal is None:
        return None

    start = grid.start
    goal = grid.goal

    if start == goal:
        return 0.0

    distances: dict[Position, float] = {start: 0.0}
    closed: Set[Position] = set()
    heap: list[tuple[float, Position]] = [(0.0, start)]

    while heap:
        dist, current = heapq.heappop(heap)
        if current in closed:
            continue
        closed.add(current)

        if current == goal:
            return round(dist, 3)

        for nxt in grid.neighbors(current):
            if nxt in closed:
                continue
            nd = dist + grid.movement_cost(current, nxt)
            old = distances.get(nxt)
            if old is None or nd < old:
                distances[nxt] = nd
                heapq.heappush(heap, (nd, nxt))

    return None
