from __future__ import annotations

from time import perf_counter_ns
from typing import Dict, Iterator, Set

from search_sandbox.core import GridState, Position, Queue

from .common import compute_path_cost, reconstruct_path
from .events import SearchStatus, SearchStep
from .metrics import SearchMetrics


def bfs_steps(grid: GridState) -> Iterator[SearchStep]:
    """Yield BFS execution snapshots one expansion at a time."""
    if grid.start is None or grid.goal is None:
        raise ValueError("Grid must have both start and goal set")

    start = grid.start
    goal = grid.goal

    frontier = Queue[Position]([start])
    frontier_set: Set[Position] = {start}
    visited: Set[Position] = {start}
    came_from: Dict[Position, Position] = {}

    step_index = 0
    metrics = SearchMetrics(started_ns=perf_counter_ns(), max_frontier_size=1)

    while not frontier.is_empty():
        current = frontier.dequeue()
        frontier_set.discard(current)

        metrics.nodes_expanded += 1
        newly_added: Set[Position] = set()

        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            metrics.path_length = max(0, len(path) - 1)
            metrics.path_cost = compute_path_cost(grid, path)
            metrics.is_optimal = grid.has_uniform_step_cost()
            metrics.ended_ns = perf_counter_ns()

            yield SearchStep(
                algorithm="BFS",
                step_index=step_index,
                status=SearchStatus.SUCCESS,
                current=current,
                frontier=set(frontier_set),
                expanded={current},
                path=set(path),
                frontier_size=len(frontier),
                metrics=metrics.copy(),
            )
            return

        for neighbor in grid.neighbors(current):
            if neighbor in visited or neighbor in frontier_set:
                continue
            visited.add(neighbor)
            came_from[neighbor] = current
            frontier.enqueue(neighbor)
            frontier_set.add(neighbor)
            newly_added.add(neighbor)

        metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        yield SearchStep(
            algorithm="BFS",
            step_index=step_index,
            status=SearchStatus.RUNNING,
            current=current,
            frontier=set(frontier_set),
            added_to_frontier=newly_added,
            expanded={current},
            frontier_size=len(frontier),
            metrics=metrics.copy(),
        )
        step_index += 1

    metrics.ended_ns = perf_counter_ns()
    metrics.is_optimal = False

    yield SearchStep(
        algorithm="BFS",
        step_index=step_index,
        status=SearchStatus.FAILURE,
        frontier=set(),
        current=None,
        frontier_size=0,
        metrics=metrics.copy(),
    )
