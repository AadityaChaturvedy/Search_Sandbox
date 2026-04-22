from __future__ import annotations

from time import perf_counter_ns
from typing import Dict, Iterator, Set

from search_sandbox.core import GridState, Position, PriorityQueue

from .common import compute_path_cost, reconstruct_path
from .events import SearchStatus, SearchStep
from .heuristics import get_heuristic
from .metrics import SearchMetrics


def greedy_best_first_steps(
    grid: GridState,
    heuristic: str = "Manhattan",
) -> Iterator[SearchStep]:
    """Yield Greedy Best-First snapshots using selected heuristic only."""
    if grid.start is None or grid.goal is None:
        raise ValueError("Grid must have both start and goal set")

    start = grid.start
    goal = grid.goal
    heuristic_fn = get_heuristic(heuristic)

    frontier = PriorityQueue[Position]()
    frontier.push(start, priority=heuristic_fn(start, goal))

    frontier_set: Set[Position] = {start}
    visited: Set[Position] = set()
    came_from: Dict[Position, Position] = {}

    step_index = 0
    metrics = SearchMetrics(started_ns=perf_counter_ns(), max_frontier_size=1)

    while not frontier.is_empty():
        current = frontier.pop()
        frontier_set.discard(current)

        if current in visited:
            continue

        visited.add(current)
        metrics.nodes_expanded += 1

        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            metrics.path_length = max(0, len(path) - 1)
            metrics.path_cost = compute_path_cost(grid, path)
            metrics.is_optimal = False
            metrics.ended_ns = perf_counter_ns()

            yield SearchStep(
                algorithm="Greedy Best-First",
                step_index=step_index,
                status=SearchStatus.SUCCESS,
                current=current,
                frontier=set(frontier_set),
                expanded={current},
                path=set(path),
                frontier_size=len(frontier_set),
                metrics=metrics.copy(),
            )
            return

        newly_added: Set[Position] = set()

        for neighbor in grid.neighbors(current):
            if neighbor in visited or neighbor in frontier_set:
                continue
            came_from[neighbor] = current
            frontier.push(neighbor, priority=heuristic_fn(neighbor, goal))
            frontier_set.add(neighbor)
            newly_added.add(neighbor)

        metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier_set))

        yield SearchStep(
            algorithm="Greedy Best-First",
            step_index=step_index,
            status=SearchStatus.RUNNING,
            current=current,
            frontier=set(frontier_set),
            added_to_frontier=newly_added,
            expanded={current},
            frontier_size=len(frontier_set),
            metrics=metrics.copy(),
        )
        step_index += 1

    metrics.ended_ns = perf_counter_ns()
    metrics.is_optimal = False

    yield SearchStep(
        algorithm="Greedy Best-First",
        step_index=step_index,
        status=SearchStatus.FAILURE,
        frontier=set(),
        frontier_size=0,
        metrics=metrics.copy(),
    )
