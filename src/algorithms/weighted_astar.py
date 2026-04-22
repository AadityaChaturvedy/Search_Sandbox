from __future__ import annotations

from time import perf_counter_ns
from typing import Dict, Iterator, Set

from search_sandbox.core import GridState, Position, PriorityQueue

from .common import compute_path_cost, reconstruct_path
from .events import SearchStatus, SearchStep
from .heuristics import get_heuristic
from .metrics import SearchMetrics


def weighted_astar_steps(
    grid: GridState,
    weight: float = 1.5,
    heuristic: str = "Manhattan",
) -> Iterator[SearchStep]:
    """Yield Weighted A* snapshots one expansion at a time."""
    if weight <= 0:
        raise ValueError("weight must be > 0")
    if grid.start is None or grid.goal is None:
        raise ValueError("Grid must have both start and goal set")

    start = grid.start
    goal = grid.goal
    heuristic_fn = get_heuristic(heuristic)

    frontier = PriorityQueue[Position]()
    frontier.push(start, priority=weight * heuristic_fn(start, goal))

    open_set: Set[Position] = {start}
    closed_set: Set[Position] = set()
    g_score: Dict[Position, float] = {start: 0.0}
    came_from: Dict[Position, Position] = {}

    step_index = 0
    metrics = SearchMetrics(started_ns=perf_counter_ns(), max_frontier_size=1)

    while not frontier.is_empty():
        current = frontier.pop()

        if current in closed_set:
            continue

        open_set.discard(current)
        closed_set.add(current)
        metrics.nodes_expanded += 1

        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            metrics.path_length = max(0, len(path) - 1)
            metrics.path_cost = compute_path_cost(grid, path)
            metrics.is_optimal = False
            metrics.ended_ns = perf_counter_ns()

            yield SearchStep(
                algorithm=f"Weighted A* (w={weight:.2f})",
                step_index=step_index,
                status=SearchStatus.SUCCESS,
                current=current,
                frontier=set(open_set),
                expanded={current},
                path=set(path),
                frontier_size=len(open_set),
                metrics=metrics.copy(),
            )
            return

        newly_added: Set[Position] = set()
        current_g = g_score[current]

        for neighbor in grid.neighbors(current):
            if neighbor in closed_set:
                continue

            tentative_g = current_g + grid.movement_cost(current, neighbor)
            old_g = g_score.get(neighbor)
            if old_g is not None and tentative_g >= old_g:
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            f_score = tentative_g + (weight * heuristic_fn(neighbor, goal))
            frontier.push(neighbor, priority=f_score)

            if neighbor not in open_set:
                open_set.add(neighbor)
                newly_added.add(neighbor)

        metrics.max_frontier_size = max(metrics.max_frontier_size, len(open_set))

        yield SearchStep(
            algorithm=f"Weighted A* (w={weight:.2f})",
            step_index=step_index,
            status=SearchStatus.RUNNING,
            current=current,
            frontier=set(open_set),
            added_to_frontier=newly_added,
            expanded={current},
            frontier_size=len(open_set),
            metrics=metrics.copy(),
        )
        step_index += 1

    metrics.ended_ns = perf_counter_ns()
    metrics.is_optimal = False

    yield SearchStep(
        algorithm=f"Weighted A* (w={weight:.2f})",
        step_index=step_index,
        status=SearchStatus.FAILURE,
        frontier=set(),
        frontier_size=0,
        metrics=metrics.copy(),
    )
