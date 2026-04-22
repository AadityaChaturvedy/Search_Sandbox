from __future__ import annotations

from time import perf_counter_ns
from typing import Dict, Iterator, Set, Tuple

from search_sandbox.core import GridState, Position, Stack

from .common import compute_path_cost, reconstruct_path
from .events import SearchStatus, SearchStep
from .metrics import SearchMetrics


def iterative_deepening_dfs_steps(
    grid: GridState,
    max_depth: int = 80,
) -> Iterator[SearchStep]:
    """Yield IDDFS snapshots one expansion at a time across depth iterations."""
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    if grid.start is None or grid.goal is None:
        raise ValueError("Grid must have both start and goal set")

    start = grid.start
    goal = grid.goal

    step_index = 0
    metrics = SearchMetrics(started_ns=perf_counter_ns(), max_frontier_size=1)

    for depth_limit in range(max_depth + 1):
        frontier = Stack[Tuple[Position, int]]([(start, 0)])
        frontier_set: Set[Position] = {start}

        best_depth_seen: Dict[Position, int] = {start: 0}
        came_from: Dict[Position, Position] = {}

        while not frontier.is_empty():
            current, depth = frontier.pop()
            frontier_set.discard(current)
            metrics.nodes_expanded += 1

            if current == goal:
                path = reconstruct_path(came_from, start, goal)
                metrics.path_length = max(0, len(path) - 1)
                metrics.path_cost = compute_path_cost(grid, path)
                metrics.is_optimal = False
                metrics.ended_ns = perf_counter_ns()

                yield SearchStep(
                    algorithm=f"IDDFS (limit={depth_limit})",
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

            newly_added: Set[Position] = set()
            if depth < depth_limit:
                for neighbor in reversed(grid.neighbors(current)):
                    next_depth = depth + 1
                    prev_best = best_depth_seen.get(neighbor)
                    if prev_best is not None and prev_best <= next_depth:
                        continue

                    best_depth_seen[neighbor] = next_depth
                    came_from[neighbor] = current
                    frontier.push((neighbor, next_depth))
                    frontier_set.add(neighbor)
                    newly_added.add(neighbor)

            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

            yield SearchStep(
                algorithm=f"IDDFS (limit={depth_limit})",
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
        algorithm=f"IDDFS (max={max_depth})",
        step_index=step_index,
        status=SearchStatus.FAILURE,
        frontier=set(),
        frontier_size=0,
        metrics=metrics.copy(),
    )
