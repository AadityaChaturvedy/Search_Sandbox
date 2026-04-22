from __future__ import annotations

from time import perf_counter_ns
from typing import Dict, Iterator, List, Optional, Set, Tuple

from search_sandbox.core import GridState, Position, Queue

from .common import compute_path_cost, reconstruct_path
from .events import SearchStatus, SearchStep
from .metrics import SearchMetrics


def _build_bidirectional_path(
    start: Position,
    goal: Position,
    meet: Position,
    came_from_start: Dict[Position, Position],
    came_from_goal: Dict[Position, Position],
) -> List[Position]:
    left = reconstruct_path(came_from_start, start, meet)

    right = [meet]
    cur = meet
    while cur != goal:
        nxt = came_from_goal.get(cur)
        if nxt is None:
            return []
        right.append(nxt)
        cur = nxt

    return left[:-1] + right


def bidirectional_bfs_steps(grid: GridState) -> Iterator[SearchStep]:
    """Yield Bidirectional BFS snapshots one expansion at a time."""
    if grid.start is None or grid.goal is None:
        raise ValueError("Grid must have both start and goal set")

    start = grid.start
    goal = grid.goal

    if start == goal:
        metrics = SearchMetrics(started_ns=perf_counter_ns(), ended_ns=perf_counter_ns())
        yield SearchStep(
            algorithm="Bidirectional BFS",
            step_index=0,
            status=SearchStatus.SUCCESS,
            current=start,
            frontier=set(),
            expanded={start},
            path={start},
            frontier_size=0,
            metrics=metrics,
        )
        return

    frontier_a = Queue[Position]([start])
    frontier_b = Queue[Position]([goal])

    frontier_a_set: Set[Position] = {start}
    frontier_b_set: Set[Position] = {goal}

    visited_a: Set[Position] = {start}
    visited_b: Set[Position] = {goal}

    came_from_a: Dict[Position, Position] = {}
    came_from_b: Dict[Position, Position] = {}

    step_index = 0
    metrics = SearchMetrics(started_ns=perf_counter_ns(), max_frontier_size=2)

    def expand_one_side(
        queue: Queue[Position],
        own_frontier: Set[Position],
        own_visited: Set[Position],
        other_visited: Set[Position],
        own_came_from: Dict[Position, Position],
    ) -> Tuple[Optional[Position], Position, Set[Position]]:
        current = queue.dequeue()
        own_frontier.discard(current)

        newly_added: Set[Position] = set()
        meeting: Optional[Position] = None

        for nxt in grid.neighbors(current):
            if nxt in own_visited:
                continue

            own_visited.add(nxt)
            own_came_from[nxt] = current
            queue.enqueue(nxt)
            own_frontier.add(nxt)
            newly_added.add(nxt)

            if nxt in other_visited:
                meeting = nxt
                break

        return meeting, current, newly_added

    while not frontier_a.is_empty() and not frontier_b.is_empty():
        expand_from_start = len(frontier_a_set) <= len(frontier_b_set)

        if expand_from_start:
            meeting, current, newly_added = expand_one_side(
                frontier_a,
                frontier_a_set,
                visited_a,
                visited_b,
                came_from_a,
            )
        else:
            meeting, current, newly_added = expand_one_side(
                frontier_b,
                frontier_b_set,
                visited_b,
                visited_a,
                came_from_b,
            )

        metrics.nodes_expanded += 1
        metrics.max_frontier_size = max(
            metrics.max_frontier_size,
            len(frontier_a_set) + len(frontier_b_set),
        )

        if meeting is not None:
            path = _build_bidirectional_path(start, goal, meeting, came_from_a, came_from_b)
            metrics.path_length = max(0, len(path) - 1)
            metrics.path_cost = compute_path_cost(grid, path)
            metrics.is_optimal = grid.has_uniform_step_cost()
            metrics.ended_ns = perf_counter_ns()

            yield SearchStep(
                algorithm="Bidirectional BFS",
                step_index=step_index,
                status=SearchStatus.SUCCESS,
                current=current,
                frontier=set(frontier_a_set | frontier_b_set),
                added_to_frontier=newly_added,
                expanded={current},
                path=set(path),
                frontier_size=len(frontier_a_set) + len(frontier_b_set),
                metrics=metrics.copy(),
            )
            return

        yield SearchStep(
            algorithm="Bidirectional BFS",
            step_index=step_index,
            status=SearchStatus.RUNNING,
            current=current,
            frontier=set(frontier_a_set | frontier_b_set),
            added_to_frontier=newly_added,
            expanded={current},
            frontier_size=len(frontier_a_set) + len(frontier_b_set),
            metrics=metrics.copy(),
        )
        step_index += 1

    metrics.ended_ns = perf_counter_ns()
    metrics.is_optimal = False

    yield SearchStep(
        algorithm="Bidirectional BFS",
        step_index=step_index,
        status=SearchStatus.FAILURE,
        frontier=set(),
        frontier_size=0,
        metrics=metrics.copy(),
    )
