from __future__ import annotations

from search_sandbox.algorithms import StepExecutionEngine, astar_steps, bfs_steps
from search_sandbox.core import GridState


def build_demo_grid() -> GridState:
    grid = GridState(rows=20, cols=30)
    grid.set_start((1, 1))
    grid.set_goal((18, 28))
    grid.generate_procedural_walls(spacing=3, gap_every=5, seed=7)
    return grid


def run_single_step_demo() -> None:
    grid = build_demo_grid()
    iterator = bfs_steps(grid)
    engine = StepExecutionEngine(grid, iterator)

    while not engine.is_done:
        step = engine.step()
        if step is None:
            break
        print(
            f"{step.algorithm} step={step.step_index} status={step.status.value} "
            f"expanded={len(step.expanded)} frontier={step.frontier_size} "
            f"nodes_expanded={step.metrics.nodes_expanded}"
        )


def run_astar_demo() -> None:
    grid = build_demo_grid()
    iterator = astar_steps(grid)
    engine = StepExecutionEngine(grid, iterator)

    while not engine.is_done:
        step = engine.step()
        if step is None:
            break

    if engine.last_step is not None:
        m = engine.last_step.metrics
        print(
            f"A* done={engine.last_step.done} "
            f"status={engine.last_step.status.value} "
            f"elapsed_ms={m.elapsed_ms:.3f} "
            f"nodes_expanded={m.nodes_expanded} "
            f"max_frontier={m.max_frontier_size} "
            f"path_len={m.path_length}"
        )


if __name__ == "__main__":
    run_single_step_demo()
    run_astar_demo()
