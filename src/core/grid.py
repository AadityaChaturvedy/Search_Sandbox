from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import sqrt
from random import Random
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple

from .enums import SearchMark, TileType
from .node import Position


@dataclass(slots=True)
class GridSnapshot:
    """Serializable read model for UI rendering or logging."""

    rows: int
    cols: int
    tiles: List[List[TileType]]
    start: Optional[Position]
    goal: Optional[Position]
    terrain_costs: List[List[float]]
    frontier: Set[Position]
    explored: Set[Position]
    path: Set[Position]


class GridState:
    """Grid model decoupled from UI and algorithm implementations."""

    def __init__(self, rows: int, cols: int) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("Grid dimensions must be positive")

        self.rows = rows
        self.cols = cols
        self._tiles: List[List[TileType]] = [
            [TileType.UNEXPLORED for _ in range(cols)] for _ in range(rows)
        ]

        self.start: Optional[Position] = None
        self.goal: Optional[Position] = None

        self.allow_diagonal_movement = False
        self.prevent_corner_cutting = True
        self._terrain_costs: List[List[float]] = [
            [1.0 for _ in range(cols)] for _ in range(rows)
        ]

        self.frontier: Set[Position] = set()
        self.explored: Set[Position] = set()
        self.path: Set[Position] = set()

    def in_bounds(self, pos: Position) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get_tile(self, pos: Position) -> TileType:
        if not self.in_bounds(pos):
            raise IndexError(f"Position out of bounds: {pos}")
        r, c = pos
        return self._tiles[r][c]

    def set_tile(self, pos: Position, tile: TileType) -> None:
        if not self.in_bounds(pos):
            raise IndexError(f"Position out of bounds: {pos}")

        r, c = pos
        self._tiles[r][c] = tile
        if tile == TileType.WALL:
            self._terrain_costs[r][c] = 1.0

        if tile == TileType.START:
            self._set_unique_anchor("start", pos)
        elif tile == TileType.GOAL:
            self._set_unique_anchor("goal", pos)
        else:
            if self.start == pos:
                self.start = None
            if self.goal == pos:
                self.goal = None

    def set_diagonal_movement(
        self,
        enabled: bool,
        prevent_corner_cutting: bool = True,
    ) -> None:
        self.allow_diagonal_movement = enabled
        self.prevent_corner_cutting = prevent_corner_cutting

    def set_terrain_cost(self, pos: Position, cost: float) -> None:
        if not self.in_bounds(pos):
            raise IndexError(f"Position out of bounds: {pos}")
        if cost <= 0:
            raise ValueError("Terrain cost must be > 0")
        self._terrain_costs[pos[0]][pos[1]] = float(cost)

    def get_terrain_cost(self, pos: Position) -> float:
        if not self.in_bounds(pos):
            raise IndexError(f"Position out of bounds: {pos}")
        return self._terrain_costs[pos[0]][pos[1]]

    def set_start(self, pos: Position) -> None:
        self._set_unique_anchor("start", pos)

    def set_goal(self, pos: Position) -> None:
        self._set_unique_anchor("goal", pos)

    def is_walkable(self, pos: Position) -> bool:
        return self.get_tile(pos) != TileType.WALL

    def neighbors_4(self, pos: Position) -> List[Position]:
        r, c = pos
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        valid: List[Position] = []
        for nxt in candidates:
            if self.in_bounds(nxt) and self.is_walkable(nxt):
                valid.append(nxt)
        return valid

    def neighbors(self, pos: Position) -> List[Position]:
        if not self.allow_diagonal_movement:
            return self.neighbors_4(pos)

        r, c = pos
        candidates = [
            (r - 1, c),
            (r + 1, c),
            (r, c - 1),
            (r, c + 1),
            (r - 1, c - 1),
            (r - 1, c + 1),
            (r + 1, c - 1),
            (r + 1, c + 1),
        ]

        valid: List[Position] = []
        for nxt in candidates:
            if not self.in_bounds(nxt) or not self.is_walkable(nxt):
                continue

            dr = nxt[0] - r
            dc = nxt[1] - c
            if (
                self.prevent_corner_cutting
                and abs(dr) == 1
                and abs(dc) == 1
                and (not self.is_walkable((r + dr, c)) or not self.is_walkable((r, c + dc)))
            ):
                continue

            valid.append(nxt)

        return valid

    def movement_cost(self, current: Position, nxt: Position) -> float:
        dr = abs(nxt[0] - current[0])
        dc = abs(nxt[1] - current[1])
        step = sqrt(2.0) if dr == 1 and dc == 1 else 1.0
        return step * self.get_terrain_cost(nxt)

    def has_uniform_step_cost(self) -> bool:
        if self.allow_diagonal_movement:
            return False
        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                if self.is_walkable(pos) and abs(self._terrain_costs[r][c] - 1.0) > 1e-9:
                    return False
        return True

    def clear_obstacles(self) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                if pos != self.start and pos != self.goal:
                    if self._tiles[r][c] == TileType.WALL:
                        self._tiles[r][c] = TileType.UNEXPLORED

    def clear(self) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                self._tiles[r][c] = TileType.UNEXPLORED
                self._terrain_costs[r][c] = 1.0
        self.start = None
        self.goal = None
        self.reset_search_marks()

    def reset_search_marks(self) -> None:
        self.frontier.clear()
        self.explored.clear()
        self.path.clear()

    def mark_frontier(self, positions: Iterable[Position]) -> None:
        self.frontier = {pos for pos in positions if self.in_bounds(pos)}

    def mark_explored(self, positions: Iterable[Position]) -> None:
        for pos in positions:
            if self.in_bounds(pos):
                self.explored.add(pos)

    def mark_path(self, positions: Iterable[Position]) -> None:
        for pos in positions:
            if self.in_bounds(pos):
                self.path.add(pos)

    def apply_marks(self, marks: Dict[SearchMark, Iterable[Position]]) -> None:
        """Batch-apply algorithm marks for a single visualizer step."""
        if SearchMark.FRONTIER in marks:
            self.mark_frontier(marks[SearchMark.FRONTIER])
        if SearchMark.EXPLORED in marks:
            self.mark_explored(marks[SearchMark.EXPLORED])
        if SearchMark.PATH in marks:
            self.mark_path(marks[SearchMark.PATH])

    def snapshot(self) -> GridSnapshot:
        return GridSnapshot(
            rows=self.rows,
            cols=self.cols,
            tiles=[row.copy() for row in self._tiles],
            start=self.start,
            goal=self.goal,
            terrain_costs=[row.copy() for row in self._terrain_costs],
            frontier=set(self.frontier),
            explored=set(self.explored),
            path=set(self.path),
        )

    def generate_random_obstacles(
        self,
        density: float = 0.25,
        seed: Optional[int] = None,
    ) -> None:
        """Simple maze-like random obstacle generator."""
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be in [0.0, 1.0]")

        rng = Random(seed)
        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                if pos == self.start or pos == self.goal:
                    continue
                self._tiles[r][c] = (
                    TileType.WALL if rng.random() < density else TileType.UNEXPLORED
                )

        self.generate_weighted_terrain(seed=seed)

    def generate_procedural_walls(
        self,
        spacing: int = 3,
        gap_every: int = 4,
        seed: Optional[int] = None,
    ) -> None:
        """Procedural wall bands with periodic random gaps."""
        if spacing < 2:
            raise ValueError("spacing must be >= 2")
        if gap_every < 2:
            raise ValueError("gap_every must be >= 2")

        rng = Random(seed)

        for r in range(1, self.rows - 1):
            if r % spacing != 0:
                continue
            gap_col = rng.randrange(1, self.cols - 1)
            for c in range(1, self.cols - 1):
                pos = (r, c)
                if pos == self.start or pos == self.goal:
                    continue
                if c == gap_col or (c % gap_every == 0 and rng.random() < 0.3):
                    self._tiles[r][c] = TileType.UNEXPLORED
                else:
                    self._tiles[r][c] = TileType.WALL

        self.generate_weighted_terrain(seed=seed)

    def generate_perfect_maze(
        self,
        seed: Optional[int] = None,
        branch_mix: float = 0.45,
        loop_chance: float = 0.08,
    ) -> None:
        """Generate a complex connected maze and auto-place start/goal."""
        if not 0.0 <= branch_mix <= 1.0:
            raise ValueError("branch_mix must be in [0.0, 1.0]")
        if not 0.0 <= loop_chance <= 1.0:
            raise ValueError("loop_chance must be in [0.0, 1.0]")

        rng = Random(seed)
        self.reset_search_marks()

        if self.rows < 3 or self.cols < 3:
            self.clear()
            self.set_start((0, 0))
            self.set_goal((self.rows - 1, self.cols - 1))
            return

        # Start from an all-wall board, then carve odd-index cells.
        for r in range(self.rows):
            for c in range(self.cols):
                self._tiles[r][c] = TileType.WALL

        start_cell = self._normalized_odd_cell((1, 1))
        active: List[Position] = [start_cell]
        visited: Set[Position] = {start_cell}
        self._tiles[start_cell[0]][start_cell[1]] = TileType.UNEXPLORED

        # Growing-tree variant: mix newest-cell and random-cell expansion for complexity.
        while active:
            if rng.random() < branch_mix:
                idx = rng.randrange(len(active))
            else:
                idx = len(active) - 1

            current = active[idx]
            neighbors: List[Tuple[Position, Position]] = []

            for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
                nr, nc = current[0] + dr, current[1] + dc
                if not self._is_inner_cell((nr, nc)):
                    continue
                nxt = (nr, nc)
                if nxt in visited:
                    continue
                wall_between = (current[0] + dr // 2, current[1] + dc // 2)
                neighbors.append((nxt, wall_between))

            if not neighbors:
                active.pop(idx)
                continue

            nxt, between = rng.choice(neighbors)
            visited.add(nxt)
            self._tiles[between[0]][between[1]] = TileType.UNEXPLORED
            self._tiles[nxt[0]][nxt[1]] = TileType.UNEXPLORED
            active.append(nxt)

        # Carve a small number of extra openings to introduce loops and increase branching.
        for r in range(1, self.rows - 1):
            for c in range(1, self.cols - 1):
                if self._tiles[r][c] != TileType.WALL:
                    continue

                vertical_open = (
                    self._tiles[r - 1][c] != TileType.WALL
                    and self._tiles[r + 1][c] != TileType.WALL
                )
                horizontal_open = (
                    self._tiles[r][c - 1] != TileType.WALL
                    and self._tiles[r][c + 1] != TileType.WALL
                )

                if (vertical_open or horizontal_open) and rng.random() < loop_chance:
                    self._tiles[r][c] = TileType.UNEXPLORED

        anchor, _ = self._farthest_walkable(start_cell)
        opposite, _ = self._farthest_walkable(anchor)

        self.start = None
        self.goal = None
        self.set_start(anchor)
        self.set_goal(opposite)
        self.generate_weighted_terrain(seed=seed)

    def generate_weighted_terrain(
        self,
        seed: Optional[int] = None,
        low: float = 1.0,
        high: float = 5.0,
        roughness: float = 0.35,
    ) -> None:
        if low <= 0 or high < low:
            raise ValueError("Terrain bounds must satisfy 0 < low <= high")
        if not 0.0 <= roughness <= 1.0:
            raise ValueError("roughness must be in [0.0, 1.0]")

        rng = Random(seed)
        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                if not self.is_walkable(pos):
                    self._terrain_costs[r][c] = 1.0
                    continue

                if pos == self.start or pos == self.goal:
                    self._terrain_costs[r][c] = 1.0
                    continue

                if rng.random() < roughness:
                    self._terrain_costs[r][c] = round(rng.uniform(low, high), 2)
                else:
                    self._terrain_costs[r][c] = 1.0

    def generate_maze_preset(self, preset: str, seed: Optional[int] = None) -> None:
        preset_norm = preset.strip().lower()

        if preset_norm == "sparse":
            self.generate_perfect_maze(seed=seed, branch_mix=0.88, loop_chance=0.3)
            self.generate_weighted_terrain(seed=seed, low=1.0, high=3.0, roughness=0.2)
            return

        if preset_norm in {"corridor-heavy", "corridor_heavy", "corridor"}:
            self.generate_perfect_maze(seed=seed, branch_mix=0.18, loop_chance=0.05)
            self.generate_weighted_terrain(seed=seed, low=1.0, high=4.0, roughness=0.45)
            return

        if preset_norm in {"loop-heavy", "loop_heavy", "loops"}:
            self.generate_perfect_maze(seed=seed, branch_mix=0.72, loop_chance=0.32)
            self.generate_weighted_terrain(seed=seed, low=1.0, high=6.0, roughness=0.55)
            return

        raise ValueError("Unknown maze preset. Use sparse, corridor-heavy, or loop-heavy")

    def _set_unique_anchor(self, kind: str, pos: Position) -> None:
        if not self.in_bounds(pos):
            raise IndexError(f"Position out of bounds: {pos}")

        if kind == "start":
            prev = self.start
            if self.goal == pos:
                self.goal = None
            self.start = pos
            self._tiles[pos[0]][pos[1]] = TileType.START
            if prev and prev != pos and self._tiles[prev[0]][prev[1]] == TileType.START:
                self._tiles[prev[0]][prev[1]] = TileType.UNEXPLORED
        elif kind == "goal":
            prev = self.goal
            if self.start == pos:
                self.start = None
            self.goal = pos
            self._tiles[pos[0]][pos[1]] = TileType.GOAL
            if prev and prev != pos and self._tiles[prev[0]][prev[1]] == TileType.GOAL:
                self._tiles[prev[0]][prev[1]] = TileType.UNEXPLORED
        else:
            raise ValueError("kind must be 'start' or 'goal'")

    def _normalized_odd_cell(self, pos: Position) -> Position:
        r, c = pos
        if r % 2 == 0:
            r += 1
        if c % 2 == 0:
            c += 1
        r = min(max(1, r), self.rows - 2)
        c = min(max(1, c), self.cols - 2)
        return (r, c)

    def _is_inner_cell(self, pos: Position) -> bool:
        r, c = pos
        return 1 <= r < self.rows - 1 and 1 <= c < self.cols - 1

    def _farthest_walkable(self, source: Position) -> Tuple[Position, int]:
        queue: Deque[Tuple[Position, int]] = deque([(source, 0)])
        visited: Set[Position] = {source}
        farthest = source
        farthest_dist = 0

        while queue:
            current, dist = queue.popleft()
            if dist > farthest_dist:
                farthest = current
                farthest_dist = dist

            for nxt in self.neighbors_4(current):
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, dist + 1))

        return farthest, farthest_dist
