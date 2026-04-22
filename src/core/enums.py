from __future__ import annotations

from enum import Enum


class TileType(str, Enum):
    """Static tile types that define the map itself."""

    UNEXPLORED = "unexplored"
    WALL = "wall"
    START = "start"
    GOAL = "goal"


class SearchMark(str, Enum):
    """Transient marks produced by search execution."""

    FRONTIER = "frontier"
    EXPLORED = "explored"
    PATH = "path"
