from __future__ import annotations

from enum import Enum
from typing import Callable, Optional

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QPaintEvent, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from search_sandbox.core import GridState, TileType


class EditMode(str, Enum):
    WALL = "wall"
    ERASE = "erase"
    SET_START = "set_start"
    SET_GOAL = "set_goal"


class GridCanvas(QWidget):
    """Paints grid state and supports basic editing interactions."""

    def __init__(self, grid: GridState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._grid = grid
        self._editable = True
        self._edit_mode = EditMode.WALL
        self._on_change: Optional[Callable[[], None]] = None
        self.setMinimumSize(720, 560)
        self.setMouseTracking(True)

    def set_editable(self, editable: bool) -> None:
        self._editable = editable

    @property
    def edit_mode(self) -> EditMode:
        return self._edit_mode

    def set_edit_mode(self, mode: EditMode) -> None:
        self._edit_mode = mode

    def set_on_change(self, callback: Callable[[], None]) -> None:
        self._on_change = callback

    def refresh(self) -> None:
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        rows, cols = self._grid.rows, self._grid.cols
        if rows == 0 or cols == 0:
            return

        cell_w = self.width() / cols
        cell_h = self.height() / rows

        for r in range(rows):
            for c in range(cols):
                x = int(c * cell_w)
                y = int(r * cell_h)
                w = max(1, int(cell_w))
                h = max(1, int(cell_h))

                color = self._tile_color(r, c)
                painter.fillRect(x, y, w, h, color)

        pen = QPen(QColor("#3B4252"))
        pen.setWidth(1)
        painter.setPen(pen)

        for r in range(rows + 1):
            y = int(r * cell_h)
            painter.drawLine(0, y, self.width(), y)
        for c in range(cols + 1):
            x = int(c * cell_w)
            painter.drawLine(x, 0, x, self.height())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._editable:
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._apply_edit(event.position().toPoint())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._editable:
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            if self._edit_mode in {EditMode.WALL, EditMode.ERASE}:
                self._apply_edit(event.position().toPoint())

    def _apply_edit(self, point: QPoint) -> None:
        pos = self._point_to_cell(point)
        if pos is None:
            return

        if self._edit_mode == EditMode.WALL:
            if pos != self._grid.start and pos != self._grid.goal:
                self._grid.set_tile(pos, TileType.WALL)
        elif self._edit_mode == EditMode.ERASE:
            self._grid.set_tile(pos, TileType.UNEXPLORED)
        elif self._edit_mode == EditMode.SET_START:
            if self._grid.get_tile(pos) != TileType.WALL:
                self._grid.set_start(pos)
        elif self._edit_mode == EditMode.SET_GOAL:
            if self._grid.get_tile(pos) != TileType.WALL:
                self._grid.set_goal(pos)

        self._grid.reset_search_marks()
        self.update()
        if self._on_change:
            self._on_change()

    def _point_to_cell(self, point: QPoint) -> tuple[int, int] | None:
        rows, cols = self._grid.rows, self._grid.cols
        if rows <= 0 or cols <= 0:
            return None

        c = int(point.x() * cols / max(1, self.width()))
        r = int(point.y() * rows / max(1, self.height()))

        if not (0 <= r < rows and 0 <= c < cols):
            return None

        return (r, c)

    def _tile_color(self, r: int, c: int) -> QColor:
        pos = (r, c)
        tile = self._grid.get_tile(pos)

        if tile == TileType.WALL:
            return QColor("#111827")
        if tile == TileType.START:
            return QColor("#22C55E")
        if tile == TileType.GOAL:
            return QColor("#EF4444")

        if pos in self._grid.path:
            return QColor("#F59E0B")
        if pos in self._grid.explored:
            return QColor("#7DD3FC")
        if pos in self._grid.frontier:
            return QColor("#C4B5FD")

        # Weighted terrain: darker blue-gray implies higher traversal cost.
        cost = self._grid.get_terrain_cost(pos)
        normalized = max(0.0, min(1.0, (cost - 1.0) / 5.0))
        base = 229
        delta = int(70 * normalized)
        shade = max(120, base - delta)
        return QColor(shade, shade + 5, shade + 15)
