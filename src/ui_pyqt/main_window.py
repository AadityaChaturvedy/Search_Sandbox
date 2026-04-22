from __future__ import annotations

from typing import Callable, Iterator, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from search_sandbox.algorithms import (
    SearchStep,
    astar_steps,
    bidirectional_bfs_steps,
    bfs_steps,
    dfs_steps,
    dls_steps,
    greedy_best_first_steps,
    iterative_deepening_dfs_steps,
    shortest_path_cost,
    uniform_cost_steps,
    weighted_astar_steps,
)
from search_sandbox.core import GridState

from .controller import PyQtSearchController
from .grid_widget import GridCanvas


class SearchSandboxWindow(QMainWindow):
    """Phase 4 PyQt visualizer and benchmark dashboard."""

    def __init__(self, rows: int = 25, cols: int = 40) -> None:
        super().__init__()
        self.setWindowTitle("Search Algorithm Benchmarking Sandbox")
        self.resize(1180, 760)

        self._grid = GridState(rows=rows, cols=cols)
        self._controller = PyQtSearchController(self._grid, self)
        self._controller.step_emitted.connect(self._on_step)
        self._controller.finished.connect(self._on_finished)

        self._baseline_shortest_cost: Optional[float] = None
        self._is_playing = False
        self._maze_seed = 0
        self._run_counter = 0

        self._algorithm_factories: dict[
            str, Callable[[GridState], Iterator[SearchStep]]
        ] = {
            "BFS": bfs_steps,
            "Bidirectional BFS": bidirectional_bfs_steps,
            "DFS": dfs_steps,
            "DLS": lambda grid: dls_steps(grid, depth_limit=self._depth_limit_spin.value()),
            "IDDFS": lambda grid: iterative_deepening_dfs_steps(
                grid,
                max_depth=self._iddfs_limit_spin.value(),
            ),
            "Uniform Cost Search": uniform_cost_steps,
            "Greedy Best-First": lambda grid: greedy_best_first_steps(
                grid,
                heuristic=self._heuristic_combo.currentText(),
            ),
            "A*": lambda grid: astar_steps(
                grid,
                heuristic=self._heuristic_combo.currentText(),
            ),
            "Weighted A*": lambda grid: weighted_astar_steps(
                grid,
                weight=self._wa_star_weight_spin.value(),
                heuristic=self._heuristic_combo.currentText(),
            ),
        }

        self._build_ui()
        self._generate_connected_maze()
        self._refresh_metrics(None)

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)

        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        self._canvas = GridCanvas(self._grid)
        self._canvas.set_editable(False)
        layout.addWidget(self._canvas, stretch=5)

        side_panel = QVBoxLayout()
        side_panel.setSpacing(10)
        layout.addLayout(side_panel, stretch=2)

        side_panel.addWidget(self._build_algorithm_group())
        side_panel.addWidget(self._build_metrics_group())
        side_panel.addStretch(1)

    def _build_algorithm_group(self) -> QGroupBox:
        box = QGroupBox("Execution")
        v = QVBoxLayout(box)

        self._algo_combo = QComboBox()
        self._algo_combo.addItems(list(self._algorithm_factories.keys()))
        self._algo_combo.currentTextChanged.connect(self._on_algorithm_changed)

        heuristic_row = QHBoxLayout()
        heuristic_row.addWidget(QLabel("Heuristic"))
        self._heuristic_combo = QComboBox()
        self._heuristic_combo.addItems(["Manhattan", "Euclidean", "Chebyshev", "Octile"])
        self._heuristic_combo.currentTextChanged.connect(self._on_search_options_changed)
        heuristic_row.addWidget(self._heuristic_combo)

        depth_row = QHBoxLayout()
        depth_row.addWidget(QLabel("DLS Limit"))
        self._depth_limit_spin = QSpinBox()
        self._depth_limit_spin.setRange(0, 400)
        self._depth_limit_spin.setValue(20)
        self._depth_limit_spin.setEnabled(False)
        self._depth_limit_spin.valueChanged.connect(self._on_search_options_changed)
        depth_row.addWidget(self._depth_limit_spin)

        iddfs_row = QHBoxLayout()
        iddfs_row.addWidget(QLabel("IDDFS Max Depth"))
        self._iddfs_limit_spin = QSpinBox()
        self._iddfs_limit_spin.setRange(1, 600)
        self._iddfs_limit_spin.setValue(80)
        self._iddfs_limit_spin.setEnabled(False)
        self._iddfs_limit_spin.valueChanged.connect(self._on_search_options_changed)
        iddfs_row.addWidget(self._iddfs_limit_spin)

        weighted_row = QHBoxLayout()
        weighted_row.addWidget(QLabel("Weighted A* w"))
        self._wa_star_weight_spin = QDoubleSpinBox()
        self._wa_star_weight_spin.setRange(0.1, 8.0)
        self._wa_star_weight_spin.setDecimals(2)
        self._wa_star_weight_spin.setSingleStep(0.1)
        self._wa_star_weight_spin.setValue(1.5)
        self._wa_star_weight_spin.setEnabled(False)
        self._wa_star_weight_spin.valueChanged.connect(self._on_search_options_changed)
        weighted_row.addWidget(self._wa_star_weight_spin)

        options_row = QHBoxLayout()
        self._diagonal_checkbox = QCheckBox("Allow diagonal")
        self._diagonal_checkbox.toggled.connect(self._on_search_options_changed)
        options_row.addWidget(self._diagonal_checkbox)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Maze Preset"))
        self._maze_preset_combo = QComboBox()
        self._maze_preset_combo.addItems(["sparse", "corridor-heavy", "loop-heavy"])
        preset_row.addWidget(self._maze_preset_combo)

        row = QHBoxLayout()
        self._step_btn = QPushButton("Step")
        self._step_btn.clicked.connect(self._on_step_clicked)
        self._play_btn = QPushButton("Play")
        self._play_btn.clicked.connect(self._on_play_pause_clicked)
        self._reset_run_btn = QPushButton("Reset Run")
        self._reset_run_btn.clicked.connect(self._on_reset_run_clicked)

        row.addWidget(self._step_btn)
        row.addWidget(self._play_btn)
        row.addWidget(self._reset_run_btn)

        maze_row = QHBoxLayout()
        self._new_maze_btn = QPushButton("New Maze")
        self._new_maze_btn.clicked.connect(self._on_new_maze_clicked)
        self._clear_history_btn = QPushButton("Clear Table")
        self._clear_history_btn.clicked.connect(self._on_clear_table_clicked)
        maze_row.addWidget(self._new_maze_btn)
        maze_row.addWidget(self._clear_history_btn)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed"))
        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(1, 120)
        self._speed_slider.setValue(30)
        self._speed_value = QLabel("30 steps/s")
        self._speed_slider.valueChanged.connect(self._on_speed_changed)
        speed_row.addWidget(self._speed_slider, stretch=1)
        speed_row.addWidget(self._speed_value)

        v.addWidget(QLabel("Algorithm"))
        v.addWidget(self._algo_combo)
        v.addLayout(heuristic_row)
        v.addLayout(depth_row)
        v.addLayout(iddfs_row)
        v.addLayout(weighted_row)
        v.addLayout(options_row)
        v.addLayout(preset_row)
        v.addLayout(row)
        v.addLayout(maze_row)
        v.addLayout(speed_row)
        return box

    def _build_metrics_group(self) -> QGroupBox:
        box = QGroupBox("Benchmark Metrics")
        self._metrics_form = QFormLayout(box)

        self._status_val = QLabel("idle")
        self._elapsed_val = QLabel("0.00 ms")
        self._expanded_val = QLabel("0")
        self._frontier_val = QLabel("0")
        self._path_len_val = QLabel("0")
        self._path_cost_val = QLabel("0.000")
        self._optimal_val = QLabel("N/A")

        self._metrics_form.addRow("Status", self._status_val)
        self._metrics_form.addRow("Elapsed", self._elapsed_val)
        self._metrics_form.addRow("Nodes Expanded", self._expanded_val)
        self._metrics_form.addRow("Max Frontier Size", self._frontier_val)
        self._metrics_form.addRow("Path Length", self._path_len_val)
        self._metrics_form.addRow("Path Cost", self._path_cost_val)
        self._metrics_form.addRow("Optimal", self._optimal_val)

        self._history_table = QTableWidget(0, 9)
        self._history_table.setHorizontalHeaderLabels(
            [
                "Run",
                "Algorithm",
                "Status",
                "Time (ms)",
                "Expanded",
                "Max Frontier",
                "Path",
                "Cost",
                "Optimal",
            ]
        )
        self._history_table.verticalHeader().setVisible(False)
        self._history_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self._history_table.setSelectionMode(
            QTableWidget.SelectionMode.NoSelection
        )
        self._history_table.setAlternatingRowColors(True)
        self._metrics_form.addRow(QLabel("Run History"))
        self._metrics_form.addRow(self._history_table)
        return box

    def _on_step_clicked(self) -> None:
        if not self._ensure_run_loaded():
            return
        self._controller.step_once()

    def _on_play_pause_clicked(self) -> None:
        if not self._ensure_run_loaded():
            return
        if self._is_playing:
            self._controller.pause()
            self._is_playing = False
            self._play_btn.setText("Play")
            return

        self._controller.play(interval_ms=self._interval_ms())
        self._is_playing = True
        self._play_btn.setText("Pause")

    def _on_reset_run_clicked(self) -> None:
        self._controller.pause()
        self._is_playing = False
        self._play_btn.setText("Play")
        self._grid.reset_search_marks()
        self._baseline_shortest_cost = None
        if self._grid.start is not None and self._grid.goal is not None:
            self._controller.load_iterator(self._build_iterator())
        self._canvas.refresh()
        self._refresh_metrics(None)

    def _on_new_maze_clicked(self) -> None:
        self._generate_connected_maze()

    def _on_clear_table_clicked(self) -> None:
        self._history_table.setRowCount(0)
        self._run_counter = 0

    def _on_speed_changed(self, value: int) -> None:
        self._speed_value.setText(f"{value} steps/s")
        if self._is_playing:
            self._controller.play(interval_ms=self._interval_ms())

    def _on_algorithm_changed(self, value: str) -> None:
        self._depth_limit_spin.setEnabled(value == "DLS")
        self._iddfs_limit_spin.setEnabled(value == "IDDFS")
        self._wa_star_weight_spin.setEnabled(value == "Weighted A*")
        heuristic_algorithms = {"Greedy Best-First", "A*", "Weighted A*"}
        self._heuristic_combo.setEnabled(value in heuristic_algorithms)
        self._on_search_options_changed()

    def _on_search_options_changed(self) -> None:
        self._grid.set_diagonal_movement(self._diagonal_checkbox.isChecked())
        self._controller.pause()
        self._is_playing = False
        self._play_btn.setText("Play")
        self._grid.reset_search_marks()
        self._baseline_shortest_cost = shortest_path_cost(self._grid)
        self._controller.load_iterator(self._build_iterator())
        self._refresh_metrics(None)
        self._canvas.refresh()

    def _ensure_run_loaded(self) -> bool:
        engine = self._controller.engine
        if engine is not None and not engine.is_done:
            return True

        self._grid.set_diagonal_movement(self._diagonal_checkbox.isChecked())
        self._grid.reset_search_marks()
        self._baseline_shortest_cost = shortest_path_cost(self._grid)
        try:
            iterator = self._build_iterator()
        except ValueError as exc:
            self._status_val.setText(str(exc))
            self._optimal_val.setText("N/A")
            return False

        self._controller.load_iterator(iterator)
        self._canvas.refresh()
        return True

    def _build_iterator(self) -> Iterator[SearchStep]:
        if self._grid.start is None or self._grid.goal is None:
            raise ValueError("Set both start and goal before running a search")
        selected = self._algo_combo.currentText()
        return self._algorithm_factories[selected](self._grid)

    def _on_step(self, step: SearchStep) -> None:
        self._canvas.refresh()
        self._refresh_metrics(step)

    def _on_finished(self, step: SearchStep) -> None:
        self._is_playing = False
        self._play_btn.setText("Play")
        self._refresh_metrics(step)
        self._append_run_history(step)

    def _refresh_metrics(self, step: Optional[SearchStep]) -> None:
        if step is None:
            self._status_val.setText("idle")
            self._elapsed_val.setText("0.00 ms")
            self._expanded_val.setText("0")
            self._frontier_val.setText("0")
            self._path_len_val.setText("0")
            self._path_cost_val.setText("0.000")
            self._optimal_val.setText("N/A")
            return

        m = step.metrics
        self._status_val.setText(step.status.value)
        self._elapsed_val.setText(f"{m.elapsed_ms:.3f} ms")
        self._expanded_val.setText(str(m.nodes_expanded))
        self._frontier_val.setText(str(m.max_frontier_size))
        self._path_len_val.setText(str(m.path_length))
        self._path_cost_val.setText(f"{m.path_cost:.3f}")

        if step.status.value == "success" and self._baseline_shortest_cost is not None:
            is_optimal = abs(m.path_cost - self._baseline_shortest_cost) <= 1e-6
            self._optimal_val.setText("True" if is_optimal else "False")
        elif step.status.value == "failure":
            self._optimal_val.setText("False")
        else:
            self._optimal_val.setText("running")

    def _interval_ms(self) -> int:
        steps_per_second = max(1, self._speed_slider.value())
        return max(1, int(1000 / steps_per_second))

    def _append_run_history(self, step: SearchStep) -> None:
        m = step.metrics
        status = step.status.value

        if status == "success" and self._baseline_shortest_cost is not None:
            optimal_text = "True" if abs(m.path_cost - self._baseline_shortest_cost) <= 1e-6 else "False"
        elif status == "failure":
            optimal_text = "False"
        else:
            optimal_text = "N/A"

        self._run_counter += 1
        row = self._history_table.rowCount()
        self._history_table.insertRow(row)

        values = [
            str(self._run_counter),
            step.algorithm,
            status,
            f"{m.elapsed_ms:.3f}",
            str(m.nodes_expanded),
            str(m.max_frontier_size),
            str(m.path_length),
            f"{m.path_cost:.3f}",
            optimal_text,
        ]

        for col, value in enumerate(values):
            self._history_table.setItem(row, col, QTableWidgetItem(value))

        self._history_table.resizeColumnsToContents()

    def _generate_connected_maze(self) -> None:
        self._maze_seed += 1
        self._controller.pause()
        self._is_playing = False
        self._play_btn.setText("Play")

        self._grid.generate_maze_preset(
            preset=self._maze_preset_combo.currentText(),
            seed=self._maze_seed,
        )
        self._grid.set_diagonal_movement(self._diagonal_checkbox.isChecked())
        self._baseline_shortest_cost = shortest_path_cost(self._grid)
        self._controller.load_iterator(self._build_iterator())
        self._refresh_metrics(None)
        self._canvas.refresh()
