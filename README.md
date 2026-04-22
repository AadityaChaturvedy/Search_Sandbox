# Search Algorithm Benchmarking Sandbox

This is a sandbox environment for benchmarking and visualizing various search algorithms (such as BFS and A*) on grid-based environments. It includes core algorithm implementations and a graphical user interface built with PyQt6.

> **Note**: This project was made for SRM Course **21CSC206T - Artificial Intelligence**.

## Features
- Grid state representation with procedural wall generation.
- Step-by-step execution engine for search algorithms to observe the search process.
- Implementations of popular search algorithms (BFS, A*).
- PyQt6-based user interface for visualization.

## Requirements
- Python 3.7+
- PyQt6

## Installation

1. Clone or download the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

You can launch the main graphical user interface by running:

```bash
python main.py
```

Alternatively, you can find examples of running the algorithms directly in the `src/examples_phase3.py` script:

```bash
python -m src.examples_phase3
```
