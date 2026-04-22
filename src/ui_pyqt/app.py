from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from .main_window import SearchSandboxWindow


def main() -> int:
    app = QApplication(sys.argv)
    win = SearchSandboxWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
