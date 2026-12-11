"""Точка входа DGH Patent Trend Analyzer."""
from __future__ import annotations
import sys
from pathlib import Path

# Делаем корневую папку project видимой для `import app.*`
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication

from app.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("DGH Patent Trend Analyzer")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
