"""QThread-воркеры для долгих операций"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from ..core.config import AppConfig
from ..core.new_patent_evaluator import evaluate_new_patents
from ..core.pipeline import run_full_analysis, STEPS_MODE1
from ..core.storage import AnalysisBase, load_base, save_base


class Mode1Worker(QObject):
    step_changed = pyqtSignal(int, int, str)           # i, total, name
    substep = pyqtSignal(int, int, str)                # done, total, msg
    log = pyqtSignal(str)
    finished = pyqtSignal(object)                      # AnalysisBase
    failed = pyqtSignal(str)

    def __init__(self, csv_path: str, base_name: str, bases_dir: str,
                 config: AppConfig):
        super().__init__()
        self.csv_path = csv_path
        self.base_name = base_name
        self.bases_dir = bases_dir
        self.config = config
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            def on_progress(i, tot, name, sub_done, sub_tot, msg):
                if self._cancel:
                    raise RuntimeError("Отменено пользователем")
                self.step_changed.emit(i, tot, name)
                self.substep.emit(sub_done, sub_tot or 1, msg)

            base = run_full_analysis(
                csv_path=self.csv_path,
                base_name=self.base_name,
                config=self.config,
                on_progress=on_progress,
                on_log=lambda m: self.log.emit(m),
            )
            out_dir = Path(self.bases_dir) / self.base_name
            save_base(base, out_dir)
            self.log.emit(f"База сохранена: {out_dir}")
            self.finished.emit(base)
        except Exception as e:
            self.failed.emit(str(e))


class Mode2Worker(QObject):
    progress = pyqtSignal(int, int, str)
    log = pyqtSignal(str)
    finished = pyqtSignal(object)                      # results dict
    failed = pyqtSignal(str)

    def __init__(self, json_path: str, base_dir: str, config: AppConfig):
        super().__init__()
        self.json_path = json_path
        self.base_dir = base_dir
        self.config = config
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            self.log.emit(f"Загрузка базы из {self.base_dir}...")
            base = load_base(self.base_dir)
            self.log.emit(f"База '{base.name}' загружена: "
                          f"{base.n_patents} пат., {base.n_dgh} DGH, {base.n_years} лет")

            def cb(done, total, msg):
                if self._cancel:
                    raise RuntimeError("Отменено пользователем")
                self.progress.emit(done, total or 1, msg)

            results = evaluate_new_patents(
                json_path=self.json_path,
                base=base,
                config=self.config,
                on_progress=cb,
                on_log=lambda m: self.log.emit(m),
            )
            results["_base"] = base
            self.finished.emit(results)
        except Exception as e:
            self.failed.emit(str(e))


def run_in_thread(worker: QObject) -> QThread:
    """Перемещает воркер в QThread и стартует. Возвращает поток."""
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.finished.connect(thread.deleteLater)
    thread.start()
    return thread
