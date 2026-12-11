"""Режим 1: Полный анализ CSV и сохранение базы."""
from __future__ import annotations
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QLineEdit, QProgressBar, QListWidget, QListWidgetItem, QPlainTextEdit,
    QMessageBox, QGroupBox, QFormLayout, QCheckBox,
)

from ..core.config import AppConfig, save_config
from ..core.pipeline import STEPS_MODE1
from ..core.storage import AnalysisBase
from ..reports.pdf_report import generate_mode1_report
from .workers import Mode1Worker, run_in_thread


class Mode1Widget(QWidget):
    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.worker: Mode1Worker | None = None
        self.thread = None
        self.base: AnalysisBase | None = None
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)

        # ── Ввод ──
        grp_input = QGroupBox("Исходные данные")
        form = QFormLayout(grp_input)

        row1 = QHBoxLayout()
        self.csv_edit = QLineEdit(self.config.default_csv)
        btn_csv = QPushButton("Выбрать CSV…")
        btn_csv.clicked.connect(self._pick_csv)
        row1.addWidget(self.csv_edit)
        row1.addWidget(btn_csv)
        form.addRow("CSV-файл:", row1)

        self.name_edit = QLineEdit("base_" + Path(self.config.default_csv).stem)
        form.addRow("Имя базы:", self.name_edit)

        self.chk_pdf = QCheckBox("Генерация PDF-отчёта по базе")
        self.chk_pdf.setChecked(True)
        form.addRow("", self.chk_pdf)

        root.addWidget(grp_input)

        # ── Управление ──
        ctrl = QHBoxLayout()
        self.btn_start = QPushButton("Запустить полный анализ")
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel = QPushButton("Отмена")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        ctrl.addWidget(self.btn_start)
        ctrl.addWidget(self.btn_cancel)
        ctrl.addStretch()
        root.addLayout(ctrl)

        # ── Шаги ──
        grp_steps = QGroupBox("Прогресс")
        v = QVBoxLayout(grp_steps)

        self.steps_list = QListWidget()
        for name in STEPS_MODE1:
            self.steps_list.addItem(QListWidgetItem(f"[ ] {name}"))
        v.addWidget(self.steps_list)

        self.substep_label = QLabel("—")
        v.addWidget(self.substep_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        v.addWidget(self.progress)

        root.addWidget(grp_steps)

        # ── Лог ──
        grp_log = QGroupBox("Лог")
        vl = QVBoxLayout(grp_log)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        vl.addWidget(self.log_view)
        root.addWidget(grp_log)

    # ── helpers ──
    def _pick_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбор CSV", self.csv_edit.text() or "",
            "CSV files (*.csv)")
        if path:
            self.csv_edit.setText(path)
            stem = Path(path).stem
            self.name_edit.setText(f"base_{stem}")

    def _append_log(self, msg: str):
        self.log_view.appendPlainText(msg)

    def _mark_step(self, i: int, state: str):
        name = STEPS_MODE1[i] if 0 <= i < len(STEPS_MODE1) else ""
        self.steps_list.item(i).setText(f"[{state}] {name}")

    def _on_step(self, i: int, total: int, name: str):
        for k in range(i):
            self._mark_step(k, "✓")
        if 0 <= i < self.steps_list.count():
            self._mark_step(i, "▶")
        self.steps_list.setCurrentRow(i)

    def _on_substep(self, done: int, total: int, msg: str):
        pct = int(done / max(total, 1) * 100)
        self.progress.setValue(pct)
        self.substep_label.setText(f"{msg} — {done}/{total} ({pct}%)")

    # ── actions ──
    def _start(self):
        csv_path = self.csv_edit.text().strip()
        base_name = self.name_edit.text().strip()
        if not csv_path or not Path(csv_path).exists():
            QMessageBox.warning(self, "Ошибка", "CSV-файл не найден.")
            return
        if not base_name:
            QMessageBox.warning(self, "Ошибка", "Укажите имя базы.")
            return

        save_config(self.config)

        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.log_view.clear()
        self.progress.setValue(0)
        for i in range(self.steps_list.count()):
            self._mark_step(i, " ")

        self.worker = Mode1Worker(
            csv_path=csv_path,
            base_name=base_name,
            bases_dir=self.config.bases_dir,
            config=self.config,
        )
        self.worker.step_changed.connect(self._on_step)
        self.worker.substep.connect(self._on_substep)
        self.worker.log.connect(self._append_log)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.thread = run_in_thread(self.worker)

    def _cancel(self):
        if self.worker:
            self.worker.cancel()
            self._append_log("Запрошена отмена…")

    def _on_finished(self, base: AnalysisBase):
        self.base = base
        for i in range(self.steps_list.count()):
            self._mark_step(i, "✓")
        self.progress.setValue(100)
        self.substep_label.setText("Готово!")
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)

        out_dir = Path(self.config.bases_dir) / base.name

        # ── Графики TI1/TI2 ──
        charts_dir: Path | None = out_dir / "charts"
        try:
            from ..reports.charts import render_all_charts
            render_all_charts(
                base, charts_dir, font_path=self.config.pdf_font_regular,
            )
            self._append_log(f"Графики TI1/TI2: {charts_dir}")
        except Exception as e:
            self._append_log(f"Ошибка построения графиков: {e}")
            charts_dir = None

        # ── PDF ──
        if self.chk_pdf.isChecked():
            try:
                pdf_path = out_dir / "analysis_report.pdf"
                generate_mode1_report(
                    base, str(pdf_path),
                    regular_font=self.config.pdf_font_regular,
                    bold_font=self.config.pdf_font_bold,
                    clusters_years_n=self.config.pdf_clusters_years,
                    charts_dir=charts_dir,
                )
                self._append_log(f"PDF-отчёт: {pdf_path}")
            except Exception as e:
                self._append_log(f"Ошибка генерации PDF: {e}")

        self._append_log(
            f"Готово. База: {out_dir} | Патентов: {base.n_patents} | "
            f"DGH: {base.n_dgh} | Трендовых: {len(base.trend_scores)}"
        )

        # ── Окно результатов (TI1/TI2 + визуализация) ──
        # TI1/TI2 считаются из base, поэтому окно полезно даже без PNG.
        try:
            from .charts_window import ChartsWindow
            ChartsWindow(base, charts_dir, parent=self).exec()
        except Exception as e:
            self._append_log(f"Не удалось открыть окно результатов: {e}")
            QMessageBox.information(
                self, "Готово",
                f"Анализ завершён.\n\nБаза: {out_dir}\n"
                f"Патентов: {base.n_patents}\n"
                f"DGH: {base.n_dgh}\n"
                f"Трендовых: {len(base.trend_scores)}"
            )

    def _on_failed(self, msg: str):
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._append_log(f"ОШИБКА: {msg}")
        QMessageBox.critical(self, "Ошибка", msg)
