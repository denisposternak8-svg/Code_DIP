"""Интерфейс режима 1"""
from __future__ import annotations
import json
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QLineEdit, QComboBox, QProgressBar, QMessageBox, QGroupBox, QFormLayout,
    QTableWidget, QTableWidgetItem, QHeaderView, QPlainTextEdit, QSplitter,
)

from ..core.config import AppConfig, save_config
from ..core.storage import list_bases
from ..reports.pdf_report import generate_mode2_report
from .workers import Mode2Worker, run_in_thread


STATUS_COLORS = {
    "exact_match": QColor("#27ae60"),
    "similar":     QColor("#f39c12"),
    "weak_match":  QColor("#e67e22"),
    "no_match":    QColor("#e74c3c"),
}
STATUS_ICONS = {
    "exact_match": "● точное",
    "similar":     "◐ подобный",
    "weak_match":  "◔ слабое",
    "no_match":    "○ нет",
}


class Mode2Widget(QWidget):
    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.worker: Mode2Worker | None = None
        self.thread = None
        self.results: dict | None = None
        self._build_ui()
        self._refresh_bases()

    def _build_ui(self):
        root = QVBoxLayout(self)

        # ── Входные данные ──
        grp = QGroupBox("Исходные данные")
        form = QFormLayout(grp)

        row = QHBoxLayout()
        self.json_edit = QLineEdit(self.config.default_json)
        btn_json = QPushButton("Выбрать JSON…")
        btn_json.clicked.connect(self._pick_json)
        row.addWidget(self.json_edit)
        row.addWidget(btn_json)
        form.addRow("JSON-файл:", row)

        row2 = QHBoxLayout()
        self.base_combo = QComboBox()
        self.base_combo.setMinimumWidth(300)
        btn_refresh = QPushButton("⟳")
        btn_refresh.setToolTip("Обновить список баз")
        btn_refresh.clicked.connect(self._refresh_bases)
        btn_load_dir = QPushButton("Выбрать папку…")
        btn_load_dir.clicked.connect(self._pick_base_dir)
        row2.addWidget(self.base_combo)
        row2.addWidget(btn_refresh)
        row2.addWidget(btn_load_dir)
        form.addRow("База:", row2)

        root.addWidget(grp)

        # ── Управление ──
        ctrl = QHBoxLayout()
        self.btn_run = QPushButton("Оценить патенты")
        self.btn_run.clicked.connect(self._run)
        self.btn_cancel = QPushButton("Отмена")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        ctrl.addWidget(self.btn_run)
        ctrl.addWidget(self.btn_cancel)
        ctrl.addStretch()

        self.btn_export_pdf = QPushButton("Экспорт PDF")
        self.btn_export_pdf.clicked.connect(self._export_pdf)
        self.btn_export_pdf.setEnabled(False)
        self.btn_export_json = QPushButton("Экспорт JSON")
        self.btn_export_json.clicked.connect(self._export_json)
        self.btn_export_json.setEnabled(False)
        ctrl.addWidget(self.btn_export_pdf)
        ctrl.addWidget(self.btn_export_json)

        root.addLayout(ctrl)

        # ── Прогресс ──
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress_label = QLabel("Ожидание…")
        root.addWidget(self.progress_label)
        root.addWidget(self.progress)

        # ── Результаты: таблица + детали ──
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["#", "Патент", "Дата", "DGH", "Тренд", "Статус"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._show_details)
        splitter.addWidget(self.table)

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        mono = QFont("Consolas", 9)
        self.details.setFont(mono)
        splitter.addWidget(self.details)

        splitter.setSizes([300, 250])
        root.addWidget(splitter, stretch=1)

        # ── Лог ──
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1000)
        self.log_view.setMaximumHeight(120)
        root.addWidget(self.log_view)

    # ── helpers ──
    def _refresh_bases(self):
        self.base_combo.clear()
        bases = list_bases(self.config.bases_dir)
        if not bases:
            self.base_combo.addItem("— нет сохранённых баз —", "")
            return
        for b in bases:
            label = (f"{b.get('name', '?')}  "
                     f"({b.get('n_patents', '?')} пат., "
                     f"{b.get('n_dgh', '?')} DGH, "
                     f"{b.get('n_years', '?')} лет)")
            self.base_combo.addItem(label, b["path"])

    def _pick_json(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбор JSON", self.json_edit.text() or "",
            "JSON files (*.json)")
        if path:
            self.json_edit.setText(path)

    def _pick_base_dir(self):
        path = QFileDialog.getExistingDirectory(
            self, "Папка сохранённой базы", self.config.bases_dir)
        if path:
            if not (Path(path) / "base.pkl").exists():
                QMessageBox.warning(self, "Ошибка",
                                    "В папке не найден base.pkl — это не база.")
                return
            idx = self.base_combo.findData(path)
            if idx == -1:
                self.base_combo.addItem(Path(path).name, path)
                idx = self.base_combo.count() - 1
            self.base_combo.setCurrentIndex(idx)

    def _append_log(self, msg: str):
        self.log_view.appendPlainText(msg)

    # ── actions ──
    def _run(self):
        json_path = self.json_edit.text().strip()
        base_dir = self.base_combo.currentData()
        if not json_path or not Path(json_path).exists():
            QMessageBox.warning(self, "Ошибка", "JSON-файл не найден.")
            return
        if not base_dir:
            QMessageBox.warning(self, "Ошибка", "Не выбрана сохранённая база.")
            return

        save_config(self.config)

        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_export_pdf.setEnabled(False)
        self.btn_export_json.setEnabled(False)
        self.log_view.clear()
        self.table.setRowCount(0)
        self.details.clear()
        self.progress.setValue(0)

        self.worker = Mode2Worker(
            json_path=json_path,
            base_dir=base_dir,
            config=self.config,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self._append_log)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.thread = run_in_thread(self.worker)

    def _cancel(self):
        if self.worker:
            self.worker.cancel()
            self._append_log("Запрошена отмена…")

    def _on_progress(self, done: int, total: int, msg: str):
        pct = int(done / max(total, 1) * 100)
        self.progress.setValue(pct)
        self.progress_label.setText(f"{msg} — {done}/{total}")

    def _on_finished(self, results: dict):
        self.results = results
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_export_pdf.setEnabled(True)
        self.btn_export_json.setEnabled(True)
        self._populate_table(results)
        self.progress.setValue(100)
        self.progress_label.setText("Готово")

    def _on_failed(self, msg: str):
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self._append_log(f"ОШИБКА: {msg}")
        QMessageBox.critical(self, "Ошибка", msg)

    def _populate_table(self, results: dict):
        patents = results["patents"]
        self.table.setRowCount(len(patents))
        for i, r in enumerate(patents):
            statuses = [d.get("status", "") for d in r["details"]]
            if "exact_match" in statuses:
                st_key, st_text = "exact_match", "Точное"
            elif "similar" in statuses:
                st_key, st_text = "similar", "Подобный"
            elif "weak_match" in statuses:
                st_key, st_text = "weak_match", "Слабое"
            else:
                st_key, st_text = "no_match", "Нет"

            cells = [
                QTableWidgetItem(str(i + 1)),
                QTableWidgetItem(r["title"]),
                QTableWidgetItem(r.get("date", "")),
                QTableWidgetItem(str(r["n_dghs"])),
                QTableWidgetItem(f"{r['avg_trend']:.0%}"),
                QTableWidgetItem(st_text),
            ]
            for c, item in enumerate(cells):
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, c, item)
            color = STATUS_COLORS.get(st_key)
            if color:
                self.table.item(i, 5).setForeground(color)

        if patents:
            self.table.selectRow(0)

    def _show_details(self):
        if not self.results:
            return
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        r = self.results["patents"][idx]
        lines = []
        lines.append(f"━━ {r['title']} ━━")
        if r.get("date"):
            lines.append(f"Дата: {r['date']}")
        if r.get("technical_function"):
            lines.append(f"ТФ:   {r['technical_function']}")
        if r.get("dgh_raw"):
            lines.append(f"DGH:  {r['dgh_raw']}")
        lines.append(f"Средняя трендовость: {r['avg_trend']:.2%}")
        lines.append("")
        lines.append("── Оценка DGH ──")
        for det in r["details"]:
            icon = STATUS_ICONS.get(det.get("status", ""), "?")
            lines.append(f"{icon}  {det['dgh_full']}")
            lines.append(f"    Score: {det.get('trend_score', 0)}/"
                         f"{self.results.get('n_years_in_base', 0)} "
                         f"(норм. {det.get('trend_norm', 0):.2f})")
            if det.get("status") in ("similar", "weak_match") and det.get("best_match_dgh"):
                lines.append(f"    Ближайший (sim={det.get('best_sim', 0):.3f}):")
                lines.append(f"      {det['best_match_dgh']}")
            elif det.get("status") == "no_match":
                lines.append("    В базе нет подобных DGH.")
            lines.append("")
        self.details.setPlainText("\n".join(lines))

    def _export_pdf(self):
        if not self.results:
            return
        default = Path(self.json_edit.text()).with_suffix(".pdf")
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить PDF", str(default), "PDF (*.pdf)")
        if not path:
            return
        try:
            generate_mode2_report(
                self.results, path,
                regular_font=self.config.pdf_font_regular,
                bold_font=self.config.pdf_font_bold,
                base=self.results.get("_base"),
            )
            self._append_log(f"PDF сохранён: {path}")
            QMessageBox.information(self, "Готово", f"PDF сохранён:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка генерации PDF:\n{e}")

    def _export_json(self):
        if not self.results:
            return
        default = Path(self.json_edit.text()).with_name(
            Path(self.json_edit.text()).stem + "_results.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить JSON", str(default), "JSON (*.json)")
        if not path:
            return
        try:
            export_data = {
                "source_file": self.results.get("source_file"),
                "base_name": self.results.get("base_name"),
                "n_years_in_base": self.results.get("n_years_in_base"),
                "similarity_threshold": self.results.get("similarity_threshold"),
                "patents": [
                    {
                        "title": r["title"],
                        "date": r["date"],
                        "technical_function": r.get("technical_function", ""),
                        "avg_trend_score": r["avg_trend"],
                        "dghs": [
                            {
                                "dgh": det.get("dgh_full", ""),
                                "dgh_key": det.get("dgh_key", ""),
                                "status": det.get("status", ""),
                                "trend_score": det.get("trend_score", 0),
                                "trend_normalized": det.get("trend_norm", 0),
                                "best_match_in_base": det.get("best_match_dgh", ""),
                                "similarity_to_best_match": det.get("best_sim", 0),
                            }
                            for det in r["details"]
                        ],
                    }
                    for r in self.results["patents"]
                ],
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
            self._append_log(f"JSON сохранён: {path}")
            QMessageBox.information(self, "Готово", f"JSON сохранён:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка экспорта JSON:\n{e}")
