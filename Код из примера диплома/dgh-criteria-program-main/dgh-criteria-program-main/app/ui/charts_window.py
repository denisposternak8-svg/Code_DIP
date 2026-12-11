"""Окно результатов: критериальные оценки TI1/TI2 (таблицы) + визуализация."""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QScrollArea, QWidget, QFrame,
    QPushButton, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView,
)

from ..core.storage import AnalysisBase
from ..reports.criteria import compute_ti1_top_dg, compute_ti2_trends


class ChartsWindow(QDialog):
    """Окно с критериальными оценками TI1/TI2 (таблицы) и вспомогательной
    визуализацией (облака тегов, динамика по годам)."""

    def __init__(self, base: AnalysisBase, charts_dir: Optional[Path] = None,
                 parent=None):
        super().__init__(parent)
        self.base = base
        charts_dir = Path(charts_dir) if charts_dir else None
        self.setWindowTitle("Критериальная оценка")
        self.resize(1100, 850)

        outer = QVBoxLayout(self)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        container = QWidget()
        v = QVBoxLayout(container)
        v.setSpacing(8)

        # ══ TI1 — текущая популярность функций (TF) ══
        v.addWidget(self._section_title(
            "Критериальная оценка TI1 — частота упоминаний в патентном массиве"))
        ti1_rows, ti1_total = compute_ti1_top_dg(base, top_n=50)
        v.addWidget(self._caption(
            f"Топ-50 пар «действие | объект» по частоте упоминаний в патентном "
            f"массиве (всего уникальных пар D+G: {ti1_total}). "
            f"«Патентов» — число патентов-упоминаний; «Σ TF» — сумма весов "
            f"модернизированной TF-матрицы лучшего патента-представителя."
        ))
        if ti1_rows:
            rows = []
            for r in ti1_rows:
                tf_txt = f"{r['tf_sum']:.2f}" if r["tf_sum"] is not None else "—"
                rows.append([
                    str(r["rank"]),
                    f"{r['d']} | {r['g']}",
                    str(r["freq"]),
                    tf_txt,
                    str(r["h_variants"]),
                ])
            v.addWidget(self._make_table(
                ["#", "D | G", "Патентов", "Σ TF", "H-вар."], rows,
                stretch_col=1))
        else:
            v.addWidget(self._caption("(нет данных для TI1)"))

        v.addWidget(self._separator())

        # ══ TI2 — потенциал развития (трендовость) ══
        v.addWidget(self._section_title(
            "Критериальная оценка TI2 — потенциал развития (трендовость)"))
        ti2 = compute_ti2_trends(base)
        v.addWidget(self._caption(
            f"Стабильные тренды (≥ {int(ti2['threshold_pct'] * 100)}% лет, "
            f"т.е. ≥ {ti2['threshold_abs']} из {ti2['n_years']}): "
            f"найдено {ti2['stable_total']}."
        ))
        if ti2["stable"]:
            rows = [[f"{score}/{ti2['n_years']}", desc]
                    for score, _k, desc in ti2["stable"]]
            v.addWidget(self._make_table(
                ["Score", "DGH"], rows, stretch_col=1))
        else:
            v.addWidget(self._caption("(стабильных трендов не найдено)"))

        if ti2["new"]:
            v.addWidget(self._caption(
                f"Новые тренды (появились только в последние годы): "
                f"найдено {ti2['new_total']}."
            ))
            rows = [[",".join(map(str, yrs)), desc]
                    for yrs, _k, desc in ti2["new"]]
            v.addWidget(self._make_table(
                ["Годы", "DGH"], rows, stretch_col=1))

        v.addWidget(self._separator())

        # ══ Вспомогательная визуализация ══
        v.addWidget(self._section_title("Вспомогательная визуализация"))
        v.addWidget(self._caption(
            "Облака тегов по характерным DGH трендовых кластеров и динамика "
            "топ-8 термов H-вершин, DG-комбинаций и полных DGH по годам."
        ))
        any_img = False
        if charts_dir and charts_dir.exists():
            for name in ("wordcloud_h.png", "wordcloud_dg.png",
                         "wordcloud_dgh.png", "timeseries.png"):
                p = charts_dir / name
                if p.exists():
                    v.addWidget(self._image_label(p))
                    any_img = True
        if not any_img:
            v.addWidget(self._caption("(графики не построены — нет данных)"))

        v.addStretch()
        scroll.setWidget(container)
        outer.addWidget(scroll, stretch=1)

        # ── кнопки ──
        btns = QHBoxLayout()
        btns.addStretch()
        btn_close = QPushButton("Закрыть")
        btn_close.clicked.connect(self.accept)
        btns.addWidget(btn_close)
        outer.addLayout(btns)

    # ── хелперы ──────────────────────────────────────────────────

    @staticmethod
    def _section_title(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            "font-size: 17pt; font-weight: bold; color: #1a5276; "
            "padding: 12px; background-color: #eaf2f8; border-radius: 4px;"
        )
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setWordWrap(True)
        return lbl

    @staticmethod
    def _caption(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #555; font-style: italic; padding: 2px 8px;")
        lbl.setWordWrap(True)
        return lbl

    @staticmethod
    def _separator() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #aaaaaa;")
        return sep

    @staticmethod
    def _make_table(headers: list[str], rows: list[list[str]],
                    stretch_col: int = 0) -> QTableWidget:
        tbl = QTableWidget(len(rows), len(headers))
        tbl.setHorizontalHeaderLabels(headers)
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        tbl.setAlternatingRowColors(True)
        tbl.setStyleSheet(
            "QTableWidget { gridline-color: #d5d8dc; }"
            "QHeaderView::section { background-color: #1a5276; color: white; "
            "font-weight: bold; padding: 4px; border: none; }"
        )
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                if ci != stretch_col:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(ri, ci, item)
        hdr = tbl.horizontalHeader()
        for ci in range(len(headers)):
            mode = (QHeaderView.ResizeMode.Stretch if ci == stretch_col
                    else QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(ci, mode)
        # высота: шапка + строки (без вертикального скролла внутри таблицы)
        row_h = tbl.verticalHeader().defaultSectionSize()
        tbl.setMinimumHeight(hdr.height() + row_h * max(1, len(rows)) + 4)
        tbl.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return tbl

    @staticmethod
    def _image_label(path: Path) -> QLabel:
        lbl = QLabel()
        pix = QPixmap(str(path))
        if not pix.isNull():
            scaled = pix.scaledToWidth(
                1000, Qt.TransformationMode.SmoothTransformation)
            lbl.setPixmap(scaled)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return lbl
