"""Диалог настроек параметров."""
from __future__ import annotations
from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QFormLayout, QDialogButtonBox, QDoubleSpinBox, QSpinBox,
    QLineEdit, QPushButton, QHBoxLayout, QWidget, QFileDialog, QComboBox,
    QTabWidget, QVBoxLayout, QCheckBox,
)

from ..core.config import AppConfig, save_config


def _path_row(parent, edit: QLineEdit, is_dir: bool = False) -> QWidget:
    w = QWidget(parent)
    l = QHBoxLayout(w)
    l.setContentsMargins(0, 0, 0, 0)
    btn = QPushButton("…")
    btn.setFixedWidth(30)

    def pick():
        if is_dir:
            p = QFileDialog.getExistingDirectory(parent, "Выбрать папку", edit.text() or "")
        else:
            p, _ = QFileDialog.getOpenFileName(parent, "Выбрать файл", edit.text() or "")
        if p:
            edit.setText(p)

    btn.clicked.connect(pick)
    l.addWidget(edit)
    l.addWidget(btn)
    return w


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Настройки")
        self.resize(640, 520)
        self._build_ui()

    def _build_ui(self):
        v = QVBoxLayout(self)
        tabs = QTabWidget()
        v.addWidget(tabs, stretch=1)

        # ── Алгоритм ──
        alg = QWidget()
        af = QFormLayout(alg)
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0.0, 1.0)
        self.thr.setSingleStep(0.05)
        self.thr.setValue(self.config.dgh_similarity_threshold)
        af.addRow("Порог подобия DGH:", self.thr)

        self.kd = QDoubleSpinBox()
        self.kd.setRange(0.0, 1.0)
        self.kd.setSingleStep(0.05)
        self.kd.setValue(self.config.min_kd_threshold)
        af.addRow("Порог K^D:", self.kd)

        self.kg = QDoubleSpinBox()
        self.kg.setRange(0.0, 1.0)
        self.kg.setSingleStep(0.05)
        self.kg.setValue(self.config.min_kg_threshold)
        af.addRow("Порог (K^G+K^G_C)/2:", self.kg)

        self.topn = QSpinBox()
        self.topn.setRange(1, 100)
        self.topn.setValue(self.config.word2vec_topn)
        af.addRow("Word2Vec topN (синонимы):", self.topn)

        self.w2v_mode = QComboBox()
        self.w2v_mode.addItems(["skipgram", "cbow"])
        self.w2v_mode.setCurrentText(self.config.w2v_model_mode)
        af.addRow("Word2Vec режим:", self.w2v_mode)

        tabs.addTab(alg, "Подобие DGH")

        # ── Кластеризация ──
        cl = QWidget()
        cf = QFormLayout(cl)
        self.ncl = QSpinBox()
        self.ncl.setRange(2, 500)
        self.ncl.setValue(self.config.n_clusters_max)
        cf.addRow("Макс. кластеров (N_CLUSTERS):", self.ncl)

        self.topcl = QSpinBox()
        self.topcl.setRange(1, 200)
        self.topcl.setValue(self.config.top_clusters)
        cf.addRow("Топ кластеров для трендов:", self.topcl)

        self.fuzz = QDoubleSpinBox()
        self.fuzz.setRange(0.0, 1.0)
        self.fuzz.setSingleStep(0.05)
        self.fuzz.setValue(self.config.fuzzy_threshold)
        cf.addRow("Порог веса в центроиде:", self.fuzz)

        self.sub_max = QSpinBox()
        self.sub_max.setRange(1, 50)
        self.sub_max.setValue(self.config.max_sub_clusters)
        cf.addRow("Макс. подкластеров по H:", self.sub_max)

        self.sub_min = QSpinBox()
        self.sub_min.setRange(1, 100)
        self.sub_min.setValue(self.config.min_subcluster_size)
        cf.addRow("Мин. размер подкластера:", self.sub_min)

        self.min_for_sub = QSpinBox()
        self.min_for_sub.setRange(1, 500)
        self.min_for_sub.setValue(self.config.min_for_subcluster)
        cf.addRow("Мин. размер родительского кластера:", self.min_for_sub)

        self.pdf_cl_years = QSpinBox()
        self.pdf_cl_years.setRange(1, 50)
        self.pdf_cl_years.setValue(self.config.pdf_clusters_years)
        cf.addRow("Годов в разделе кластеров PDF:", self.pdf_cl_years)

        tabs.addTab(cl, "Кластеризация")

        # ── T5 (производительность) ──
        t5w = QWidget()
        t5f = QFormLayout(t5w)

        self.t5_device = QComboBox()
        self.t5_device.addItems(["auto", "cuda", "cpu"])
        self.t5_device.setCurrentText(self.config.t5_device)
        t5f.addRow("Device:", self.t5_device)

        self.t5_bs = QSpinBox()
        self.t5_bs.setRange(1, 64)
        self.t5_bs.setValue(self.config.t5_batch_size)
        t5f.addRow("Batch size (GPU):", self.t5_bs)

        self.t5_max_tok = QSpinBox()
        self.t5_max_tok.setRange(16, 256)
        self.t5_max_tok.setValue(self.config.t5_max_new_tokens)
        t5f.addRow("Max new tokens:", self.t5_max_tok)

        self.t5_fp16 = QCheckBox("Использовать FP16 (только CUDA)")
        self.t5_fp16.setChecked(self.config.t5_use_fp16)
        t5f.addRow(self.t5_fp16)

        self.t5_greedy = QCheckBox("Greedy decoding (детерминирован, быстрее)")
        self.t5_greedy.setChecked(self.config.t5_greedy)
        t5f.addRow(self.t5_greedy)

        def _toggle_fp16(text: str):
            self.t5_fp16.setEnabled(text != "cpu")
        self.t5_device.currentTextChanged.connect(_toggle_fp16)
        _toggle_fp16(self.t5_device.currentText())

        tabs.addTab(t5w, "T5")

        # ── Пути ──
        pg = QWidget()
        pf = QFormLayout(pg)
        self.t5_model = QLineEdit(self.config.t5_model_path)
        pf.addRow("T5 модель:", _path_row(self, self.t5_model, is_dir=True))
        self.t5_tok = QLineEdit(self.config.t5_tokenizer_path)
        pf.addRow("T5 токенизатор:", _path_row(self, self.t5_tok, is_dir=True))
        self.w2v_sg = QLineEdit(self.config.w2v_skipgram_path)
        pf.addRow("Word2Vec Skip-gram:", _path_row(self, self.w2v_sg))
        self.w2v_cb = QLineEdit(self.config.w2v_cbow_path)
        pf.addRow("Word2Vec CBoW:", _path_row(self, self.w2v_cb))
        self.dgh_ext = QLineEdit(self.config.dgh_extractor_path)
        pf.addRow("DGH_extractor.py:", _path_row(self, self.dgh_ext))
        self.bases = QLineEdit(self.config.bases_dir)
        pf.addRow("Папка сохранённых баз:", _path_row(self, self.bases, is_dir=True))
        self.pdf_reg = QLineEdit(self.config.pdf_font_regular)
        pf.addRow("PDF шрифт (regular):", _path_row(self, self.pdf_reg))
        self.pdf_bold = QLineEdit(self.config.pdf_font_bold)
        pf.addRow("PDF шрифт (bold):", _path_row(self, self.pdf_bold))
        tabs.addTab(pg, "Пути")

        # ── Кнопки ──
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._save)
        btns.rejected.connect(self.reject)
        v.addWidget(btns)

    def _save(self):
        c = self.config
        c.dgh_similarity_threshold = self.thr.value()
        c.min_kd_threshold = self.kd.value()
        c.min_kg_threshold = self.kg.value()
        c.word2vec_topn = self.topn.value()
        c.w2v_model_mode = self.w2v_mode.currentText()

        c.n_clusters_max = self.ncl.value()
        c.top_clusters = self.topcl.value()
        c.fuzzy_threshold = self.fuzz.value()
        c.max_sub_clusters = self.sub_max.value()
        c.min_subcluster_size = self.sub_min.value()
        c.min_for_subcluster = self.min_for_sub.value()
        c.pdf_clusters_years = self.pdf_cl_years.value()

        c.t5_device = self.t5_device.currentText()
        c.t5_batch_size = self.t5_bs.value()
        c.t5_max_new_tokens = self.t5_max_tok.value()
        c.t5_use_fp16 = self.t5_fp16.isChecked()
        c.t5_greedy = self.t5_greedy.isChecked()

        c.t5_model_path = self.t5_model.text()
        c.t5_tokenizer_path = self.t5_tok.text()
        c.w2v_skipgram_path = self.w2v_sg.text()
        c.w2v_cbow_path = self.w2v_cb.text()
        c.dgh_extractor_path = self.dgh_ext.text()
        c.bases_dir = self.bases.text()
        c.pdf_font_regular = self.pdf_reg.text()
        c.pdf_font_bold = self.pdf_bold.text()

        save_config(c)
        self.accept()
