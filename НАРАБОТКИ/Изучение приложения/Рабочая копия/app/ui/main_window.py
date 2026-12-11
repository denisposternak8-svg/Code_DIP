"""Главное окно приложения."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QMainWindow, QTabWidget, QMessageBox, QWidget, QVBoxLayout, QLabel,
    QPushButton, QHBoxLayout,
)

from ..core.config import AppConfig, load_config
from .mode1_widget import Mode1Widget
from .mode2_widget import Mode2Widget
from .settings_dialog import SettingsDialog


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Программный модуль вычисления критериальных оценок на основе анализа патентного массива")
        self.resize(1000, 720)
        self.config: AppConfig = load_config()
        self._build_ui()

    def _build_ui(self):
        # ── меню ──
        menu = self.menuBar()
        m_file = menu.addMenu("&Файл")
        act_exit = QAction("Выход", self)
        act_exit.triggered.connect(self.close)
        m_file.addAction(act_exit)

        m_set = menu.addMenu("&Настройки")
        act_settings = QAction("Параметры…", self)
        act_settings.triggered.connect(self._open_settings)
        m_set.addAction(act_settings)

        m_help = menu.addMenu("&Справка")
        act_about = QAction("О программе", self)
        act_about.triggered.connect(self._about)
        m_help.addAction(act_about)

        # ── вкладки ──
        tabs = QTabWidget()
        tabs.addTab(self._build_home(), "Главная")
        self.mode1 = Mode1Widget(self.config)
        tabs.addTab(self.mode1, "Режим 1 — Полный анализ")
        self.mode2 = Mode2Widget(self.config)
        tabs.addTab(self.mode2, "Режим 2 — Быстрая оценка")
        tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs = tabs
        self.setCentralWidget(tabs)

        self.statusBar().showMessage("Готов.")

    def _build_home(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addSpacing(20)

        title = QLabel("<h1>Программный модуль вычисления критериальных оценок</h1>")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)

        subtitle = QLabel(
            "<p align='center'>Критериальная оценка трендовости технических функций "
            "(DGH) в патентных массивах</p>")
        v.addWidget(subtitle)
        v.addSpacing(20)

        cards = QHBoxLayout()

        # ── Режим 1 ──
        m1 = QWidget()
        m1v = QVBoxLayout(m1)
        m1v.addWidget(QLabel("<h2>Режим 1</h2>"))
        m1v.addWidget(QLabel("<b>Полный анализ патентого массива</b>"))
        m1v.addWidget(QLabel(
            "• Вход: CSV файл с патентнами\n"
            "• Выход: Критериальные оценки, сохраненная база патентов и отчет в формате PDF"
        ))
        b1 = QPushButton("Перейти к Режиму 1")
        b1.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        m1v.addStretch()
        m1v.addWidget(b1)
        cards.addWidget(m1)

        # ── Режим 2 ──
        m2 = QWidget()
        m2v = QVBoxLayout(m2)
        m2v.addWidget(QLabel("<h2>Режим 2</h2>"))
        m2v.addWidget(QLabel("<b>Быстрая оценка новых патентов</b>"))
        m2v.addWidget(QLabel(
            "• Вход: JSON файл с новыми патентами и сохранённая база патентов из режима 1\n"
            "• Выход: Критериальные оценки"
        ))
        b2 = QPushButton("Перейти к Режиму 2")
        b2.clicked.connect(lambda: self.tabs.setCurrentIndex(2))
        m2v.addStretch()
        m2v.addWidget(b2)
        cards.addWidget(m2)

        v.addLayout(cards, stretch=1)

        hint = QLabel(
            "<p align='center' style='color:#888'>Настройки путей к моделям и параметров — "
            "в меню <b>Настройки → Параметры</b>.</p>")
        v.addWidget(hint)
        return w

    def _on_tab_changed(self, idx: int):
        if idx == 2 and hasattr(self, "mode2"):
            self.mode2._refresh_bases()

    def _open_settings(self):
        dlg = SettingsDialog(self.config, self)
        if dlg.exec():
            self.statusBar().showMessage("Настройки сохранены.", 3000)

    def _about(self):
        QMessageBox.about(
            self,
            "О программе",
            "<h3>Программный модуль вычисления критериальных оценок на основе анализа патентного массива</h3>"
            "<p>Десктопное приложение для критериальной оценки "
            "трендовости технических функций (DGH) в патентах.</p>"
            "<p>Метод: «Метод формирования критериальных оценок выполняемых "
            "физическими эффектами технических функций».</p>"
            "<p>Стек: PyQt6, PyTorch (T5), Gensim (Word2Vec), "
            "scikit-learn, ReportLab.</p>"
        )
