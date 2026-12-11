"""Обёртка над внешним скриптом DGH_extractor.py."""
from __future__ import annotations
from pathlib import Path
from typing import Callable, Optional


class DGHExtractorService:
    def __init__(self, script_path: str):
        self.script_path = script_path
        self._extract_fn: Optional[Callable[[str], str]] = None

    def available(self) -> bool:
        return Path(self.script_path).exists()

    def load(self) -> None:
        if self._extract_fn is not None:
            return
        import importlib.util
        spec = importlib.util.spec_from_file_location("dgh_extractor_ext", self.script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Не удалось загрузить {self.script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._extract_fn = module.extract_dgh

    def extract(self, technical_function: str) -> str:
        if not technical_function or not technical_function.strip():
            return ""
        if self._extract_fn is None:
            self.load()
        return self._extract_fn(technical_function)
