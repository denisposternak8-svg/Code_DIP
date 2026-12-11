"""Обёртка над Word2Vec: загрузка моделей, similarity слов."""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple

from gensim.models import Word2Vec


class Word2VecService:
    def __init__(self, skipgram_path: str, cbow_path: str, mode: str = "skipgram"):
        self.skipgram_path = skipgram_path
        self.cbow_path = cbow_path
        self.mode = mode
        self._skipgram = None
        self._cbow = None
        self._active = None

    def load(self, mode: str | None = None) -> None:
        if mode:
            self.mode = mode
        if self.mode == "skipgram":
            if self._skipgram is None:
                self._skipgram = Word2Vec.load(self.skipgram_path)
            self._active = self._skipgram
        else:
            if self._cbow is None:
                self._cbow = Word2Vec.load(self.cbow_path)
            self._active = self._cbow

    @property
    def model(self):
        if self._active is None:
            self.load()
        return self._active

    def similarity(self, w1: str, w2: str) -> float:
        if w1 == w2:
            return 1.0
        wv = self.model.wv
        if w1 in wv and w2 in wv:
            return max(0.0, float(wv.similarity(w1, w2)))
        return 0.0

    def most_similar(self, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        wv = self.model.wv
        if word not in wv:
            return []
        return [(w, float(s)) for w, s in wv.most_similar(word, topn=topn)]

    @staticmethod
    def available(skipgram_path: str, cbow_path: str) -> dict:
        return {
            "skipgram": Path(skipgram_path).exists(),
            "cbow": Path(cbow_path).exists(),
        }
