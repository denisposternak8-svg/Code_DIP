"""Расчет коэффициентов подобия"""
from __future__ import annotations
from typing import Dict, List

from .dgh_model import DGH
from .word2vec_service import Word2VecService


class SimilarityCalculator:
    """Считает K_D, K_G, K_H, K_DGH для пар DGH.
    """

    def __init__(
        self,
        w2v: Word2VecService,
        min_kd: float = 0.4,
        min_kg: float = 0.4,
        idf_scores: Dict[str, float] | None = None,
        idf_threshold: float = -1.0,
    ):
        self.w2v = w2v
        self.min_kd = min_kd
        self.min_kg = min_kg
        self.idf_scores = idf_scores or {}
        self.idf_threshold = idf_threshold

    # ── Фильтр по IDF ──
    def _filter_idf(self, terms: List[str]) -> List[str]:
        if not self.idf_scores:
            return terms
        return [t for t in terms if self.idf_scores.get(t, 999.0) >= self.idf_threshold]

    # ── Формула 4/7: S(t1, t2) ──
    def _S(self, t1: str, t2: str) -> float:
        return self.w2v.similarity(t1, t2)

    def _children_sim(self, ch_poz: List[str], ch_pod: List[str]) -> float:
        """Σ max(S(t1,t2)) / N_ПОЗ.

        При пустом ПОЗ возвращает 1.0 — даёт на тесте из статьи итог ≈ 0.8.
        """
        if not ch_poz:
            return 1.0
        if not ch_pod:
            return 0.0
        total = 0.0
        for t1 in ch_poz:
            best = max((self._S(t1, t2) for t2 in ch_pod), default=0.0)
            total += best
        return total / len(ch_poz)

    # ── Формула 1: K^D ──
    def K_D(self, d1: DGH, d2: DGH) -> float:
        return self.w2v.similarity(d1.action, d2.action)

    # ── Формула 2: K^G ──
    def K_G(self, d1: DGH, d2: DGH) -> float:
        if not d1.obj or not d2.obj:
            return 0.0
        return 1.0 if d1.obj == d2.obj else 0.0

    # ── Формула 3: K^G_C ──
    def K_G_C(self, d1: DGH, d2: DGH) -> float:
        if self.K_G(d1, d2) == 0.0:
            return 0.0
        return self._children_sim(
            self._filter_idf(d1.obj_children),
            self._filter_idf(d2.obj_children),
        )

    # ── Формула 5: K^H ──
    def K_H(self, d1: DGH, d2: DGH) -> float:
        if not d1.restriction and not d2.restriction:
            return 1.0
        if not d1.restriction or not d2.restriction:
            return 0.0
        return 1.0 if d1.restriction == d2.restriction else 0.0

    # ── Формула 6: K^H_C ──
    def K_H_C(self, d1: DGH, d2: DGH) -> float:
        if self.K_H(d1, d2) == 0.0:
            return 0.0
        return self._children_sim(
            self._filter_idf(d1.restriction_children),
            self._filter_idf(d2.restriction_children),
        )

    # ── Формула 8: K_DGH (с ранними выходами) ──
    def K_DGH(self, d1: DGH, d2: DGH) -> float:
        kd = self.K_D(d1, d2)
        if kd < self.min_kd:
            return 0.0
        kg = self.K_G(d1, d2)
        kg_c = self.K_G_C(d1, d2)
        g_part = (kg + kg_c) / 2.0
        if g_part < self.min_kg:
            return 0.0
        kh = self.K_H(d1, d2)
        kh_c = self.K_H_C(d1, d2)
        h_part = (kh + kh_c) / 2.0
        return min((kd + g_part + h_part) / 3.0, 1.0)

    def K_DGH_detailed(self, d1: DGH, d2: DGH) -> dict:
        kd = self.K_D(d1, d2)
        kg = self.K_G(d1, d2)
        kg_c = self.K_G_C(d1, d2)
        kh = self.K_H(d1, d2)
        kh_c = self.K_H_C(d1, d2)
        g_part = (kg + kg_c) / 2.0
        h_part = (kh + kh_c) / 2.0
        k = 0.0 if (kd < self.min_kd or g_part < self.min_kg) else (kd + g_part + h_part) / 3.0
        return {
            "K_D": kd, "K_G": kg, "K_G_C": kg_c, "(K_G+K_G_C)/2": g_part,
            "K_H": kh, "K_H_C": kh_c, "(K_H+K_H_C)/2": h_part,
            "K_DGH": min(k, 1.0),
        }
