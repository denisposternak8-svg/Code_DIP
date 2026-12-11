"""Критериальная оценка DGH"""
from __future__ import annotations
from collections import Counter
from typing import Dict


def compute_trend_scores(trend_dgh_by_year: Dict[int, set]) -> Counter:
    """Score(DGH_i) = в скольких годах DGH был трендовым."""
    scores: Counter = Counter()
    for year, keys in trend_dgh_by_year.items():
        for k in keys:
            scores[k] += 1
    return scores


def normalize_score(score: int, n_years: int) -> float:
    return score / n_years if n_years > 0 else 0.0
