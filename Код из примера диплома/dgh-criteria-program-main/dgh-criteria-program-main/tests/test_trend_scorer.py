"""Тесты критериальной оценки трендовости."""
from collections import Counter

from app.core.trend_scorer import compute_trend_scores, normalize_score


def test_compute_trend_scores_basic():
    trend_by_year = {
        2020: {"k1", "k2"},
        2021: {"k1"},
        2022: {"k1", "k3"},
    }
    scores = compute_trend_scores(trend_by_year)
    assert scores["k1"] == 3
    assert scores["k2"] == 1
    assert scores["k3"] == 1


def test_compute_trend_scores_empty():
    assert compute_trend_scores({}) == Counter()


def test_normalize_score_zero_years():
    assert normalize_score(5, 0) == 0.0
    assert normalize_score(3, 6) == 0.5
