"""Тесты формул подобия DGH (с моком Word2Vec)."""
from unittest.mock import MagicMock

import pytest

from app.core.dgh_model import DGH
from app.core.similarity import SimilarityCalculator


@pytest.fixture
def mock_w2v():
    m = MagicMock()
    # similarity: совпадение → 1.0, иначе 0.5
    m.similarity = lambda a, b: 1.0 if a == b else 0.5
    m.most_similar = lambda w, topn=10: [("syn1", 0.6)]
    return m


def test_K_D_identical(mock_w2v):
    sim = SimilarityCalculator(w2v=mock_w2v, min_kd=0.0, min_kg=0.0)
    d1 = DGH(action="повышение", obj="x")
    d2 = DGH(action="повышение", obj="y")
    assert sim.K_D(d1, d2) == 1.0


def test_K_G_with_children(mock_w2v):
    sim = SimilarityCalculator(w2v=mock_w2v, min_kd=0.0, min_kg=0.0)
    d1 = DGH(action="a", obj="общий", obj_children=["работа"])
    d2 = DGH(action="a", obj="общий", obj_children=["работа", "узел"])
    assert sim.K_G(d1, d2) == 1.0
    # совпадающий ребёнок → S=1.0 → K_G_C=1.0
    assert sim.K_G_C(d1, d2) == 1.0


def test_K_DGH_below_threshold(mock_w2v):
    # min_kd=0.9 → 0.5 < 0.9 → ранний выход = 0
    mock_w2v.similarity = lambda a, b: 1.0 if a == b else 0.5
    sim = SimilarityCalculator(w2v=mock_w2v, min_kd=0.9, min_kg=0.0)
    d1 = DGH(action="a", obj="x")
    d2 = DGH(action="b", obj="x")
    assert sim.K_DGH(d1, d2) == 0.0


def test_K_DGH_asymmetric(mock_w2v):
    """Несимметричность из-за деления на N_ПОЗ первого аргумента."""
    sim = SimilarityCalculator(w2v=mock_w2v, min_kd=0.0, min_kg=0.0)
    d1 = DGH(action="a", obj="общий", obj_children=["x", "y", "z"])
    d2 = DGH(action="a", obj="общий", obj_children=["x"])
    # K_G_C(d1, d2): N_ПОЗ=3 — для каждого из x,y,z ищем лучший в [x] → 1+0.5+0.5 / 3
    # K_G_C(d2, d1): N_ПОЗ=1 — для x в [x,y,z] → 1.0 / 1
    assert sim.K_G_C(d1, d2) != sim.K_G_C(d2, d1)
