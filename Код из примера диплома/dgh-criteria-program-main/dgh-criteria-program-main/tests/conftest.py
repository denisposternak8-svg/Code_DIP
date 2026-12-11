"""Общие фикстуры для тестов."""
from __future__ import annotations
from collections import Counter
from typing import Dict, List

import numpy as np
import pytest

from app.core.dgh_model import DGH
from app.core.storage import AnalysisBase


@pytest.fixture
def sample_dgh_list() -> List[DGH]:
    """5 тестовых DGH с разной структурой."""
    return [
        DGH(action="повышение", obj="эффективность",
            obj_children=["работа"], restriction="двигатель"),
        DGH(action="повышение", obj="надёжность",
            restriction="узел", restriction_children=["крепление"]),
        DGH(action="снижение", obj="расход",
            obj_children=["топливо"], restriction=""),
        DGH(action="увеличение", obj="мощность", restriction="турбина"),
        DGH(action="повышение", obj="эффективность",
            obj_children=["работа"], restriction="механизм"),
    ]


@pytest.fixture
def sample_patent_dghs(sample_dgh_list) -> Dict[int, List[DGH]]:
    """3 патента, каждый с 1-3 DGH (есть пересечения)."""
    return {
        0: [sample_dgh_list[0], sample_dgh_list[2]],
        1: [sample_dgh_list[0], sample_dgh_list[1]],
        2: [sample_dgh_list[3], sample_dgh_list[4]],
    }


@pytest.fixture
def sample_base(sample_patent_dghs) -> AnalysisBase:
    """Минимальный AnalysisBase для тестов storage / export."""
    keys: List[str] = []
    dgh_by_key: Dict[str, DGH] = {}
    counts: Counter = Counter()
    for dghs in sample_patent_dghs.values():
        for d in dghs:
            k = d.to_key()
            counts[k] += 1
            if k not in dgh_by_key:
                dgh_by_key[k] = d
                keys.append(k)
    key_to_idx = {k: i for i, k in enumerate(keys)}

    n_p = len(sample_patent_dghs)
    n_d = len(keys)
    tf = np.zeros((n_p, n_d), dtype=np.float32)
    for p_idx, dghs in sample_patent_dghs.items():
        for d in dghs:
            tf[p_idx, key_to_idx[d.to_key()]] = 1.0

    return AnalysisBase(
        name="test_base",
        dgh_keys=keys,
        dgh_by_key=dgh_by_key,
        key_to_idx=key_to_idx,
        key_counts=counts,
        tf_matrix=tf,
        tf_modernized=tf.copy(),
        dgh_sim_matrix=np.eye(n_d, dtype=np.float32),
        idf=np.ones(n_d, dtype=np.float32),
        years_of_patents={0: 2020, 1: 2021, 2: 2022},
        trend_dgh_by_year={
            2020: {keys[0]},
            2021: {keys[0], keys[1]},
            2022: {keys[3]},
        },
        cluster_details_by_year={
            2020: [{"id": 0, "n": 1, "max_d": 0.0, "avg_d": 0.0,
                    "dghs": [(keys[0], 1.0)], "patent_indices": [0],
                    "subclusters": [], "is_trend": True}],
        },
        trend_scores=Counter({keys[0]: 2, keys[1]: 1, keys[3]: 1}),
        n_years=3,
        patent_titles=["Патент 1", "Патент 2", "Патент 3"],
        patent_dghs=sample_patent_dghs,
        patent_technical_functions=["функция 1", "функция 2", "функция 3"],
        meta={"csv_source": "test.csv", "n_patents": 3, "n_dgh": n_d},
    )
