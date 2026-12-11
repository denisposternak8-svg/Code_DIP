"""Сохранение/загрузка базы (результатов Режима 1) на диск."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List
import json
import pickle

import numpy as np

from .dgh_model import DGH


@dataclass
class AnalysisBase:
    """Сохраняемая база: матрицы + словарь + трендовые оценки."""
    name: str
    dgh_keys: List[str]
    dgh_by_key: Dict[str, DGH]
    key_to_idx: Dict[str, int]
    key_counts: Counter
    tf_matrix: np.ndarray            # 0/1 бинарная
    tf_modernized: np.ndarray        # после модернизации
    dgh_sim_matrix: np.ndarray       # несимметричная
    idf: np.ndarray                  # IDF-вектор
    years_of_patents: Dict[int, int] # patent_idx → year
    trend_dgh_by_year: Dict[int, set]
    cluster_details_by_year: Dict[int, list]
    trend_scores: Counter
    n_years: int
    patent_titles: List[str] = field(default_factory=list)
    patent_dghs: Dict[int, List[DGH]] = field(default_factory=dict)
    patent_technical_functions: List[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ── Размеры ──
    @property
    def n_patents(self) -> int:
        return self.tf_matrix.shape[0]

    @property
    def n_dgh(self) -> int:
        return len(self.dgh_keys)


def save_base(base: AnalysisBase, out_dir: str | Path) -> Path:
    """Сохраняет базу в директорию как набор файлов.

    Структура:
      base.pkl            — все python-структуры (без numpy-массивов)
      tf_matrix.npy
      tf_modernized.npy
      dgh_sim_matrix.npy
      idf.npy
      meta.json
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "tf_matrix.npy", base.tf_matrix)
    np.save(out / "tf_modernized.npy", base.tf_modernized)
    np.save(out / "dgh_sim_matrix.npy", base.dgh_sim_matrix)
    np.save(out / "idf.npy", base.idf)

    pkl_data = {
        "name": base.name,
        "dgh_keys": base.dgh_keys,
        "dgh_by_key": base.dgh_by_key,
        "key_to_idx": base.key_to_idx,
        "key_counts": base.key_counts,
        "years_of_patents": base.years_of_patents,
        "trend_dgh_by_year": base.trend_dgh_by_year,
        "cluster_details_by_year": base.cluster_details_by_year,
        "trend_scores": base.trend_scores,
        "n_years": base.n_years,
        "patent_titles": base.patent_titles,
        "patent_dghs": base.patent_dghs,
        "patent_technical_functions": base.patent_technical_functions,
        "meta": base.meta,
    }
    with open(out / "base.pkl", "wb") as f:
        pickle.dump(pkl_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    meta = {
        "name": base.name,
        "n_patents": base.n_patents,
        "n_dgh": base.n_dgh,
        "n_years": base.n_years,
        **base.meta,
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return out


def load_base(in_dir: str | Path) -> AnalysisBase:
    in_dir = Path(in_dir)
    with open(in_dir / "base.pkl", "rb") as f:
        data = pickle.load(f)
    return AnalysisBase(
        name=data["name"],
        dgh_keys=data["dgh_keys"],
        dgh_by_key=data["dgh_by_key"],
        key_to_idx=data["key_to_idx"],
        key_counts=data["key_counts"],
        tf_matrix=np.load(in_dir / "tf_matrix.npy"),
        tf_modernized=np.load(in_dir / "tf_modernized.npy"),
        dgh_sim_matrix=np.load(in_dir / "dgh_sim_matrix.npy"),
        idf=np.load(in_dir / "idf.npy"),
        years_of_patents=data["years_of_patents"],
        trend_dgh_by_year=data["trend_dgh_by_year"],
        cluster_details_by_year=data["cluster_details_by_year"],
        trend_scores=data["trend_scores"],
        n_years=data["n_years"],
        patent_titles=data.get("patent_titles", []),
        patent_dghs=data.get("patent_dghs", {}),
        patent_technical_functions=data.get("patent_technical_functions", []),
        meta=data.get("meta", {}),
    )


def list_bases(bases_dir: str | Path) -> List[dict]:
    """Список сохранённых баз (каждая — поддиректория с meta.json)."""
    root = Path(bases_dir)
    if not root.exists():
        return []
    result = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        meta_path = p / "meta.json"
        if not meta_path.exists():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["path"] = str(p)
            result.append(meta)
        except Exception:
            continue
    return result
