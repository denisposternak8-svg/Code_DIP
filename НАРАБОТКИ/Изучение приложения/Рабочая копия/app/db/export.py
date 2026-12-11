"""Экспорт AnalysisBase в 7 нормализованных CSV-файлов для PostgreSQL."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.storage import AnalysisBase


def export_base_to_csv(base: AnalysisBase, out_dir: str | Path) -> dict:
    """Сохраняет базу в CSV-таблицы для COPY FROM в PostgreSQL.

    Возвращает словарь {имя_таблицы: путь_к_файлу}.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict = {}

    # 1. patents
    titles = base.patent_titles or [""] * base.n_patents
    patents_rows = []
    for i in range(base.n_patents):
        patents_rows.append({
            "patent_id": i,
            "title": titles[i] if i < len(titles) else "",
            "date": None,  # пока не храним — только год
            "abstract": "",
            "technical_function": "",
            "dgh_raw": "",
            "year": base.years_of_patents.get(i),
        })
    p = out / "patents.csv"
    pd.DataFrame(patents_rows).to_csv(p, index=False)
    files["patents"] = str(p)

    # 2. dgh_dictionary
    dgh_rows = []
    for i, key in enumerate(base.dgh_keys):
        d = base.dgh_by_key.get(key)
        if not d:
            continue
        dgh_rows.append({
            "dgh_id": i,
            "dgh_key": key,
            "action": d.action,
            "object": d.obj,
            "object_children": "|".join(d.obj_children),
            "restriction": d.restriction,
            "restriction_children": "|".join(d.restriction_children),
            "full_str": d.full_str(),
            "frequency": base.key_counts.get(key, 0),
        })
    p = out / "dgh_dictionary.csv"
    pd.DataFrame(dgh_rows).to_csv(p, index=False)
    files["dgh_dictionary"] = str(p)

    # 3. patent_dgh
    pd_rows = []
    for p_idx, dghs in base.patent_dghs.items():
        for d in dghs:
            col = base.key_to_idx.get(d.to_key())
            if col is not None:
                pd_rows.append({
                    "patent_id": p_idx,
                    "dgh_id": col,
                    "is_direct": True,
                })
    p = out / "patent_dgh.csv"
    pd.DataFrame(pd_rows).to_csv(p, index=False)
    files["patent_dgh"] = str(p)

    # 4. dgh_similarity (sparse)
    sim_rows = []
    sim = base.dgh_sim_matrix
    n = sim.shape[0]
    for i in range(n):
        nz = np.nonzero(sim[i, :])[0]
        for j in nz:
            if i == j:
                continue
            v = float(sim[i, j])
            if v > 0:
                sim_rows.append({
                    "dgh_id_1": i,
                    "dgh_id_2": int(j),
                    "similarity": round(v, 6),
                })
    p = out / "dgh_similarity.csv"
    pd.DataFrame(sim_rows).to_csv(p, index=False)
    files["dgh_similarity"] = str(p)

    # 5. term_doc_matrix (sparse)
    tdm_rows = []
    for p_idx in range(base.n_patents):
        nz = np.nonzero(base.tf_modernized[p_idx, :])[0]
        for d_idx in nz:
            tdm_rows.append({
                "patent_id": p_idx,
                "dgh_id": int(d_idx),
                "weight": round(float(base.tf_modernized[p_idx, d_idx]), 6),
                "is_direct": bool(base.tf_matrix[p_idx, d_idx] > 0),
            })
    p = out / "term_doc_matrix.csv"
    if len(tdm_rows) > 500_000:
        chunk_size = 500_000
        for ci, start in enumerate(range(0, len(tdm_rows), chunk_size)):
            chunk = tdm_rows[start:start + chunk_size]
            pd.DataFrame(chunk).to_csv(
                out / f"term_doc_matrix_part{ci}.csv", index=False
            )
        files["term_doc_matrix"] = str(out / "term_doc_matrix_part*.csv")
    else:
        pd.DataFrame(tdm_rows).to_csv(p, index=False)
        files["term_doc_matrix"] = str(p)

    # 6. dgh_trend_scores
    trend_rows = []
    for key, score in base.trend_scores.items():
        col = base.key_to_idx.get(key)
        if col is not None:
            trend_rows.append({
                "dgh_id": col,
                "trend_score": score,
                "trend_normalized": round(score / base.n_years, 4) if base.n_years else 0.0,
                "n_years": base.n_years,
            })
    p = out / "dgh_trend_scores.csv"
    pd.DataFrame(trend_rows).to_csv(p, index=False)
    files["dgh_trend_scores"] = str(p)

    # 7. trend_by_year
    tby_rows = []
    for year, keys in base.trend_dgh_by_year.items():
        for key in keys:
            col = base.key_to_idx.get(key)
            if col is not None:
                tby_rows.append({"year": year, "dgh_id": col})
    p = out / "trend_by_year.csv"
    pd.DataFrame(tby_rows).to_csv(p, index=False)
    files["trend_by_year"] = str(p)

    return files
