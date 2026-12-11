"""Кластеризация патентного массива"""
from __future__ import annotations
from collections import defaultdict
from typing import Callable, Dict, List

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .dgh_model import DGH


ProgressCb = Callable[[int, int, str], None]


def _noop(done: int, total: int, msg: str) -> None:
    pass


def subcluster_by_h_vertex(
    patent_indices: List[int],
    patent_dghs: Dict[int, List[DGH]],
    max_clusters: int = 3,
    min_size: int = 5,
) -> List[dict]:
    """Группирует патенты по вершине H ("Ограничение)" в их DGH.

    Один патент может попасть в несколько подкластеров (если имеет
    несколько DGH с разными H-вершинами).
    """
    by_h: Dict[str, Dict[int, List[DGH]]] = defaultdict(lambda: defaultdict(list))
    for p_idx in patent_indices:
        for dgh in patent_dghs.get(p_idx, []):
            if dgh.restriction:
                by_h[dgh.restriction][p_idx].append(dgh)

    if not by_h:
        return []

    sorted_items = sorted(by_h.items(), key=lambda kv: -len(kv[1]))
    subclusters = []
    for h_vertex, patents_map in sorted_items:
        if len(subclusters) >= max_clusters:
            break
        if len(patents_map) < min_size:
            continue
        subclusters.append({
            "h_vertex": h_vertex,
            "n": len(patents_map),
            "patent_indices": list(patents_map.keys()),
            "matching_dghs": {k: v for k, v in patents_map.items()},
        })
    return subclusters


def cluster_by_years(
    tf_tfidf: np.ndarray,
    years_of_patents: Dict[int, int],
    patent_dghs: Dict[int, List[DGH]],
    dgh_keys: List[str],
    n_clusters_max: int = 150,
    top_clusters: int = 30,
    fuzzy_threshold: float = 0.2,
    min_cluster_size_pct: float = 0.02,
    min_cluster_size_abs: int = 3,
    max_sub_clusters: int = 3,
    min_for_subcluster: int = 10,
    min_subcluster_size: int = 5,
    on_progress: ProgressCb = _noop,
) -> tuple[Dict[int, set], Dict[int, list]]:
    """Кластеризация с помощью K-means по терм-документной матрице для каждого года.
    В результате получаются трендовые DGH.

    Возвращает:
      trend_dgh_by_year       — year → set(dgh_key)
      cluster_details_by_year — year → list(cluster_info)
    """
    by_year: Dict[int, List[int]] = defaultdict(list)
    for p_idx, y in years_of_patents.items():
        by_year[y].append(p_idx)

    years = sorted(by_year.keys())
    trend_dgh_by_year: Dict[int, set] = {}
    cluster_details_by_year: Dict[int, list] = {}

    for yi, year in enumerate(years):
        on_progress(yi, len(years), f"Кластеризация {year}")
        yr_idx = by_year[year]
        n_yr = len(yr_idx)
        if n_yr < 5:
            continue

        yr_mat = tf_tfidf[yr_idx, :]
        nz_cols = np.where(yr_mat.sum(axis=0) > 0)[0]
        if len(nz_cols) < 2:
            continue
        yr_mat_f = yr_mat[:, nz_cols]

        n_cl = min(n_clusters_max, max(2, int(np.sqrt(n_yr) * 1.5)),
                   n_yr - 1, len(nz_cols))
        if n_cl < 2:
            continue

        km = KMeans(n_clusters=n_cl, random_state=42, n_init=10, max_iter=300)
        labels = km.fit_predict(yr_mat_f)
        centroids = km.cluster_centers_
        dists = cdist(yr_mat_f, centroids, metric="euclidean")

        yr_idx_arr = np.array(yr_idx)
        cl_info = []
        for c in range(n_cl):
            mask = labels == c
            if mask.sum() == 0:
                continue
            cl_dghs = []
            for col_local, w in enumerate(centroids[c]):
                if w >= fuzzy_threshold:
                    cl_dghs.append((dgh_keys[nz_cols[col_local]], float(w)))
            cl_dghs.sort(key=lambda x: -x[1])

            p_indices = yr_idx_arr[mask].tolist()
            subclusters = []
            if int(mask.sum()) >= min_for_subcluster and cl_dghs:
                subclusters = subcluster_by_h_vertex(
                    p_indices, patent_dghs,
                    max_clusters=max_sub_clusters,
                    min_size=min_subcluster_size,
                )

            cl_info.append({
                "id": int(c),
                "n": int(mask.sum()),
                "max_d": float(dists[mask, c].max()),
                "avg_d": float(dists[mask, c].mean()),
                "dghs": cl_dghs,
                "patent_indices": p_indices,
                "subclusters": subclusters,
            })

        cl_info.sort(key=lambda x: (-x["n"], x["max_d"]))

        min_cl_size = max(min_cluster_size_abs, int(n_yr * min_cluster_size_pct))
        top_cl = []
        for cl in cl_info:
            if len(top_cl) >= top_clusters:
                break
            if cl["dghs"] and cl["n"] >= min_cl_size:
                top_cl.append(cl)

        top_ids = {cl["id"] for cl in top_cl}
        for cl in cl_info:
            cl["is_trend"] = cl["id"] in top_ids

        trend_keys: set = set()
        for cl in top_cl:
            for dgh_key, _ in cl["dghs"]:
                trend_keys.add(dgh_key)

        cluster_details_by_year[year] = cl_info
        if trend_keys:
            trend_dgh_by_year[year] = trend_keys

    on_progress(len(years), len(years), "Кластеризация — готово")
    return trend_dgh_by_year, cluster_details_by_year
