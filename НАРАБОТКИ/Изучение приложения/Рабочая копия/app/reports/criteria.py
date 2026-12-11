"""Расчёт критериальных оценок TI1 и TI2.

TI1 — текущая популярность функции: частота упоминаний пары D+G в патентном
      массиве за период (на основе TF).
TI2 — потенциал развития: трендовость функции (стабильные и новые тренды).

"""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Optional

from ..core.storage import AnalysisBase


def _dg_representatives(base: AnalysisBase) -> dict[tuple[str, str], dict]:
    """Формирование количественной оценки по частоте упоминаний "Объект" + "Дейтсвие".

    Логика перенесена из _top_dg_with_patents: берётся первый DGH патента,
    патенты группируются по (action, obj), в группе оставляется патент с
    максимальной суммой строки модернизированной TF-матрицы.
    """
    row_sums = base.tf_modernized.sum(axis=1)
    best: dict[tuple[str, str], dict] = {}
    for p_idx in range(base.n_patents):
        dghs = base.patent_dghs.get(p_idx, [])
        if not dghs:
            continue
        dgh = dghs[0]
        dg = (dgh.action, dgh.obj)
        s = float(row_sums[p_idx])
        cur = best.get(dg)
        if cur is None or s > cur["tf_sum"]:
            best[dg] = {"p_idx": p_idx, "tf_sum": s, "dgh": dgh}
    return best


def compute_ti1_top_dg(base: AnalysisBase, top_n: int = 50) -> tuple[list[dict], int]:
    """TI1 — популярность D+G по частоте упоминаний (метрика TF).

    tf_sum  — сумма строки tf_modernized лучшего патента-представителя группы.
    h_variants — число уникальных H-вершин у этой пары (D, G).

    Возврат: список патентов, отсортированных по частоте встречаемости
    """
    freq: Counter = Counter()
    h_by_dg: dict[tuple[str, str], set] = defaultdict(set)
    for key, cnt in base.key_counts.items():
        parts = key.split("|")
        if len(parts) != 3:
            continue
        d, g, h = parts
        if not d and not g:
            continue
        freq[(d, g)] += cnt
        h_by_dg[(d, g)].add(h)

    reps = _dg_representatives(base)
    total_groups = len(freq)

    ordered = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    rows: list[dict] = []
    for rank, ((d, g), f) in enumerate(ordered[:top_n], 1):
        rep = reps.get((d, g))
        rows.append({
            "rank": rank,
            "d": d,
            "g": g,
            "freq": int(f),
            "tf_sum": rep["tf_sum"] if rep else None,
            "p_idx": rep["p_idx"] if rep else None,
            "dgh": rep["dgh"] if rep else None,
            "h_variants": len(h_by_dg[(d, g)]),
        })
    return rows, total_groups


def compute_ti2_trends(base: AnalysisBase, threshold_pct: float = 0.8,
                       limit: int = 20) -> dict:
    """TI2 — трендовость функций: стабильные и новые тренды.
    """
    n_years = base.n_years
    threshold_abs = int(n_years * threshold_pct)

    def _desc(k: str) -> str:
        d = base.dgh_by_key.get(k)
        return d.full_str() if d else k

    stable_all = [(int(v), k) for k, v in base.trend_scores.items()
                  if v >= n_years * threshold_pct]
    stable_all.sort(key=lambda x: -x[0])
    stable = [(score, k, _desc(k)) for score, k in stable_all[:limit]]

    new: list[tuple[list[int], str, str]] = []
    new_total = 0
    years_sorted = sorted(base.trend_dgh_by_year.keys())
    if len(years_sorted) >= 3:
        last_3 = years_sorted[-3:]
        recent: set = set()
        for y in last_3:
            recent |= base.trend_dgh_by_year[y]
        earlier: set = set()
        for y in years_sorted[:-3]:
            earlier |= base.trend_dgh_by_year[y]
        emerging = list(recent - earlier)
        new_total = len(emerging)
        for k in emerging[:limit]:
            yrs = [y for y in last_3 if k in base.trend_dgh_by_year[y]]
            new.append((yrs, k, _desc(k)))

    return {
        "stable": stable,
        "new": new,
        "threshold_pct": threshold_pct,
        "threshold_abs": threshold_abs,
        "n_years": n_years,
        "stable_total": len(stable_all),
        "new_total": new_total,
    }
