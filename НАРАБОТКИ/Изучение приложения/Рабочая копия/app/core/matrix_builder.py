"""Создание начальной терм-документная матрицы, попарное сравнение всех DGH патентов, модернизация матрицы"""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Tuple

import numpy as np

from .dgh_model import DGH
from .similarity import SimilarityCalculator


ProgressCb = Callable[[int, int, str], None]


def _noop_progress(done: int, total: int, msg: str) -> None:
    pass


def build_dgh_dictionary(
    patent_dghs: Dict[int, List[DGH]],
) -> Tuple[List[str], Dict[str, DGH], Dict[str, int], Counter]:
    """Собирает уникальные DGH из всех патентов.

    Возвращает:
      dgh_keys        — упорядоченный список ключей D|G|H
      dgh_by_key      — первая встреченная DGH для каждого ключа
      key_to_idx      — поулчение ключа-индекса столбца
      key_counts      — частота встреаемости
    """
    key_counts: Counter = Counter()
    dgh_by_key: Dict[str, DGH] = {}
    for dghs in patent_dghs.values():
        for d in dghs:
            k = d.to_key()
            key_counts[k] += 1
            if k not in dgh_by_key:
                dgh_by_key[k] = d

    dgh_keys = [k for k, _ in key_counts.most_common()]
    key_to_idx = {k: i for i, k in enumerate(dgh_keys)}
    return dgh_keys, dgh_by_key, key_to_idx, key_counts


def build_term_doc_matrix(
    n_patents: int,
    patent_dghs: Dict[int, List[DGH]],
    key_to_idx: Dict[str, int],
) -> np.ndarray:
    """Бинарная 0/1 матрица Patent × DGH."""
    n_dgh = len(key_to_idx)
    tf = np.zeros((n_patents, n_dgh), dtype=np.float32)
    for p_idx, dghs in patent_dghs.items():
        for d in dghs:
            col = key_to_idx.get(d.to_key())
            if col is not None:
                tf[p_idx, col] = 1.0
    return tf


def build_dgh_similarity_matrix(
    dgh_keys: List[str],
    dgh_by_key: Dict[str, DGH],
    sim: SimilarityCalculator,
    threshold: float,
    w2v_topn: int = 10,
    on_progress: ProgressCb = _noop_progress,
) -> np.ndarray:
    """Несимметричная матрица схожести DGH × DGH.

    Оптимизация: сравниваем только DGH, действия которых связаны через
    контекстные-синонимы.
    """
    n = len(dgh_keys)
    mat = np.eye(n, dtype=np.float32)

    # Группы действий и карта синонимов
    dgh_by_action: Dict[str, List[str]] = defaultdict(list)
    for k in dgh_keys:
        dgh_by_action[k.split("|")[0]].append(k)

    action_syns: Dict[str, set] = {}
    for action in dgh_by_action:
        syns = {action}
        for syn, score in sim.w2v.most_similar(action, topn=w2v_topn):
            if score >= 0.4:
                syns.add(syn)
        action_syns[action] = syns

    total = n
    for i in range(n):
        if i % 50 == 0:
            on_progress(i, total, "Попарное подобие DGH")
        key_i = dgh_keys[i]
        action_i = key_i.split("|")[0]
        d_i = dgh_by_key[key_i]
        cand_i = action_syns.get(action_i, {action_i})

        for j in range(i + 1, n):
            key_j = dgh_keys[j]
            action_j = key_j.split("|")[0]
            if action_j not in cand_i and action_i not in action_syns.get(action_j, set()):
                continue

            d_j = dgh_by_key[key_j]
            sim_ij = sim.K_DGH(d_i, d_j)
            sim_ji = sim.K_DGH(d_j, d_i)

            if sim_ij >= threshold:
                mat[i, j] = sim_ij
            if sim_ji >= threshold:
                mat[j, i] = sim_ji

    on_progress(total, total, "Попарное подобие DGH — готово")
    return mat


def modernize_matrix(
    tf: np.ndarray,
    dgh_sim: np.ndarray,
    on_progress: ProgressCb = _noop_progress,
) -> np.ndarray:
    """Модернизация: для каждого P_j в отсутствующих DGH_i
    ставится max(K_DGH) среди столбцов DGH, присутствующих в P_j.
    """
    n_patents = tf.shape[0]
    mod = tf.copy()
    for p_idx in range(n_patents):
        if p_idx % 200 == 0:
            on_progress(p_idx, n_patents, "Модернизация матрицы")
        present = np.where(tf[p_idx, :] > 0)[0]
        if len(present) == 0:
            continue
        absent = np.where(tf[p_idx, :] == 0)[0]
        if len(absent) == 0:
            continue
        sims = dgh_sim[absent][:, present]
        max_sim = sims.max(axis=1)
        mask = max_sim > 0
        mod[p_idx, absent[mask]] = max_sim[mask]
    on_progress(n_patents, n_patents, "Модернизация — готово")
    return mod


def tfidf_weight(tf_mod: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Поэлементно умножает строки на IDF-вектор столбцов."""
    n_patents = tf_mod.shape[0]
    doc_freq = (tf_mod > 0).sum(axis=0)
    doc_freq = np.maximum(doc_freq, 1)
    idf = np.log(n_patents / doc_freq)
    return tf_mod * idf, idf
