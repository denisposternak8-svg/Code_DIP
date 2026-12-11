"""Полный анализ патентного массива в первом режиме"""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import AppConfig
from .clustering import cluster_by_years
from .dgh_model import DGH, parse_dgh_string
from .dgh_extractor_wrapper import DGHExtractorService
from .matrix_builder import (
    build_dgh_dictionary,
    build_term_doc_matrix,
    build_dgh_similarity_matrix,
    modernize_matrix,
    tfidf_weight,
)
from .similarity import SimilarityCalculator
from .storage import AnalysisBase
from .t5_extractor import T5Extractor
from .trend_scorer import compute_trend_scores
from .word2vec_service import Word2VecService


# Callback: (step_idx, step_total, step_name, substep_done, substep_total, msg)
ProgressCb = Callable[[int, int, str, int, int, str], None]


def _noop_pb(*args, **kwargs) -> None:
    pass


def _detect_column(df: pd.DataFrame, *candidates: str) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _extract_year(v) -> Optional[int]:
    m = re.search(r"(\d{4})", str(v))
    return int(m.group(1)) if m else None


STEPS_MODE1 = [
    "T5: извлечение технических функций",
    "DGH_extractor: извлечение DGH",
    "Парсинг DGH",
    "Начальная терм-документная матрица",
    "Попарное подобие DGH",
    "Модернизация матрицы",
    "TF-IDF взвешивание",
    "Кластеризация по годам",
    "Критериальная оценка",
]


def run_full_analysis(
    csv_path: str,
    base_name: str,
    config: AppConfig,
    on_progress: ProgressCb = _noop_pb,
    on_log: Callable[[str], None] | None = None,
) -> AnalysisBase:
    """Полный пайплайн Режима 1."""
    log = on_log or (lambda msg: None)
    n_steps = len(STEPS_MODE1)

    def step(i: int, sub_done: int = 0, sub_total: int = 1, msg: str = ""):
        on_progress(i, n_steps, STEPS_MODE1[i], sub_done, sub_total, msg)

    # ── Загрузка CSV ──
    log(f"Загрузка {csv_path}...")
    df = pd.read_csv(csv_path)
    log(f"Загружено {len(df)} строк, столбцы: {list(df.columns)}")

    abstract_col = _detect_column(df, "abstract", "referat")
    date_col = _detect_column(df, "priorityDate", "publications", "date")
    tf_col = _detect_column(df, "technical_function")
    dgh_col = _detect_column(df, "DGH")
    title_col = _detect_column(df, "title")

    if abstract_col is None and tf_col is None and dgh_col is None:
        raise ValueError(
            "В CSV не найдено ни одного из: abstract/referat, technical_function, DGH"
        )

    # ── Шаг 1: T5 (если technical_function пуст) ──
    step(0, 0, len(df), "Подготовка T5")
    tf_values: List[str] = df[tf_col].fillna("").astype(str).tolist() if tf_col else [""] * len(df)
    if abstract_col and any(not v.strip() for v in tf_values):
        t5 = T5Extractor(
            model_path=config.t5_model_path,
            tokenizer_path=config.t5_tokenizer_path,
            device=config.t5_device,
            use_fp16=config.t5_use_fp16,
            max_new_tokens=config.t5_max_new_tokens,
            greedy=config.t5_greedy,
            batch_size=config.t5_batch_size,
        )
        if t5.available():
            log("Загрузка T5-модели...")
            t5.load()
            log(f"T5: device={t5.device_str()}, fp16={t5._fp16_active}, "
                f"greedy={config.t5_greedy}, bs={t5.effective_batch_size()}")

            indices_to_fill = [
                i for i, tf in enumerate(tf_values)
                if not tf.strip() and str(df[abstract_col].iloc[i] or "").strip()
            ]
            total_to_fill = len(indices_to_fill)
            bs = t5.effective_batch_size()
            done = 0
            for batch_start in range(0, total_to_fill, bs):
                batch_idx = indices_to_fill[batch_start: batch_start + bs]
                batch_texts = [str(df[abstract_col].iloc[i] or "") for i in batch_idx]
                try:
                    results = t5.extract_batch(batch_texts)
                except Exception as e:
                    log(f"T5 ошибка на батче {batch_start}-{batch_start+len(batch_idx)}: {e}")
                    results = ["" for _ in batch_texts]
                for i, res in zip(batch_idx, results):
                    tf_values[i] = res
                done += len(batch_idx)
                step(0, done, total_to_fill, f"T5 {done}/{total_to_fill}")
            log(f"T5 завершён: обработано {total_to_fill} абстрактов")
        else:
            log("T5-модель не найдена — пропускаем шаг")
    step(0, len(df), len(df), "T5 — готово")

    # ── Шаг 2: DGH_extractor (если DGH пуст) ──
    step(1, 0, len(df), "Подготовка DGH_extractor")
    dgh_values: List[str] = df[dgh_col].fillna("").astype(str).tolist() if dgh_col else [""] * len(df)
    if any(not v.strip() for v in dgh_values):
        extractor = DGHExtractorService(config.dgh_extractor_path)
        if extractor.available():
            extractor.load()
            for i, dgh in enumerate(dgh_values):
                if not dgh.strip() and tf_values[i].strip():
                    try:
                        dgh_values[i] = extractor.extract(tf_values[i])
                    except Exception as e:
                        log(f"DGH extractor ошибка на строке {i}: {e}")
                if i % 200 == 0:
                    step(1, i, len(df), "DGH_extractor")
        else:
            log("DGH_extractor не найден — пропускаем")
    step(1, len(df), len(df), "DGH_extractor — готово")

    # ── Шаг 3: Парсинг DGH ──
    step(2, 0, len(df), "Парсинг DGH")
    patent_dghs: Dict[int, List[DGH]] = {}
    skipped = 0
    for i, dgh_str in enumerate(dgh_values):
        dghs = parse_dgh_string(dgh_str)
        patent_dghs[i] = dghs
        if not dghs:
            skipped += 1
        if i % 500 == 0:
            step(2, i, len(df), "Парсинг")
    n_all = sum(len(v) for v in patent_dghs.values())
    log(f"Распарсено DGH: {n_all} (пропущено патентов: {skipped})")
    step(2, len(df), len(df), "Парсинг — готово")

    # ── Словарь уникальных DGH ──
    dgh_keys, dgh_by_key, key_to_idx, key_counts = build_dgh_dictionary(patent_dghs)
    n_dgh = len(dgh_keys)
    n_patents = len(df)
    log(f"Уникальных DGH: {n_dgh}, патентов: {n_patents}")

    # ── Шаг 4: начальная матрица ──
    step(3, 0, 1, "Начальная матрица")
    tf_matrix = build_term_doc_matrix(n_patents, patent_dghs, key_to_idx)
    step(3, 1, 1, f"Начальная матрица {tf_matrix.shape}")

    # ── Шаг 5: попарное подобие ──
    step(4, 0, n_dgh, "Word2Vec")
    w2v = Word2VecService(config.w2v_skipgram_path, config.w2v_cbow_path, config.w2v_model_mode)
    w2v.load()
    sim = SimilarityCalculator(
        w2v=w2v,
        min_kd=config.min_kd_threshold,
        min_kg=config.min_kg_threshold,
        idf_threshold=config.idf_threshold,
    )

    def pb_inner(done: int, total: int, msg: str):
        step(4, done, total, msg)

    dgh_sim = build_dgh_similarity_matrix(
        dgh_keys, dgh_by_key, sim,
        threshold=config.dgh_similarity_threshold,
        w2v_topn=config.word2vec_topn,
        on_progress=pb_inner,
    )

    # ── Шаг 6: модернизация ──
    def pb_mod(done: int, total: int, msg: str):
        step(5, done, total, msg)

    tf_mod = modernize_matrix(tf_matrix, dgh_sim, on_progress=pb_mod)

    # ── Шаг 7: TF-IDF ──
    step(6, 0, 1, "TF-IDF")
    tf_tfidf, idf = tfidf_weight(tf_mod)
    step(6, 1, 1, "TF-IDF — готово")

    # ── Шаг 8: годы и кластеризация ──
    years_of_patents: Dict[int, int] = {}
    if date_col:
        for i, v in enumerate(df[date_col].astype(str).tolist()):
            y = _extract_year(v)
            if y:
                years_of_patents[i] = y

    def pb_cl(done: int, total: int, msg: str):
        step(7, done, total, msg)

    trend_dgh_by_year, cluster_details_by_year = cluster_by_years(
        tf_tfidf=tf_tfidf,
        years_of_patents=years_of_patents,
        patent_dghs=patent_dghs,
        dgh_keys=dgh_keys,
        n_clusters_max=config.n_clusters_max,
        top_clusters=config.top_clusters,
        fuzzy_threshold=config.fuzzy_threshold,
        min_cluster_size_pct=config.min_cluster_size_pct,
        min_cluster_size_abs=config.min_cluster_size_abs,
        max_sub_clusters=config.max_sub_clusters,
        min_for_subcluster=config.min_for_subcluster,
        min_subcluster_size=config.min_subcluster_size,
        on_progress=pb_cl,
    )
    n_years = len(trend_dgh_by_year)
    log(f"Кластеризация для {n_years} лет")

    # ── Шаг 9: критериальная оценка ──
    step(8, 0, 1, "Критериальная оценка")
    trend_scores = compute_trend_scores(trend_dgh_by_year)
    step(8, 1, 1, f"Score посчитан для {len(trend_scores)} DGH")

    titles = df[title_col].fillna("").astype(str).tolist() if title_col else [""] * len(df)

    base = AnalysisBase(
        name=base_name,
        dgh_keys=dgh_keys,
        dgh_by_key=dgh_by_key,
        key_to_idx=key_to_idx,
        key_counts=key_counts,
        tf_matrix=tf_matrix,
        tf_modernized=tf_mod,
        dgh_sim_matrix=dgh_sim,
        idf=idf,
        years_of_patents=years_of_patents,
        trend_dgh_by_year=trend_dgh_by_year,
        cluster_details_by_year=cluster_details_by_year,
        trend_scores=trend_scores,
        n_years=n_years,
        patent_titles=titles,
        patent_dghs=patent_dghs,
        patent_technical_functions=tf_values,
        meta={
            "csv_source": str(csv_path),
            "n_patents": n_patents,
            "n_dgh": n_dgh,
            "n_unique_years": len(set(years_of_patents.values())),
            "avg_dghs_per_patent": round(n_all / max(n_patents - skipped, 1), 2),
        },
    )
    return base
