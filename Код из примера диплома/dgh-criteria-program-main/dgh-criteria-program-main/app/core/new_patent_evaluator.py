"""Анализ патентов в режиме 2"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

from .config import AppConfig
from .dgh_model import DGH, parse_dgh_string
from .dgh_extractor_wrapper import DGHExtractorService
from .similarity import SimilarityCalculator
from .storage import AnalysisBase
from .t5_extractor import T5Extractor
from .trend_scorer import normalize_score
from .word2vec_service import Word2VecService


ProgressCb = Callable[[int, int, str], None]


def _noop(done: int, total: int, msg: str) -> None:
    pass


STATUS_EXACT = "exact_match"
STATUS_SIMILAR = "similar"
STATUS_WEAK = "weak_match"
STATUS_NONE = "no_match"


def load_patents_json(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "patents" in data:
        return data["patents"]
    if isinstance(data, list):
        return data
    raise ValueError("JSON должен содержать ключ 'patents' или быть списком")


def evaluate_new_patents(
    json_path: str,
    base: AnalysisBase,
    config: AppConfig,
    on_progress: ProgressCb = _noop,
    on_log: Callable[[str], None] | None = None,
) -> dict:
    """Режим 2: оценка новых патентов по сохранённой базе.

    Возвращает структуру результатов для экспорта/UI.
    """
    log = on_log or (lambda msg: None)
    patents = load_patents_json(json_path)
    log(f"Загружено {len(patents)} новых патентов")

    # ── Автогенерация technical_function и DGH ──
    on_progress(0, len(patents), "Подготовка T5/DGH-extractor")
    t5 = T5Extractor(
        model_path=config.t5_model_path,
        tokenizer_path=config.t5_tokenizer_path,
        device=config.t5_device,
        use_fp16=config.t5_use_fp16,
        max_new_tokens=config.t5_max_new_tokens,
        greedy=config.t5_greedy,
        batch_size=config.t5_batch_size,
    )
    extractor = DGHExtractorService(config.dgh_extractor_path)

    # ── T5 батчем по тем, у кого нет technical_function ──
    t5_idx = [i for i, p in enumerate(patents)
              if not p.get("technical_function") and p.get("abstract")]
    if t5_idx and t5.available():
        log("Загрузка T5...")
        try:
            t5.load()
            log(f"T5: device={t5.device_str()}, bs={t5.effective_batch_size()}")
            bs = t5.effective_batch_size()
            for batch_start in range(0, len(t5_idx), bs):
                batch_idx = t5_idx[batch_start: batch_start + bs]
                batch_texts = [patents[i]["abstract"] for i in batch_idx]
                try:
                    results = t5.extract_batch(batch_texts)
                    for i, res in zip(batch_idx, results):
                        patents[i]["technical_function"] = res
                except Exception as e:
                    log(f"T5 ошибка на батче {batch_start}: {e}")
                on_progress(batch_start + len(batch_idx), len(t5_idx), "T5")
        except Exception as e:
            log(f"Ошибка загрузки T5: {e}")

    # ── DGH-extractor по одному (это не нейросеть) ──
    extractor_loaded = False
    for i, pat in enumerate(patents):
        if not pat.get("DGH") and pat.get("technical_function"):
            if not extractor_loaded and extractor.available():
                try:
                    extractor.load()
                    extractor_loaded = True
                except Exception as e:
                    log(f"Ошибка загрузки DGH_extractor: {e}")
            if extractor_loaded:
                try:
                    pat["DGH"] = extractor.extract(pat["technical_function"])
                except Exception as e:
                    log(f"DGH extractor #{i}: {e}")
        on_progress(i + 1, len(patents), "Обогащение патентов")

    # ── Парсинг DGH ──
    new_patent_dghs: Dict[int, List[DGH]] = {}
    all_new: List[DGH] = []
    for i, pat in enumerate(patents):
        dghs = parse_dgh_string(pat.get("DGH", ""))
        new_patent_dghs[i] = dghs
        all_new.extend(dghs)
    log(f"Извлечено {len(all_new)} DGH из {len(patents)} патентов")

    # ── Оценка каждого уникального DGH ──
    on_progress(0, max(len(all_new), 1), "Оценка DGH")

    w2v = Word2VecService(config.w2v_skipgram_path, config.w2v_cbow_path, config.w2v_model_mode)
    w2v.load()
    sim = SimilarityCalculator(
        w2v=w2v,
        min_kd=config.min_kd_threshold,
        min_kg=config.min_kg_threshold,
        idf_threshold=config.idf_threshold,
    )

    unique_new: Dict[str, DGH] = {}
    for d in all_new:
        k = d.to_key()
        if k not in unique_new:
            unique_new[k] = d

    scores: Dict[str, dict] = {}
    for idx, (new_key, new_dgh) in enumerate(unique_new.items()):
        on_progress(idx + 1, len(unique_new), f"DGH {idx + 1}/{len(unique_new)}")

        if new_key in base.key_to_idx:
            s = base.trend_scores.get(new_key, 0)
            scores[new_key] = {
                "status": STATUS_EXACT,
                "best_match": new_key,
                "best_match_dgh": base.dgh_by_key[new_key].full_str(),
                "best_sim": 1.0,
                "trend_score": s,
                "trend_norm": normalize_score(s, base.n_years),
            }
            continue

        best_sim, best_key = 0.0, None
        for exist_key in base.dgh_keys:
            exist_dgh = base.dgh_by_key.get(exist_key)
            if not exist_dgh:
                continue
            s = sim.K_DGH(new_dgh, exist_dgh)
            if s > best_sim:
                best_sim, best_key = s, exist_key

        s_val = base.trend_scores.get(best_key, 0) if best_key else 0
        match_desc = base.dgh_by_key[best_key].full_str() if best_key and best_key in base.dgh_by_key else ""

        if best_sim >= config.dgh_similarity_threshold:
            status = STATUS_SIMILAR
        elif best_sim > 0:
            status = STATUS_WEAK
        else:
            status = STATUS_NONE

        scores[new_key] = {
            "status": status,
            "best_match": best_key or "",
            "best_match_dgh": match_desc,
            "best_sim": round(float(best_sim), 4),
            "trend_score": s_val,
            "trend_norm": normalize_score(s_val, base.n_years),
        }

    # ── Модернизированная матрица для новых патентов ──
    n_new = len(patents)
    new_tf = np.zeros((n_new, base.n_dgh), dtype=np.float32)
    for p_idx, dghs in new_patent_dghs.items():
        for d in dghs:
            col = base.key_to_idx.get(d.to_key())
            if col is not None:
                new_tf[p_idx, col] = 1.0

    new_tf_mod = new_tf.copy()
    for p_idx in range(n_new):
        present = np.where(new_tf[p_idx, :] > 0)[0]
        if len(present) == 0:
            continue
        absent = np.where(new_tf[p_idx, :] == 0)[0]
        if len(absent) == 0:
            continue
        sims = base.dgh_sim_matrix[absent][:, present]
        max_sim = sims.max(axis=1)
        mask = max_sim > 0
        new_tf_mod[p_idx, absent[mask]] = max_sim[mask]

    # ── Собираем результаты ──
    results = []
    for p_idx, pat in enumerate(patents):
        dghs = new_patent_dghs.get(p_idx, [])
        details = []
        for d in dghs:
            k = d.to_key()
            info = scores.get(k, {})
            details.append({
                "dgh_full": d.full_str(),
                "dgh_key": k,
                **info,
            })
        norms = [det.get("trend_norm", 0) for det in details]
        avg_trend = sum(norms) / len(norms) if norms else 0
        results.append({
            "patent_idx": p_idx,
            "title": pat.get("title", f"Патент #{p_idx}"),
            "date": pat.get("date", ""),
            "abstract": pat.get("abstract", ""),
            "technical_function": pat.get("technical_function", ""),
            "dgh_raw": pat.get("DGH", ""),
            "avg_trend": round(float(avg_trend), 4),
            "n_dghs": len(dghs),
            "details": details,
        })
    results.sort(key=lambda x: -x["avg_trend"])

    return {
        "source_file": json_path,
        "base_name": base.name,
        "n_years_in_base": base.n_years,
        "similarity_threshold": config.dgh_similarity_threshold,
        "patents": results,
        "new_tf_matrix": new_tf,
        "new_tf_mod": new_tf_mod,
    }
