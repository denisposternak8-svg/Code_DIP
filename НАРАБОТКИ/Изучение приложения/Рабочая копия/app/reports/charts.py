"""Построение графиков для вспомогательной визуализации критериальной оценки"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless: не конфликтует с Qt event loop
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from ..core.storage import AnalysisBase


# ── Агрегаторы ──────────────────────────────────────────────────

def _aggregate_period_counters(base: AnalysisBase):
    """Возвращает (h_counter, dg_counter, dgh_counter) — суммы за весь период."""
    h_counter: Counter = Counter()
    dg_counter: Counter = Counter()
    dgh_counter: Counter = Counter()
    for clusters in base.cluster_details_by_year.values():
        for cl in clusters:
            if not cl.get("is_trend"):
                continue
            for sc in cl.get("subclusters", []):
                h = sc.get("h_vertex")
                if h:
                    h_counter[h] += sc["n"]
            for dgh_key, weight in cl.get("dghs", []):
                parts = dgh_key.split("|")
                if len(parts) != 3:
                    continue
                d, g, _ = parts
                weighted = int(round(cl["n"] * weight))
                dgh_counter[dgh_key] += weighted
                if d and g:
                    dg_counter[(d, g)] += weighted
    return h_counter, dg_counter, dgh_counter


def _aggregate_year_counters(base: AnalysisBase):
    """Возвращает (h_year, dg_year, dgh_year) — словари term -> {year: count}."""
    h_year = defaultdict(lambda: defaultdict(int))
    dg_year = defaultdict(lambda: defaultdict(int))
    dgh_year = defaultdict(lambda: defaultdict(int))
    for year, clusters in base.cluster_details_by_year.items():
        for cl in clusters:
            if not cl.get("is_trend"):
                continue
            for sc in cl.get("subclusters", []):
                h = sc.get("h_vertex")
                if h:
                    h_year[h][year] += sc["n"]
            for dgh_key, weight in cl.get("dghs", []):
                parts = dgh_key.split("|")
                if len(parts) != 3:
                    continue
                d, g, _ = parts
                weighted = int(round(cl["n"] * weight))
                dgh_year[dgh_key][year] += weighted
                if d and g:
                    dg_year[(d, g)][year] += weighted
    return h_year, dg_year, dgh_year


# ── Облака тегов ────────────────────────────────────────────────

def render_wordcloud(freq_dict: dict, title: str, out_path: Path,
                     cmap: str = "viridis", max_words: int = 100,
                     prefer_horizontal: float = 0.9,
                     font_path: Optional[str] = None) -> Optional[Path]:
    """Один PNG с облаком тегов. font_path нужен для кириллицы (Times.ttf)."""
    if not freq_dict:
        return None
    fig, ax = plt.subplots(figsize=(12, 7))
    wc_kwargs = dict(
        width=1200, height=700,
        background_color="white",
        colormap=cmap,
        max_words=max_words,
        prefer_horizontal=prefer_horizontal,
        relative_scaling=0.5,
        collocations=False,
    )
    if font_path and Path(font_path).exists():
        wc_kwargs["font_path"] = font_path
    wc = WordCloud(**wc_kwargs).generate_from_frequencies(freq_dict)
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, fontsize=14, pad=12)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_ti1_wordclouds(base: AnalysisBase, out_dir: Path,
                          font_path: Optional[str] = None) -> dict:
    """3 PNG: wordcloud_h.png, wordcloud_dg.png, wordcloud_dgh.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_c, dg_c, dgh_c = _aggregate_period_counters(base)
    n_years = len(base.cluster_details_by_year)
    files: dict = {}

    p = render_wordcloud(
        dict(h_c),
        f"Облако H-вершин трендовых кластеров\n"
        f"(суммарно за {n_years} лет, {len(h_c)} уник. термов)",
        out_dir / "wordcloud_h.png",
        cmap="viridis", font_path=font_path,
    )
    if p:
        files["h"] = p

    dg_display = {f"{d} {g}": cnt for (d, g), cnt in dg_c.items()}
    p = render_wordcloud(
        dg_display,
        f"Облако DG-комбинаций (действие + объект)\n"
        f"(вес = n_пат × w_центроида, {len(dg_display)} уник.)",
        out_dir / "wordcloud_dg.png",
        cmap="cividis", max_words=80, font_path=font_path,
    )
    if p:
        files["dg"] = p

    dgh_display: dict = {}
    for key, cnt in dgh_c.items():
        parts = key.split("|")
        if len(parts) == 3:
            label = " ".join(parts).strip()
            if label:
                dgh_display[label] = cnt
    p = render_wordcloud(
        dgh_display,
        f"Облако полных DGH (D G H)\n"
        f"(вес = n_пат × w_центроида, {len(dgh_display)} уник.)",
        out_dir / "wordcloud_dgh.png",
        cmap="plasma", max_words=80, prefer_horizontal=0.7,
        font_path=font_path,
    )
    if p:
        files["dgh"] = p
    return files


# ── Временные ряды ──────────────────────────────────────────────

def render_ti2_timeseries(base: AnalysisBase, out_path: Path,
                          top_n: int = 8) -> Optional[Path]:
    """Один PNG с 3 subplots: топ-N H, DG, DGH по годам."""
    h_year, dg_year, dgh_year = _aggregate_year_counters(base)
    all_years = sorted(base.cluster_details_by_year.keys())
    if not all_years:
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    top_h = sorted(h_year.items(), key=lambda kv: -sum(kv[1].values()))[:top_n]
    top_dg = sorted(dg_year.items(), key=lambda kv: -sum(kv[1].values()))[:top_n]
    top_d = sorted(dgh_year.items(), key=lambda kv: -sum(kv[1].values()))[:top_n]

    fig, axes = plt.subplots(3, 1, figsize=(14, 15))

    # ── (1) H-вершины ──
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for i, (term, counts) in enumerate(top_h):
        ys = [counts.get(y, 0) for y in all_years]
        ax.plot(all_years, ys, marker="o", linewidth=2,
                label=term, color=cmap(i % 10))
    ax.set_title(f"Динамика топ-{top_n} H-вершин по годам",
                 fontsize=13, pad=10)
    ax.set_xlabel("Год")
    ax.set_ylabel("Патентов в подкластерах")
    if top_h:
        ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(all_years)
    ax.tick_params(axis="x", rotation=45)

    # ── (2) DG ──
    ax = axes[1]
    for i, ((d, g), counts) in enumerate(top_dg):
        ys = [counts.get(y, 0) for y in all_years]
        ax.plot(all_years, ys, marker="^", linewidth=2,
                label=f"{d} | {g}", color=cmap(i % 10))
    ax.set_title(f"Динамика топ-{top_n} DG-комбинаций по годам "
                 f"(вес = n_пат × w_центроида)",
                 fontsize=13, pad=10)
    ax.set_xlabel("Год")
    ax.set_ylabel("Суммарный вес")
    if top_dg:
        ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(all_years)
    ax.tick_params(axis="x", rotation=45)

    # ── (3) DGH ──
    ax = axes[2]
    cmap2 = plt.get_cmap("tab20")
    for i, (dgh_key, counts) in enumerate(top_d):
        ys = [counts.get(y, 0) for y in all_years]
        parts = dgh_key.split("|")
        label = "|".join(parts[:3]) if len(parts) >= 3 else dgh_key
        if len(label) > 45:
            label = label[:42] + "…"
        ax.plot(all_years, ys, marker="s", linewidth=1.8,
                label=label, color=cmap2(i % 20))
    ax.set_title(f"Динамика топ-{top_n} DGH по годам "
                 f"(вес = n_пат × w_центроида)",
                 fontsize=13, pad=10)
    ax.set_xlabel("Год")
    ax.set_ylabel("Суммарный вес")
    if top_d:
        ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(all_years)
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_all_charts(base: AnalysisBase, out_dir: Path,
                      font_path: Optional[str] = None) -> dict:
    """ TI1 (3 облака) + TI2 (timeseries)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = render_ti1_wordclouds(base, out_dir, font_path=font_path)
    ts = render_ti2_timeseries(base, out_dir / "timeseries.png")
    if ts:
        files["timeseries"] = ts
    return files
