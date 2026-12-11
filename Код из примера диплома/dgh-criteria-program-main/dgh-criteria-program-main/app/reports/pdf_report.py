"""Генерация отчетов через ReportLab."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, KeepTogether, Image as RLImage,
)

from ..core.storage import AnalysisBase
from .criteria import compute_ti1_top_dg, compute_ti2_trends


HEADER_COLOR = colors.HexColor("#1a5276")
HEADER_BG = colors.HexColor("#eaf2f8")
STRIPE_COLOR = colors.HexColor("#f2f3f4")
ACCENT_COLOR = colors.HexColor("#2874a6")
TREND_COLOR = "#27ae60"
TRASH_COLOR = "#7f8c8d"
SUB_COLOR = "#16a085"

STATUS_LABEL = {
    "exact_match": "Точное совпадение",
    "similar":     "Подобный",
    "weak_match":  "Слабое",
    "no_match":    "Нет совпадений",
}
STATUS_COLOR = {
    "exact_match": "#27ae60",
    "similar":     "#f39c12",
    "weak_match":  "#e67e22",
    "no_match":    "#e74c3c",
}


def _register_fonts(regular: str, bold: str) -> tuple[str, str]:
    """Регистрирует шрифт в ReportLab.

    Возвращает имена (regular, bold). Если указанного шрифта нет,
    использует встроенный Helvetica — кириллица будет битой, зато не упадёт.
    """
    if Path(regular).exists():
        pdfmetrics.registerFont(TTFont("RU-Regular", regular))
        reg_name = "RU-Regular"
    else:
        reg_name = "Helvetica"

    if Path(bold).exists():
        pdfmetrics.registerFont(TTFont("RU-Bold", bold))
        bold_name = "RU-Bold"
    else:
        bold_name = "Helvetica-Bold"

    if reg_name == "RU-Regular":
        pdfmetrics.registerFontFamily("RU-Regular", normal="RU-Regular", bold=bold_name)

    return reg_name, bold_name


def _make_styles(reg: str, bold: str):
    styles = getSampleStyleSheet()
    for name in list(styles.byName.keys()):
        styles[name].fontName = reg

    styles.add(ParagraphStyle(
        "TitleRU", parent=styles["Title"],
        fontName=bold, fontSize=18, spaceAfter=14,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "H1RU", parent=styles["Heading1"],
        fontName=bold, fontSize=14, spaceAfter=10, spaceBefore=14,
        textColor=HEADER_COLOR,
    ))
    styles.add(ParagraphStyle(
        "H2RU", parent=styles["Heading2"],
        fontName=bold, fontSize=12, spaceAfter=8, spaceBefore=10,
        textColor=ACCENT_COLOR,
    ))
    styles.add(ParagraphStyle(
        "H3RU", parent=styles["Heading3"],
        fontName=bold, fontSize=10.5, spaceAfter=4, spaceBefore=6,
        textColor=ACCENT_COLOR,
    ))
    styles.add(ParagraphStyle(
        "BodyRU", parent=styles["Normal"],
        fontName=reg, fontSize=9.5, leading=12, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "CellRU", parent=styles["Normal"],
        fontName=reg, fontSize=8, leading=10,
    ))
    styles.add(ParagraphStyle(
        "SmallRU", parent=styles["Normal"],
        fontName=reg, fontSize=8, textColor=colors.grey,
    ))
    styles.add(ParagraphStyle(
        "MonoRU", parent=styles["Normal"],
        fontName=reg, fontSize=8.5, leading=11, leftIndent=6,
    ))
    styles.add(ParagraphStyle(
        "SubBlock", parent=styles["Normal"],
        fontName=reg, fontSize=8.5, leading=11,
        leftIndent=14, spaceAfter=2,
    ))
    return styles


def _header_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, STRIPE_COLOR]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ])


def _section_banner(title: str, styles, bold: str) -> Table:
    """Заголовок раздела с цветным фоном-полоской."""
    p = Paragraph(f"<font color='#1a5276'><b>{title}</b></font>", styles["H1RU"])
    t = Table([[p]], colWidths=[None])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), HEADER_BG),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, HEADER_COLOR),
    ]))
    return t


def _bar(weight: float, max_w: float, length: int = 30, color: str = TREND_COLOR) -> str:
    """Цветной ASCII-бар фиксированной длины."""
    if max_w <= 0:
        return ""
    n = max(1, int(weight / max_w * length))
    return f'<font color="{color}">{"█" * n}</font>'


def _safe(text: str, limit: int = 0) -> str:
    """Эскейпит < и > (ReportLab Paragraph принимает HTML)."""
    if not text:
        return ""
    s = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if limit and len(s) > limit:
        s = s[:limit] + "…"
    return s


def _make_footer(reg_name: str):
    """Возвращает callback колонтитула, использующий зарегистрированный шрифт."""
    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(reg_name, 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(18 * mm, 10 * mm,
                          f"Сгенерировано: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm,
                               f"Страница {doc.page}")
        canvas.restoreState()
    return _footer


# ────────────────────────────────────────────────────────────────────
# Отчёт Режима 2 (новые патенты)
# ────────────────────────────────────────────────────────────────────

def generate_mode2_report(
    results: dict,
    filepath: str,
    regular_font: str,
    bold_font: str,
    base: Optional[AnalysisBase] = None,
) -> str:
    """Детальный PDF-отчёт по оценке новых патентов."""
    reg, bold = _register_fonts(regular_font, bold_font)
    styles = _make_styles(reg, bold)

    doc = SimpleDocTemplate(
        filepath, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
    )
    story = []

    patents = results.get("patents", [])
    n_years = results.get("n_years_in_base", 0)
    threshold = results.get("similarity_threshold", 0)
    base_name = results.get("base_name", "—")

    story.append(Paragraph(
        "Критериальная оценка трендовости патентов", styles["TitleRU"]))
    meta_line = (
        f"База: <b>{_safe(base_name)}</b>  |  Лет в базе: <b>{n_years}</b>  |  "
        f"Порог подобия: <b>{threshold}</b>  |  Оценено патентов: <b>{len(patents)}</b>"
    )
    story.append(Paragraph(meta_line, styles["SmallRU"]))
    if base and base.meta:
        size_line = (
            f"Размер базы: {base.n_patents} патентов × {base.n_dgh} DGH, "
            f"источник: {Path(base.meta.get('csv_source', '—')).name}"
        )
        story.append(Paragraph(size_line, styles["SmallRU"]))
    story.append(Spacer(1, 6 * mm))

    story.append(_section_banner("1. Сводная таблица патентов", styles, bold))

    head = ["#", "Патент", "Дата", "DGH", "Тренд", "Статус"]
    rows = [head]
    for i, r in enumerate(patents, 1):
        title_short = _safe(r["title"], 55)
        statuses = [d.get("status", "") for d in r["details"]]
        if "exact_match" in statuses:
            st = "Точное"
        elif "similar" in statuses:
            st = "Подобный"
        elif "weak_match" in statuses:
            st = "Слабое"
        else:
            st = "Нет"
        rows.append([
            str(i),
            Paragraph(title_short, styles["CellRU"]),
            r.get("date", "")[:10],
            str(r["n_dghs"]),
            f"{r['avg_trend']:.0%}",
            st,
        ])
    t = Table(rows, colWidths=[20, 220, 55, 30, 45, 55], repeatRows=1)
    t.setStyle(_header_style())
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), reg),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
    ]))
    story.append(t)
    story.append(Spacer(1, 6 * mm))

    story.append(_section_banner("2. Статистика по DGH", styles, bold))

    all_statuses = []
    all_norms = []
    trend_dist = []
    for r in patents:
        for d in r["details"]:
            all_statuses.append(d.get("status", "unknown"))
            all_norms.append(d.get("trend_norm", 0))
        trend_dist.append(r["avg_trend"])

    n_exact = all_statuses.count("exact_match")
    n_similar = all_statuses.count("similar")
    n_weak = all_statuses.count("weak_match")
    n_none = all_statuses.count("no_match")
    n_total = max(len(all_statuses), 1)
    avg_all = sum(all_norms) / len(all_norms) if all_norms else 0
    avg_patent_trend = sum(trend_dist) / len(trend_dist) if trend_dist else 0
    max_pt = max(trend_dist) if trend_dist else 0
    min_pt = min(trend_dist) if trend_dist else 0

    stat_rows = [
        ["Метрика", "Значение"],
        ["Всего DGH оценено", str(n_total)],
        ["Точные совпадения", f"{n_exact} ({n_exact / n_total:.0%})"],
        ["Подобные (sim ≥ порога)", f"{n_similar} ({n_similar / n_total:.0%})"],
        ["Слабые совпадения", f"{n_weak} ({n_weak / n_total:.0%})"],
        ["Без совпадений в базе", f"{n_none} ({n_none / n_total:.0%})"],
        ["Средняя трендовость по DGH", f"{avg_all:.2%}"],
        ["Средняя трендовость по патенту", f"{avg_patent_trend:.2%}"],
        ["Максимальная по патенту", f"{max_pt:.2%}"],
        ["Минимальная по патенту", f"{min_pt:.2%}"],
    ]
    st = Table(stat_rows, colWidths=[220, 150])
    st.setStyle(_header_style())
    st.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), reg),
    ]))
    story.append(st)
    story.append(Spacer(1, 6 * mm))

    story.append(Paragraph("Распределение статусов DGH", styles["H2RU"]))
    bars = [["Статус", "Количество", ""]]
    max_cnt = max(n_exact, n_similar, n_weak, n_none, 1)
    for label, cnt, col in [
        ("Точные", n_exact, STATUS_COLOR["exact_match"]),
        ("Подобные", n_similar, STATUS_COLOR["similar"]),
        ("Слабые", n_weak, STATUS_COLOR["weak_match"]),
        ("Нет", n_none, STATUS_COLOR["no_match"]),
    ]:
        bar_w = int(cnt / max_cnt * 30)
        bar = "█" * bar_w
        bars.append([label, str(cnt), f'<font color="{col}">{bar}</font>'])
    rt = Table([[r[0], r[1], Paragraph(r[2], styles["CellRU"]) if i > 0 else r[2]]
                for i, r in enumerate(bars)],
               colWidths=[100, 60, 300])
    rt.setStyle(_header_style())
    rt.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), reg),
    ]))
    story.append(rt)
    story.append(Spacer(1, 6 * mm))

    if base:
        story.append(_section_banner("3. Контекст сохранённой базы", styles, bold))
        year_rows = [["Год", "Патентов", "Трендовых DGH"]]
        years_sorted = sorted(base.trend_dgh_by_year.keys())
        year_to_pat = Counter(base.years_of_patents.values())
        for y in years_sorted:
            year_rows.append([
                str(y),
                str(year_to_pat.get(y, 0)),
                str(len(base.trend_dgh_by_year.get(y, set()))),
            ])
        yt = Table(year_rows, colWidths=[60, 80, 100])
        yt.setStyle(_header_style())
        yt.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), bold),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(yt)
        story.append(Spacer(1, 4 * mm))

        story.append(Paragraph("Топ-20 трендовых DGH в базе", styles["H2RU"]))
        top_rows = [["Ранг", "DGH", "Score", "Норм."]]
        for rank, (key, sc) in enumerate(base.trend_scores.most_common(20), 1):
            d = base.dgh_by_key.get(key)
            desc = d.full_str() if d else key
            top_rows.append([
                str(rank),
                Paragraph(_safe(desc, 120), styles["CellRU"]),
                f"{sc}/{base.n_years}",
                f"{sc / base.n_years:.2f}" if base.n_years else "—",
            ])
        tt = Table(top_rows, colWidths=[30, 340, 50, 40], repeatRows=1)
        tt.setStyle(_header_style())
        tt.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), bold),
            ("ALIGN", (0, 1), (0, -1), "CENTER"),
            ("ALIGN", (2, 1), (-1, -1), "CENTER"),
        ]))
        story.append(tt)
        story.append(Spacer(1, 4 * mm))

    story.append(PageBreak())
    story.append(_section_banner("4. Детали по патентам", styles, bold))

    for i, r in enumerate(patents, 1):
        block = []
        trend_pct = f"{r['avg_trend']:.0%}"
        bar_w = int(r["avg_trend"] * 30)
        bar = "█" * bar_w
        block.append(Paragraph(
            f"<b>{i}. {_safe(r['title'])}</b>", styles["H2RU"]))
        info = []
        if r.get("date"):
            info.append(f"Дата: {r['date']}")
        info.append(f"DGH: {r['n_dghs']}")
        info.append(f"Средняя трендовость: <b>{trend_pct}</b> "
                    f'<font color="{ACCENT_COLOR}">{bar}</font>')
        block.append(Paragraph(" | ".join(info), styles["SmallRU"]))

        if r.get("technical_function"):
            tf = _safe(r["technical_function"], 240)
            block.append(Paragraph(f"<b>ТФ:</b> {tf}", styles["BodyRU"]))

        for det in r["details"]:
            st_key = det.get("status", "")
            st_text = STATUS_LABEL.get(st_key, st_key)
            clr = STATUS_COLOR.get(st_key, "#999999")
            score = det.get("trend_score", 0)
            norm = det.get("trend_norm", 0)
            block.append(Paragraph(
                f'<font color="{clr}"><b>[{st_text}]</b></font>  '
                f"{_safe(det.get('dgh_full', ''))}  —  "
                f"Score: <b>{score}/{n_years}</b> ({norm:.0%})",
                styles["BodyRU"]))
            if st_key in ("similar", "weak_match") and det.get("best_match_dgh"):
                block.append(Paragraph(
                    f"&nbsp;&nbsp;&nbsp;&nbsp;Ближайший "
                    f"(sim={det.get('best_sim', 0):.2f}): "
                    f"{_safe(det['best_match_dgh'], 110)}",
                    styles["SmallRU"]))
            elif st_key == "no_match":
                block.append(Paragraph(
                    "&nbsp;&nbsp;&nbsp;&nbsp;В базе нет подобных DGH.",
                    styles["SmallRU"]))

        block.append(Spacer(1, 2 * mm))
        block.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#cccccc")))
        block.append(Spacer(1, 3 * mm))
        story.append(KeepTogether(block))

    footer = _make_footer(reg)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return filepath


# ────────────────────────────────────────────────────────────────────
# Отчёт Режима 1 (после полного анализа)
# ────────────────────────────────────────────────────────────────────

def _aggregate_by_dg(base: AnalysisBase) -> List[dict]:
    """Группирует DGH по (D, G), возвращает список {dg, max_score, h_variants, keys}."""
    groups: Dict[tuple, List[str]] = defaultdict(list)
    for key, dgh in base.dgh_by_key.items():
        groups[(dgh.action, dgh.obj)].append(key)
    result = []
    for (d, g), keys in groups.items():
        max_score = max((base.trend_scores.get(k, 0) for k in keys), default=0)
        h_set = {base.dgh_by_key[k].restriction or "" for k in keys}
        result.append({
            "d": d, "g": g,
            "max_score": int(max_score),
            "h_variants": len(h_set),
            "keys": keys,
        })
    result.sort(key=lambda r: -r["max_score"])
    return result


def _format_dgh_inline(dgh, max_children: int = 4) -> str:
    """Inline-формат DGH для показа в строке (D=... | G=... | H=...)."""
    parts = [f"<b>D</b>={_safe(dgh.action)}"]
    g_text = _safe(dgh.obj)
    if dgh.obj_children:
        kids = ", ".join(_safe(c) for c in dgh.obj_children[:max_children])
        g_text += f" [{kids}]"
    parts.append(f"<b>G</b>={g_text}")
    h_text = _safe(dgh.restriction) if dgh.restriction else "—"
    if dgh.restriction_children:
        kids = ", ".join(_safe(c) for c in dgh.restriction_children[:max_children])
        h_text += f" [{kids}]"
    parts.append(f"<b>H</b>={h_text}")
    return " | ".join(parts)


def _render_cluster(cl: dict, base: AnalysisBase, styles, samples_per_block: int = 5) -> List:
    """Рендерит один кластер в список Flowable-объектов."""
    flow: List = []
    is_trend = cl.get("is_trend", False)
    star = (f' <font color="{TREND_COLOR}"><b>★ ТРЕНДОВЫЙ</b></font>'
            if is_trend else "")
    head = (
        f"<b>Кластер #{cl['id']}</b>  |  Патентов: <b>{cl['n']}</b>  |  "
        f"Макс.расст.: {cl['max_d']:.2f}  |  Сред.расст.: {cl['avg_d']:.2f}{star}"
    )
    flow.append(Paragraph(head, styles["H3RU"]))

    dghs = cl.get("dghs", [])
    if not dghs:
        flow.append(Paragraph(
            f'<font color="{TRASH_COLOR}"><i>(нет характерных DGH — мусорный кластер)</i></font>',
            styles["BodyRU"]))
    else:
        max_w = max(w for _, w in dghs[:10])
        for k, w in dghs[:10]:
            d = base.dgh_by_key.get(k)
            if not d:
                continue
            bar = _bar(w, max_w, length=28, color=TREND_COLOR)
            flow.append(Paragraph(
                f"<b>{w:.3f}</b> {bar} &nbsp;{_format_dgh_inline(d)}",
                styles["MonoRU"]))
        if len(dghs) > 10:
            flow.append(Paragraph(
                f'<font color="{TRASH_COLOR}">... и ещё {len(dghs) - 10} DGH</font>',
                styles["MonoRU"]))

    sub = cl.get("subclusters", [])
    if sub:
        flow.append(Spacer(1, 1 * mm))
        flow.append(Paragraph(
            f'<font color="{SUB_COLOR}"><b>Подкластеры по H ({len(sub)}):</b></font>',
            styles["BodyRU"]))
        for si, s in enumerate(sub, 1):
            flow.append(Paragraph(
                f'<font color="{SUB_COLOR}">H-{si}</font> | '
                f'<b>{s["n"]}</b> патентов | главный H-терм: «<b>{_safe(s["h_vertex"])}</b>»',
                styles["SubBlock"]))
            patent_keys = list(s.get("matching_dghs", {}).keys())[:samples_per_block]
            for p_idx in patent_keys:
                _add_patent_sample(flow, p_idx, base, styles)
            extra = s["n"] - samples_per_block
            if extra > 0:
                flow.append(Paragraph(
                    f'<font color="{TRASH_COLOR}">&nbsp;&nbsp;&nbsp;... и ещё {extra}</font>',
                    styles["SubBlock"]))
    elif cl["n"] >= 30 and dghs:
        flow.append(Spacer(1, 1 * mm))
        flow.append(Paragraph(
            f'<i>Примеры патентов ({samples_per_block} из {cl["n"]}):</i>',
            styles["SmallRU"]))
        for p_idx in cl["patent_indices"][:samples_per_block]:
            _add_patent_sample(flow, p_idx, base, styles)

    flow.append(Spacer(1, 1.5 * mm))
    flow.append(HRFlowable(width="100%", thickness=0.3, color=colors.HexColor("#dddddd")))
    flow.append(Spacer(1, 1.5 * mm))
    return flow


def _add_patent_sample(flow: List, p_idx: int, base: AnalysisBase, styles) -> None:
    """Добавляет одну запись о патенте: P_X: DGH-key + technical_function."""
    dghs = base.patent_dghs.get(p_idx, [])
    dgh_keys_str = "; ".join(d.to_key() for d in dghs[:3])
    flow.append(Paragraph(
        f'<b>P_{p_idx}</b>: {_safe(dgh_keys_str, 130)}',
        styles["SubBlock"]))
    if base.patent_technical_functions and p_idx < len(base.patent_technical_functions):
        tf = base.patent_technical_functions[p_idx]
        if tf and tf.strip():
            flow.append(Paragraph(
                f'&nbsp;&nbsp;&nbsp;&nbsp;<font color="#555">{_safe(tf, 130)}</font>',
                styles["SubBlock"]))


def generate_mode1_report(
    base: AnalysisBase,
    filepath: str,
    regular_font: str,
    bold_font: str,
    clusters_years_n: int = 3,
    charts_dir: str | Path | None = None,
) -> str:
    """Детальный PDF-отчёт по построенной базе.

    clusters_years_n — сколько последних лет включать в раздел "Кластеры".
    charts_dir       — папка с PNG-графиками TI1/TI2 (если есть, идут в начале).
    """
    reg, bold = _register_fonts(regular_font, bold_font)
    styles = _make_styles(reg, bold)

    doc = SimpleDocTemplate(
        filepath, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=15 * mm,
    )
    story = []

    story.append(Paragraph("Отчёт по полному анализу патентного массива",
                           styles["TitleRU"]))
    story.append(Paragraph(
        f"База: <b>{_safe(base.name)}</b>  |  "
        f"Патентов: <b>{base.n_patents}</b>  |  "
        f"DGH: <b>{base.n_dgh}</b>  |  "
        f"Лет с трендами: <b>{base.n_years}</b>",
        styles["SmallRU"]))
    story.append(Paragraph(
        f"Сгенерировано: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles["SmallRU"]))
    story.append(Spacer(1, 6 * mm))

    # ══ Критериальная оценка TI1 — текущая популярность функций (TF) ══
    story.append(_section_banner(
        "Критериальная оценка TI1 — частота упоминаний в патентном массиве",
        styles, bold))
    ti1_rows, ti1_total = compute_ti1_top_dg(base, top_n=50)
    story.append(Paragraph(
        "Топ-50 пар «действие | объект» по частоте упоминаний в патентном "
        f"массиве. Всего уникальных пар D+G: <b>{ti1_total}</b>. "
        "«Патентов» — число патентов-упоминаний пары; «Σ TF» — сумма весов "
        "модернизированной TF-матрицы лучшего патента-представителя группы.",
        styles["SmallRU"]))
    story.append(Spacer(1, 3 * mm))
    t1 = [["#", "D | G", "Патентов", "Σ TF", "H-вар."]]
    for r in ti1_rows:
        tf_txt = f"{r['tf_sum']:.2f}" if r["tf_sum"] is not None else "—"
        t1.append([
            str(r["rank"]),
            Paragraph(f"<b>{_safe(r['d'])}</b> | {_safe(r['g'])}",
                      styles["CellRU"]),
            str(r["freq"]),
            tf_txt,
            str(r["h_variants"]),
        ])
    tbl1 = Table(t1, colWidths=[28, 312, 64, 58, 50], repeatRows=1)
    tbl1.setStyle(_header_style())
    tbl1.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), reg),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
    ]))
    story.append(tbl1)
    story.append(PageBreak())

    # ══ Критериальная оценка TI2 — потенциал развития (трендовость) ══
    story.append(_section_banner(
        "Критериальная оценка TI2 — потенциал развития (трендовость)",
        styles, bold))
    ti2 = compute_ti2_trends(base)
    story.append(Paragraph(
        f"<b>Стабильные тренды</b> (≥ {int(ti2['threshold_pct'] * 100)}% лет, "
        f"т.е. ≥ {ti2['threshold_abs']} из {ti2['n_years']}): "
        f"найдено {ti2['stable_total']}.", styles["BodyRU"]))
    if ti2["stable"]:
        st_rows = [["Score", "DGH"]]
        for score, _k, desc in ti2["stable"]:
            st_rows.append([f"{score}/{ti2['n_years']}",
                            Paragraph(_safe(desc, 140), styles["CellRU"])])
        st = Table(st_rows, colWidths=[60, 420], repeatRows=1)
        st.setStyle(_header_style())
        st.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), bold),
            ("FONTNAME", (0, 1), (-1, -1), reg),
        ]))
        story.append(st)
        story.append(Spacer(1, 4 * mm))

    if ti2["new"]:
        first_yrs = ti2["new"][0][0]
        rng = (f"{min(min(y) for y, _k, _d in ti2['new'])}–"
               f"{max(max(y) for y, _k, _d in ti2['new'])}"
               if ti2["new"] else "")
        story.append(Paragraph(
            f"<b>Новые тренды</b> (появились только в последние годы, {rng}): "
            f"найдено {ti2['new_total']}.", styles["BodyRU"]))
        for yrs, _k, desc in ti2["new"]:
            story.append(Paragraph(
                f"[{','.join(map(str, yrs))}] {_safe(desc, 150)}",
                styles["MonoRU"]))
    story.append(PageBreak())

    # ══ Вспомогательная визуализация (облака тегов, динамика) ══
    if charts_dir:
        cdir = Path(charts_dir)
        ti1_files = [
            ("wordcloud_h.png", "Облако H-вершин"),
            ("wordcloud_dg.png", "Облако DG-комбинаций"),
            ("wordcloud_dgh.png", "Облако полных DGH"),
        ]
        existing_ti1 = [(cdir / n, cap) for n, cap in ti1_files if (cdir / n).exists()]
        ts = cdir / "timeseries.png"
        if existing_ti1 or ts.exists():
            story.append(_section_banner(
                "Вспомогательная визуализация", styles, bold))
        if existing_ti1:
            story.append(Paragraph(
                "Облака тегов по характерным DGH трендовых кластеров "
                "за весь период анализа.",
                styles["SmallRU"]))
            story.append(Spacer(1, 3 * mm))
            for path, _cap in existing_ti1:
                img = RLImage(str(path), width=170 * mm, height=95 * mm,
                              kind="proportional")
                story.append(KeepTogether([img, Spacer(1, 4 * mm)]))
            story.append(PageBreak())

        if ts.exists():
            story.append(Paragraph(
                "Динамика топ-8 термов H-вершин, DG-комбинаций "
                "и полных DGH по годам.",
                styles["SmallRU"]))
            story.append(Spacer(1, 3 * mm))
            img = RLImage(str(ts), width=170 * mm, height=255 * mm,
                          kind="proportional")
            story.append(img)
            story.append(PageBreak())

    # ── 1. Общая статистика ──
    story.append(_section_banner("1. Общая статистика", styles, bold))
    year_counts = Counter(base.years_of_patents.values())
    stats = [
        ["Метрика", "Значение"],
        ["Всего патентов", str(base.n_patents)],
        ["Уникальных DGH", str(base.n_dgh)],
        ["Средне DGH на патент",
         str(base.meta.get("avg_dghs_per_patent", "—"))],
        ["Диапазон лет",
         f"{min(year_counts)}–{max(year_counts)}" if year_counts else "—"],
        ["Лет с трендовыми DGH", str(base.n_years)],
        ["Трендовых DGH (суммарно)",
         str(len(base.trend_scores))],
        ["Источник",
         Path(base.meta.get("csv_source", "—")).name],
    ]
    t = Table(stats, colWidths=[200, 200])
    t.setStyle(_header_style())
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), reg),
    ]))
    story.append(t)
    story.append(Spacer(1, 6 * mm))

    # ── 2. Распределение по годам ──
    story.append(_section_banner("2. Распределение по годам", styles, bold))
    year_rows = [["Год", "Патентов", "Трендовых DGH", "Макс. в кластере"]]
    max_cnt = max(year_counts.values()) if year_counts else 1
    for y in sorted(year_counts.keys()):
        trends = len(base.trend_dgh_by_year.get(y, set()))
        cld = base.cluster_details_by_year.get(y, [])
        max_cl = max((c["n"] for c in cld), default=0)
        bar = "█" * int(year_counts[y] / max_cnt * 20)
        year_rows.append([str(y), f"{year_counts[y]}  {bar}", str(trends), str(max_cl)])
    t = Table(year_rows, colWidths=[50, 170, 90, 90], repeatRows=1)
    t.setStyle(_header_style())
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
    ]))
    story.append(t)
    story.append(Spacer(1, 6 * mm))

    # ── 3. Топ-15 трендовых ФУНКЦИЙ (D+G, агрегированно) ──
    story.append(_section_banner(
        "3. Топ-15 трендовых функций (D+G, агрегированно)", styles, bold))
    story.append(Paragraph(
        "Группировка по паре «действие | объект» — H-вершина игнорируется. "
        "Score — лучший среди всех вариаций H в группе.",
        styles["SmallRU"]))
    dg_groups = _aggregate_by_dg(base)
    top15 = dg_groups[:15]
    rows = [["#", "D | G", "Score", "Норм.", "H-вариаций"]]
    for i, g in enumerate(top15, 1):
        norm = g["max_score"] / base.n_years if base.n_years else 0
        rows.append([
            str(i),
            Paragraph(f"<b>{_safe(g['d'])}</b> | {_safe(g['g'])}",
                      styles["CellRU"]),
            f"{g['max_score']}/{base.n_years}",
            f"{norm:.2f}",
            str(g["h_variants"]),
        ])
    tt = Table(rows, colWidths=[28, 320, 60, 50, 60], repeatRows=1)
    tt.setStyle(_header_style())
    tt.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
    ]))
    story.append(tt)
    story.append(Spacer(1, 6 * mm))

    # ── 4. Параметры модели ──
    story.append(Spacer(1, 6 * mm))
    story.append(_section_banner("4. Параметры модели", styles, bold))
    params_rows = [["Параметр", "Значение"]]
    for k, v in base.meta.items():
        params_rows.append([str(k), _safe(str(v), 200)])
    pt = Table(params_rows, colWidths=[200, 240])
    pt.setStyle(_header_style())
    pt.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), reg),
    ]))
    story.append(pt)

    # ── 5. Кластеры по годам (последние N) ──
    all_years = sorted(base.cluster_details_by_year.keys())
    if all_years:
        years_for_clusters = all_years[-clusters_years_n:]
        story.append(PageBreak())
        story.append(_section_banner(
            f"5. Кластеры по годам (последние {len(years_for_clusters)})",
            styles, bold))
        story.append(Paragraph(
            "Для каждого года: список кластеров по убыванию размера. "
            "★ ТРЕНДОВЫЙ — кластер, чьи DGH вошли в трендовые этого года.",
            styles["SmallRU"]))

        for yi, year in enumerate(years_for_clusters):
            if yi > 0:
                story.append(PageBreak())
            cls = base.cluster_details_by_year.get(year, [])
            n_pat = sum(c["n"] for c in cls)
            story.append(Paragraph(
                f"<b>КЛАСТЕРЫ ЗА {year} ГОД</b>",
                styles["H1RU"]))
            story.append(Paragraph(
                f"Патентов: <b>{n_pat}</b>  |  Кластеров: <b>{len(cls)}</b>",
                styles["SmallRU"]))
            story.append(Spacer(1, 3 * mm))

            for cl in cls:
                story.append(KeepTogether(_render_cluster(cl, base, styles)))

    footer = _make_footer(reg)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return filepath
