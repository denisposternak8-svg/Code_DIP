"""Формирование из технических функций патентов в стурктуру DGH (Действие — Объект — Ограничение)"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import pymorphy3


_MORPH: Optional[pymorphy3.MorphAnalyzer] = None


def _morph() -> pymorphy3.MorphAnalyzer:
    global _MORPH
    if _MORPH is None:
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


@dataclass
class DGH:
    """Структура DGH — техническая функция.

    D (действие)     — лемма первого слова
    G (объект)       — вершина + дочерние
    H (ограничение)  — вершина + дочерние
    """
    action: str
    obj: str
    obj_children: List[str] = field(default_factory=list)
    restriction: str = ""
    restriction_children: List[str] = field(default_factory=list)

    def to_key(self) -> str:
        return f"{self.action}|{self.obj}|{self.restriction}"

    def full_str(self) -> str:
        parts = [f"D={self.action}"]
        g_str = self.obj or "-"
        if self.obj_children:
            g_str += f" [{', '.join(self.obj_children)}]"
        parts.append(f"G={g_str}")
        h_str = self.restriction or "-"
        if self.restriction_children:
            h_str += f" [{', '.join(self.restriction_children)}]"
        parts.append(f"H={h_str}")
        return " | ".join(parts)

    def __repr__(self) -> str:
        return f"DGH({self.full_str()})"


def lemmatize_word(word: str) -> str:
    word = word.strip().lower()
    if not word or word == "-":
        return ""
    return _morph().parse(word)[0].normal_form


def parse_component(raw: str) -> Tuple[str, List[str]]:
    raw = raw.strip()
    if not raw or raw == "-":
        return "", []
    words = raw.lower().split()
    if not words:
        return "", []

    parsed = []
    for w in words:
        w_clean = re.sub(r"[^а-яёa-z\-]", "", w)
        if len(w_clean) < 2:
            continue
        p = _morph().parse(w_clean)[0]
        parsed.append({
            "lemma": p.normal_form,
            "pos": str(p.tag.POS) if p.tag.POS else "UNKN",
        })
    if not parsed:
        return "", []

    vertex, vertex_idx = "", -1
    for idx, pw in enumerate(parsed):
        if pw["pos"] == "NOUN":
            vertex, vertex_idx = pw["lemma"], idx
            break
    if not vertex:
        vertex, vertex_idx = parsed[0]["lemma"], 0

    skip_pos = {"PREP", "CONJ", "PRCL", "INTJ"}
    children: List[str] = []
    for idx, pw in enumerate(parsed):
        if idx == vertex_idx:
            continue
        if pw["pos"] in skip_pos:
            continue
        if pw["lemma"] and pw["lemma"] != vertex:
            children.append(pw["lemma"])

    return vertex, children


def parse_dgh_string(dgh_string: str) -> List[DGH]:
    """Разбор ячейки CSV в список DGH.

    Формат: 'D: ... | G: ... | H: ... ; D: ... | G: ... | H: ...'
    """
    if not isinstance(dgh_string, str) or not dgh_string.strip():
        return []

    result: List[DGH] = []
    for part in dgh_string.split(";"):
        part = part.strip()
        if not part:
            continue

        d_match = re.search(r"D\s*:\s*([^|]+)", part)
        g_match = re.search(r"G\s*:\s*([^|]+)", part)
        h_match = re.search(r"H\s*:\s*(.*?)$", part)
        if not d_match:
            continue

        d_raw = d_match.group(1).strip()
        action = lemmatize_word(d_raw.split()[0]) if d_raw and d_raw != "-" else ""
        if not action:
            continue

        g_raw = g_match.group(1).strip() if g_match else ""
        obj_vertex, obj_children = parse_component(g_raw)

        h_raw = h_match.group(1).strip() if h_match else ""
        restr_vertex, restr_children = parse_component(h_raw)

        result.append(DGH(
            action=action,
            obj=obj_vertex,
            obj_children=obj_children,
            restriction=restr_vertex,
            restriction_children=restr_children,
        ))
    return result
