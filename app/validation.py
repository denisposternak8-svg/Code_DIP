"""Привязка к исходным предложениям. Экспертная разметка здесь не используется."""
import csv
import re
from functools import lru_cache
from pathlib import Path
import pymorphy3

MORPH = pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=12000)
def lemma(word):
    return MORPH.parse(word.casefold().replace("ё", "е"))[0].normal_form


def tokens(text):
    return list(re.finditer(r"[а-яёa-z0-9]+", text, re.I))


def aliases(name):
    # Only explicit alternatives present in the catalogue name.
    parts = re.split(r"\s+или\s+|[();]", name)
    return [p.strip() for p in parts if len(tokens(p)) >= 2]


def name_quote(name, sentence):
    wanted = [lemma(t.group()) for t in tokens(name)]
    actual = tokens(sentence)
    if not wanted:
        return ""
    values = [lemma(t.group()) for t in actual]
    for start in range(len(values) - len(wanted) + 1):
        if values[start:start + len(wanted)] == wanted:
            return sentence[actual[start].start():actual[start + len(wanted) - 1].end()]
    return ""


def matching_ids(name, catalog):
    normalized = {tuple(lemma(t.group()) for t in tokens(a)) for a in aliases(name)}
    return [key for key, card in catalog.items()
            if any(tuple(lemma(t.group()) for t in tokens(a)) in normalized for a in aliases(card["name"]))]

CATALOG = Path(__file__).resolve().parents[1] / "Экспертный тест RAG_v01/physical_effect_rag-main/data/parsed_effects.csv"


@lru_cache(maxsize=1)
def catalog_index():
    with CATALOG.open(encoding="utf-8-sig", newline="") as stream:
        return {r["id"]: {"name": r["name"].strip(), "definition": r["description"][:380]} for r in csv.DictReader(stream)}


def quote(phrase, sentence):
    if not phrase.strip():
        return ""
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(p) for p in phrase.split()) + r"(?!\w)"
    match = re.search(pattern, sentence, re.I)
    return match.group() if match else ""


def field_quote(phrase, sentence):
    literal = quote(phrase, sentence)
    if literal:
        return literal
    # Allow only a case ending of an action noun before identical trailing words.
    parts = phrase.strip().split()
    if len(parts) < 2 or not re.fullmatch(r"[а-яё]{4,}(?:ние|тие)", parts[0], re.I):
        return ""
    pattern = r"\b" + re.escape(parts[0][:-1]) + r"(?:е|я|ю|и|ем)\s+" + r"\s+".join(map(re.escape, parts[1:])) + r"(?!\w)"
    match = re.search(pattern, sentence, re.I)
    return match.group() if match else ""


def named_cards(source, catalog):
    text = " ".join(source["sentences"].values()).lower()
    matches = [(k, v) for k, v in catalog.items()
               if any(name_quote(a, s) for a in aliases(v["name"]) for s in source["sentences"].values())]
    return dict(sorted(matches, key=lambda p: -len(p[1]["name"]))[:6])


CHANGE = re.compile(r"возник|измен|уменьш|увелич|пониж|повыш|снижа|сниже|нагрев|охлаж|отраж|прелом|преобраз|выдел|поглощ|поляриз|рассея|деформ", re.I)
SOFTWARE = re.compile(r"компьютерн\w* задач|классификаци\w* объект|машинн\w* обучен|программн\w* (?:модул|код)|числов\w* признак", re.I)
CAUSAL = re.compile(r"при |под действием|воздейств|вызыва|обуслов|привод|вследствие|обеспечива|в результате", re.I)


def check(item, source, cards, catalog):
    sentences = source["sentences"]
    cited = {i for i in item["sentences"] if str(i) in sentences}
    options = []
    for group in source["paragraphs"].values():
        for index, first in enumerate(group):
            if first not in cited:
                continue
            window = []
            for i in group[index:index + 3]:
                if i not in cited:
                    break
                window.append(i)
                fields = {}
                for field in ("name", "input", "object", "change", "basis"):
                    for j in window:
                        literal = (next((q for a in aliases(item[field]) if (q := name_quote(a, sentences[str(j)]))), "")
                                   if field == "name" else field_quote(item[field], sentences[str(j)]))
                        if literal:
                            fields[field] = {"sentence": j, "quote": literal}
                            break
                # Favour a self-contained citation and retain original offsets via sentence IDs.
                options.append((len(fields), -len(window), list(window), fields))
    if not options:
        return {"status": "отклонено", "reason": "Ссылка вне выбранного текста"}
    _, _, window, fields = max(options, key=lambda x: x[:2])
    evidence = {str(i): sentences[str(i)] for i in window}
    context = item["context"]
    if any(re.match(r"\s*(?:известен|известна|известно|известны|в известном)\b", s, re.I) for s in evidence.values()):
        context = "аналог"
    result = {"evidence": evidence, "fields": fields, "context": context, "model_id": item["id"]}
    name = item["name"].strip().casefold()
    exact = matching_ids(name, catalog) if name and "name" in fields else []
    key = item["id"]
    # A named component plus an explicit physical dependency may support an eponymous card.
    linked = False
    if key in cards and cards[key]["name"].casefold() == name and {"input", "object", "basis"} <= fields.keys():
        eponym = re.fullmatch(r"эффект\s+([А-ЯЁ][а-яё-]+)", cards[key]["name"], re.I)
        j = fields["object"]["sentence"]
        sentence = sentences[str(j)]
        linked = bool(eponym and quote(eponym[1], fields["object"]["quote"])
                      and fields["basis"]["sentence"] == j and CHANGE.search(sentence) and CAUSAL.search(sentence))
        if linked and j - 1 in cited and any(j in g and j - 1 in g for g in source["paragraphs"].values()):
            preceding = sentences[str(j - 1)]
            if re.match(r"\s*извест(?:ен|на|но|ны)\b", preceding, re.I) and quote(eponym[1], preceding):
                context = "аналог"
                result.update(context=context, context_evidence={str(j - 1): preceding})
    mechanism = {"input", "object", "change"} <= fields.keys() and CHANGE.search(fields["change"]["quote"])
    if mechanism:
        mechanism = (CAUSAL.search(" ".join(evidence.values())) and not SOFTWARE.search(fields["object"]["quote"])
                     and fields["change"]["quote"].casefold() not in fields["input"]["quote"].casefold())
        if re.search(r"хэш|хеш|оцифрован|бит|программн|нейросет", " ".join(f["quote"] for f in fields.values()), re.I):
            mechanism = False
    explicit = "name" in fields and (exact or re.search(r"\bэффект\b", name))
    if not (explicit or linked or mechanism):
        return dict(result, status="отклонено", reason="Нет подтверждённого названия или текстовых признаков физического изменения")
    selected = exact[0] if len(exact) == 1 else key if linked else None
    return dict(result, status="описание механизма" if mechanism else "упоминание",
                proposed_id=selected, id_source="название в тексте" if selected in exact else "название компонента и описание действия" if linked else None)
