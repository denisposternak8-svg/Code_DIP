"""Поиск по единому справочнику с сохранением происхождения карточек."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from validation import aliases, name_quote, lemma, tokens

BASE = Path(__file__).resolve().parents[1]
FILE = BASE / "data/catalog.json"


def load_catalog():
    rows = json.loads(FILE.read_text(encoding="utf8"))["effects"]
    cards = {}
    mapping = {}
    for row in rows:
        for source in row["sources"]:
            if source["source"].startswith("Эксперт/"):
                patent, _, index = source["record_key"].partition(":")
                mapping[(patent, source["number"])] = row["id"]
        cards[row["id"]] = {"name": row["search_name"], "definition": row["search_description"][:300],
                            "aliases": row["search_aliases"] + ([row["name"]] if len(row["name"])<120 else []),
                            "features": row["search_features"][:160],
                            "catalog_status": row.get("working_status") or row["status"]}
    cards["FE00439"]["aliases"] += ["электрокапиллярное движение", "электрокапиллярная кривая", "электрокапиллярное явление"]
    return cards, mapping


class UnifiedRetriever:
    def __init__(self, embedding_model):
        from sentence_transformers import SentenceTransformer
        self.cards, _ = load_catalog()
        self.ids = list(self.cards)
        self.embedder = SentenceTransformer(embedding_model)
        fingerprint = hashlib.sha256(json.dumps(self.cards, ensure_ascii=False).encode()).hexdigest()[:16]
        cache = Path(__file__).parent / f"e5_{fingerprint}.npy"
        if cache.exists():
            self.vectors = np.load(cache, allow_pickle=False)
        else:
            texts = ["passage: " + c["name"] + ". " + c["definition"] + " " + c["features"] for c in self.cards.values()]
            self.vectors = self.embedder.encode(texts, batch_size=16, normalize_embeddings=True,
                                                show_progress_bar=True)
            np.save(cache, self.vectors)
        assert len(self.vectors) == len(self.ids)

    def candidates(self, source):
        named = []
        for key, card in self.cards.items():
            hits = [(a,i) for a in names(card) for i,s in source["sentences"].items() if name_quote(a,s)]
            if hits:
                named.append((max(len(tokens(a)) for a,i in hits),len({i for a,i in hits}),key,card))
        named.sort(key=lambda t:(-t[0],-t[1],t[2]))
        unique = {}
        for _,_,key,card in named:
            unique.setdefault(normalize_title(card["name"]), (key, {**card,"search":"название"}))
        found = dict(list(unique.values())[:6])
        passages = ["query: " + " ".join(source["sentences"][str(i)] for i in group)
                    for group in source["paragraphs"].values()]
        query = self.embedder.encode(passages, normalize_embeddings=True)
        scores = query @ self.vectors.T
        # Prefer direct names, then best semantic neighbour per passage.
        ranked = np.argsort(-scores.max(axis=0))
        used_names = {normalize_title(card["name"]) for card in found.values()}
        for index in ranked:
            key = self.ids[int(index)]
            card = self.cards[key]
            title = normalize_title(card["name"])
            if len(found) >= 6:
                break
            if title not in used_names:
                found[key] = {**card, "search": "E5"}
                used_names.add(title)
        return found


def normalize_title(text):
    return re.sub(r"[^а-яa-z0-9]+", "", text.casefold().replace("ё", "е"))


def names(card):
    return [a for a in dict.fromkeys(aliases(card["name"]) + card.get("aliases", [])) if len(tokens(a)) >= 2]


def augment_source(source, full_text, cards, max_extra=2400):
    """Find explicit catalogue names throughout original description, then add
    up to a few compact neighbouring sentences to the comparable v09 input."""
    phrases = {}
    for card in cards.values():
        for name in names(card):
            ts = tuple(lemma(t.group()) for t in tokens(name))
            if len(ts)>=2:
                phrases.setdefault(ts[0],set()).add(ts)
    selected = " ".join(source["sentences"].values())
    result = {"sentences":dict(source["sentences"]), "paragraphs":dict(source["paragraphs"])}
    ranked = []
    for para in full_text.split("\n\n"):
        sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9])",para)
        for i,s in enumerate(sentences):
            ts = [lemma(t.group()) for t in tokens(s)]
            matches = {phrase for j,t in enumerate(ts) for phrase in phrases.get(t,[]) if tuple(ts[j:j+len(phrase)])==phrase}
            if not matches or s in selected:
                continue
            score = max(len(p) for p in matches) + sum("эффект" in p or "электрокапиллярный" in p for p in matches)
            ranked.append((score, s, sentences[max(0,i-1):i+2]))
    used = 0
    for _,sentence,group in sorted(ranked,key=lambda x:-x[0]):
        if sentence in result["sentences"].values():
            continue
        extra = [s for s in group if s.strip() and s not in result["sentences"].values()]
        length = sum(map(len,extra))
        if not extra or used+length>max_extra:
            continue
        ids=[]
        for s in extra:
            i = len(result["sentences"])+1
            result["sentences"][str(i)] = s
            ids.append(i)
        result["paragraphs"]["дополнение."+str(ids[0])] = ids
        used+=length
    return result


ANALOG = re.compile(r"\b(?:известен|известна|известно|известны|известный|прототип[а-я]*|аналог[а-я]*)\b", re.I)
APPLICATION = re.compile(r"\b(?:предлагаем[а-я]*|заявляем[а-я]*|настоящее изобретение|согласно изобретению|в данном изобретении)\b", re.I)
NEGATIVE = re.compile(r"\b(?:нежелательн[а-я]*|недостат[а-я]*|вредн[а-я]*|паразитн[а-я]*)\b", re.I)
PHYSICAL_CHANGE = re.compile(r"измен|возник|увелич|уменьш|сниж|повыш|поворот|вращ|отраж|прелом|поглощ|выдел|выталки|индуц|преобраз|разлага|завис|нагрев|охлаж|деформ|сжим|расшир", re.I)
PHYSICAL_TERM = re.compile(r"температур|давлен|свет|поляризац|магнит|электр|ток|тепл|луч|волна|сопротивлен|вязкост|плотност|сил[ауые]|напряж|заряд|пол[еяю]|излучен", re.I)


def validate(item, source, cards):
    key = item["id"]
    card = cards.get(key)
    if card and item.get("name") and not any(normalize_title(item["name"]) == normalize_title(a) for a in [card["name"],*names(card)]):
        return dict(item=item, proposed_id=None,status="отклонено",reason="Название модели не соответствует выбранной карточке", witnesses=[])
    evidence = {}
    witnesses = []
    cited = set(item["sentences"])
    # For a named card, recover other actual mentions if the model cited an
    # unrelated or incomplete sentence. Each recovered quotation is recorded.
    recovered = {int(i) for i, s in source["sentences"].items()
                 if card and any(name_quote(a, s) for a in names(card))}
    for i in sorted(cited | recovered):
        sentence = source["sentences"].get(str(i), "")
        if not re.search(r"[а-яё]{3,}", sentence, re.I):
            continue
        evidence[str(i)] = sentence
        literal = next((q for a in names(card) if (q := name_quote(a, sentence))), "") if card else ""
        # A mechanism must be quoted verbatim. Its physical equivalence still needs review.
        feature = item.get("feature", "").strip()
        feature_match = (name_quote(feature, sentence)
                         if len(feature.split()) >= 3 and PHYSICAL_CHANGE.search(feature)
                         and PHYSICAL_TERM.search(feature) else None)
        if not literal and not feature_match:
            continue
        context = {}
        for group in source["paragraphs"].values():
            if i in group:
                pos = group.index(i)
                context = {str(j): source["sentences"][str(j)] for j in group[max(0,pos-1):pos+2]}
                break
        previous = context.get(str(i-1), "")
        role = "неясно"
        if source.get("field") == "формула":
            role = "применение"
        elif NEGATIVE.search(sentence):
            role = "нежелательное"
        elif re.search(r"выбран[а-я]* за прототип|способ[ -]прототип|известн[а-я]* (?:способ|устройств)", sentence, re.I):
            role = "аналог"
        elif APPLICATION.search(sentence) and not ANALOG.search(sentence):
            role = "применение"
        elif ANALOG.search(sentence) and not APPLICATION.search(sentence):
            role = "аналог"
        elif not APPLICATION.search(sentence) and ANALOG.search(previous):
            role = "аналог"
        elif APPLICATION.search(previous):
            role = "применение"
        witnesses.append(dict(sentence=i, quote=literal or feature_match, type="название" if literal else "физический признак",
                              role=role, context=context, recovered=i not in cited))
    named = any(w["type"] == "название" for w in witnesses)
    status = "название подтверждено текстом" if named else "требует смысловой проверки" if witnesses else "отклонено"
    return dict(item=item, evidence=evidence, witnesses=witnesses, proposed_id=key if card and witnesses else None,
                status=status, reason=None if witnesses else "Нет дословного названия или конкретного признака в указанных предложениях")


def deduplicate(results, cards):
    """Combine one card's evidence without deleting distinct roles or sentences."""
    merged = {}
    rejected = []
    for result in results:
        key = result.get("proposed_id")
        if not key:
            rejected.append(result)
            continue
        if key not in merged:
            merged[key] = result
            result["model_items"] = [result["item"]]
            result["item"] = {**result["item"],"name":cards[key]["name"]}
            continue
        target = merged[key]
        target["model_items"].append(result["item"])
        target["evidence"].update(result["evidence"])
        for witness in result["witnesses"]:
            if witness not in target["witnesses"]:
                target["witnesses"].append(witness)
        if result["status"] == "название подтверждено текстом":
            target["status"] = result["status"]
    return list(merged.values()) + rejected

