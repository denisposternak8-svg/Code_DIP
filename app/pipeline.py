import json
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def expert_mapping():
    rows=json.loads((Path(__file__).resolve().parents[1]/"data/catalog.json").read_text(encoding="utf8"))["effects"]
    return {(s["record_key"].partition(":")[0],s["number"]):r["id"] for r in rows for s in r["sources"] if s["source"].startswith("Эксперт/")}

PROMPT = """Найди физические эффекты в тексте патента. Карточки являются кандидатами.
Для каждой находки укажи точное название выбранной карточки, единый ID (пусто при неопределённости), роль, номера предложений и короткий конкретный признак дословно из одного указанного предложения. Не повторяй ID, если доказательства можно объединить. Карточки технических функций и методов тоже рассматриваются в рамках этого теста, с сохранением их типа.
Выбирай карточку, если в предложении прямо назван эффект или описан его отличительный механизм. Если название явное, поле feature может быть пустым. Для безымянного эффекта feature обязательно содержит физическую причину или характерное изменение, исключи общие слова, числа пунктов и фразы из карточек.
Роль определяй по контексту: предлагаемое решение — применение; известное решение или прототип — аналог; нежелательное проявление — нежелательное; при недостатке сведений — неясно. Не объединяй разные роли в одной находке. Сохраняй только поддержанные текстом эффекты, пустой список допустим."""
 
ROLES = ["применение", "аналог", "нежелательное", "неясно"]


def request_for(source, cards):
    properties = dict(name={"type": "string", "maxLength": 100},
                      id={"type": "string", "enum": [""] + list(cards)},
                      role={"type": "string", "enum": ROLES}, feature={"type": "string", "maxLength": 130},
                      sentences={"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3})
    schema = {"type": "object", "properties": {"findings": {"type": "array", "maxItems": 8,
              "items": {"type": "object", "properties": properties, "required": list(properties),
                        "additionalProperties": False}}}, "required": ["findings"], "additionalProperties": False}
    return dict(model="bonsai-2-27b", temperature=0, seed=42, max_tokens=900,
                chat_template_kwargs={"enable_thinking": False},
                messages=[dict(role="system", content=PROMPT),
                          dict(role="user", content=json.dumps(dict(source, cards=cards), ensure_ascii=False))],
                response_format={"type": "json_schema", "json_schema": {"name": "findings", "schema": schema}})



