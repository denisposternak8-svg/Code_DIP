"""Тесты парсинга DGH и лемматизации."""
from app.core.dgh_model import (
    DGH, lemmatize_word, parse_component, parse_dgh_string,
)


def test_lemmatize_word_basic():
    assert lemmatize_word("повышения") == "повышение"
    assert lemmatize_word("эффективности") == "эффективность"


def test_lemmatize_word_empty():
    assert lemmatize_word("") == ""
    assert lemmatize_word("-") == ""
    assert lemmatize_word("   ") == ""


def test_parse_component_simple():
    vertex, children = parse_component("обоймой статора")
    assert vertex in {"обойма", "статор"}
    assert len(children) >= 1


def test_parse_component_empty():
    assert parse_component("") == ("", [])
    assert parse_component("-") == ("", [])
    assert parse_component("   ") == ("", [])


def test_parse_dgh_string_single():
    s = "D: повышение | G: эффективность | H: работа"
    result = parse_dgh_string(s)
    assert len(result) == 1
    dgh = result[0]
    assert dgh.action == "повышение"
    assert dgh.obj == "эффективность"
    assert dgh.restriction == "работа"


def test_parse_dgh_string_multiple():
    s = ("D: повышение | G: эффективность | H: работа ; "
         "D: снижение | G: расход | H: топливо")
    result = parse_dgh_string(s)
    assert len(result) == 2
    assert result[0].action == "повышение"
    assert result[1].action == "снижение"


def test_parse_dgh_string_malformed():
    assert parse_dgh_string("") == []
    assert parse_dgh_string("   ") == []
    assert parse_dgh_string("без D-части") == []
    assert parse_dgh_string(None) == []


def test_dgh_to_key_and_full_str():
    d = DGH(action="a", obj="b", restriction="c")
    assert d.to_key() == "a|b|c"
    assert "D=a" in d.full_str()
    assert "G=b" in d.full_str()
    assert "H=c" in d.full_str()
