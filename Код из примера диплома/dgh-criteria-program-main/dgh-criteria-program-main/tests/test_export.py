"""Тесты экспорта базы в CSV-таблицы для PostgreSQL."""
import pandas as pd

from app.db.export import export_base_to_csv


EXPECTED_TABLES = {
    "patents", "dgh_dictionary", "patent_dgh", "dgh_similarity",
    "term_doc_matrix", "dgh_trend_scores", "trend_by_year",
}


def test_export_creates_7_csv(tmp_path, sample_base):
    files = export_base_to_csv(sample_base, tmp_path)
    assert set(files.keys()) == EXPECTED_TABLES
    for name, path in files.items():
        assert (tmp_path / f"{name}.csv").exists(), f"{name}.csv не создан"


def test_export_dgh_table_columns(tmp_path, sample_base):
    files = export_base_to_csv(sample_base, tmp_path)
    df = pd.read_csv(files["dgh_dictionary"])
    expected_cols = {
        "dgh_id", "dgh_key", "action", "object", "object_children",
        "restriction", "restriction_children", "full_str", "frequency",
    }
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == sample_base.n_dgh
