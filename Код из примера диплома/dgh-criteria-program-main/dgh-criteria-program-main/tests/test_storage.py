"""Тесты сохранения/загрузки AnalysisBase."""
import pickle

import numpy as np

from app.core.storage import save_base, load_base, list_bases


def test_save_load_roundtrip(tmp_path, sample_base):
    out = save_base(sample_base, tmp_path / "base1")
    loaded = load_base(out)

    assert loaded.name == sample_base.name
    assert loaded.dgh_keys == sample_base.dgh_keys
    assert loaded.n_patents == sample_base.n_patents
    assert loaded.n_dgh == sample_base.n_dgh
    assert loaded.n_years == sample_base.n_years
    assert loaded.trend_scores == sample_base.trend_scores
    assert loaded.patent_technical_functions == sample_base.patent_technical_functions
    np.testing.assert_array_equal(loaded.tf_matrix, sample_base.tf_matrix)
    np.testing.assert_array_equal(loaded.dgh_sim_matrix, sample_base.dgh_sim_matrix)


def test_load_old_base_no_tf_field(tmp_path, sample_base):
    """Старая база без patent_technical_functions должна загружаться."""
    out = save_base(sample_base, tmp_path / "old_base")
    # Симулируем старую базу: удаляем поле из pkl
    with open(out / "base.pkl", "rb") as f:
        data = pickle.load(f)
    data.pop("patent_technical_functions", None)
    with open(out / "base.pkl", "wb") as f:
        pickle.dump(data, f)

    loaded = load_base(out)
    assert loaded.patent_technical_functions == []


def test_list_bases_filters_invalid(tmp_path, sample_base):
    save_base(sample_base, tmp_path / "valid")
    (tmp_path / "no_meta").mkdir()  # папка без meta.json
    (tmp_path / "file.txt").write_text("not a dir")

    bases = list_bases(tmp_path)
    names = [b["name"] for b in bases]
    assert "test_base" in names
    assert len(bases) == 1
