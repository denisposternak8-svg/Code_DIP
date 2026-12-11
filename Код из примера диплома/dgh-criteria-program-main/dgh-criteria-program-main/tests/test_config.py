"""Тесты загрузки/сохранения конфигурации."""
import json

from app.core.config import AppConfig


def test_save_load_roundtrip(tmp_path):
    cfg = AppConfig(dgh_similarity_threshold=0.77, n_clusters_max=42,
                    pdf_clusters_years=7)
    path = tmp_path / "config.json"
    cfg.save(path)

    loaded = AppConfig.load(path)
    assert loaded.dgh_similarity_threshold == 0.77
    assert loaded.n_clusters_max == 42
    assert loaded.pdf_clusters_years == 7


def test_load_missing_file_returns_defaults(tmp_path):
    cfg = AppConfig.load(tmp_path / "does_not_exist.json")
    assert cfg.dgh_similarity_threshold == AppConfig().dgh_similarity_threshold


def test_load_unknown_field_ignored(tmp_path):
    """Старый/новый JSON с лишним полем не должен ломать загрузку."""
    path = tmp_path / "config.json"
    data = {"dgh_similarity_threshold": 0.5, "обсолетное_поле": "abc"}
    path.write_text(json.dumps(data), encoding="utf-8")

    cfg = AppConfig.load(path)
    assert cfg.dgh_similarity_threshold == 0.5
