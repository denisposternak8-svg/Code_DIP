"""Настраиваемые параметры приложения."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass
class AppConfig:
    # ── Подобие DGH ──
    dgh_similarity_threshold: float = 0.5
    min_kd_threshold: float = 0.4
    min_kg_threshold: float = 0.4
    word2vec_topn: int = 10
    w2v_model_mode: str = "skipgram"          # 'skipgram' | 'cbow'
    idf_threshold: float = -1.0               # -1 = отключён

    # ── Кластеризация ──
    n_clusters_max: int = 150
    top_clusters: int = 30
    fuzzy_threshold: float = 0.2
    min_cluster_size_pct: float = 0.02
    min_cluster_size_abs: int = 3

    # ── Подкластеризация по H ──
    max_sub_clusters: int = 3
    min_for_subcluster: int = 10
    min_subcluster_size: int = 5

    # ── PDF-отчёт ──
    pdf_clusters_years: int = 3       # сколько последних лет включать в раздел "Кластеры"

    # ── Пути к моделям (папка models/) ──
    t5_model_path: str = str(ROOT_DIR / "models" / "t5_finetuned")
    t5_tokenizer_path: str = str(ROOT_DIR / "models" / "t5_tokenizer")

    extraction_backend: str = "t5"
    llama_url: str = "http://127.0.0.1:8087"
    llama_audit_path: str = ""

    # ── T5 inference (производительность) ──
    t5_device: str = "auto"            # 'auto' | 'cuda' | 'cpu'
    t5_batch_size: int = 16            # на CPU авто-уменьшается
    t5_max_new_tokens: int = 64        # cap длины generation
    t5_use_fp16: bool = True           # применяется только на CUDA
    t5_greedy: bool = True             # do_sample=False для воспроизводимости
    w2v_skipgram_path: str = str(ROOT_DIR / "models" / "word2vec_skipgram.model")
    w2v_cbow_path: str = str(ROOT_DIR / "models" / "word2vec_cbow.model")
    dgh_extractor_path: str = str(ROOT_DIR / "scripts" / "DGH_extractor.py")

    # ── Шрифты для PDF ──
    pdf_font_regular: str = "C:/Windows/Fonts/times.ttf"
    pdf_font_bold: str = "C:/Windows/Fonts/timesbd.ttf"

    # ── Пути хранения баз ──
    bases_dir: str = str(ROOT_DIR / "app" / "data" / "bases")

    # ── Входные файлы для UI по умолчанию ──
    default_csv: str = str(ROOT_DIR / "data" / "patentsF01_F02.csv")
    default_json: str = str(ROOT_DIR / "data" / "new_patents.json")

    # ── PostgreSQL (опционально) ──
    pg_dsn: str = ""  # 'postgresql://user:pass@localhost/dbname'

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        path = Path(path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


DEFAULT_CONFIG_PATH = ROOT_DIR / "app" / "data" / "config.json"


def load_config() -> AppConfig:
    return AppConfig.load(DEFAULT_CONFIG_PATH)


def save_config(cfg: AppConfig) -> None:
    cfg.save(DEFAULT_CONFIG_PATH)
