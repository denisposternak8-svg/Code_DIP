-- PostgreSQL-схема для DGH Patent Trend Analyzer
-- Выполните в psql или pgAdmin для создания таблиц, затем
-- загрузите CSV из папки db_export/ через COPY FROM.

-- Патенты
CREATE TABLE IF NOT EXISTS patents (
    patent_id          INTEGER PRIMARY KEY,
    title              TEXT,
    date               DATE,
    abstract           TEXT,
    technical_function TEXT,
    dgh_raw            TEXT,
    year               SMALLINT
);

-- Словарь DGH
CREATE TABLE IF NOT EXISTS dgh_dictionary (
    dgh_id               INTEGER PRIMARY KEY,
    dgh_key              VARCHAR(500) UNIQUE NOT NULL,
    action               VARCHAR(100) NOT NULL,
    object               VARCHAR(100),
    object_children      TEXT,
    restriction          VARCHAR(100),
    restriction_children TEXT,
    full_str             TEXT,
    frequency            INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_dgh_action ON dgh_dictionary(action);
CREATE INDEX IF NOT EXISTS idx_dgh_object ON dgh_dictionary(object);
CREATE INDEX IF NOT EXISTS idx_dgh_restriction ON dgh_dictionary(restriction);

-- Связь патент ↔ DGH (прямые извлечения)
CREATE TABLE IF NOT EXISTS patent_dgh (
    patent_id INTEGER REFERENCES patents(patent_id) ON DELETE CASCADE,
    dgh_id    INTEGER REFERENCES dgh_dictionary(dgh_id) ON DELETE CASCADE,
    is_direct BOOLEAN DEFAULT TRUE,
    PRIMARY KEY (patent_id, dgh_id)
);

-- Матрица схожести DGH (sparse, ненулевые пары)
CREATE TABLE IF NOT EXISTS dgh_similarity (
    dgh_id_1   INTEGER REFERENCES dgh_dictionary(dgh_id) ON DELETE CASCADE,
    dgh_id_2   INTEGER REFERENCES dgh_dictionary(dgh_id) ON DELETE CASCADE,
    similarity REAL NOT NULL,
    PRIMARY KEY (dgh_id_1, dgh_id_2)
);
CREATE INDEX IF NOT EXISTS idx_sim_dgh1 ON dgh_similarity(dgh_id_1);

-- Модернизированная терм-документная матрица (sparse)
CREATE TABLE IF NOT EXISTS term_doc_matrix (
    patent_id INTEGER REFERENCES patents(patent_id) ON DELETE CASCADE,
    dgh_id    INTEGER REFERENCES dgh_dictionary(dgh_id) ON DELETE CASCADE,
    weight    REAL NOT NULL,
    is_direct BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (patent_id, dgh_id)
);
CREATE INDEX IF NOT EXISTS idx_tdm_patent ON term_doc_matrix(patent_id);
CREATE INDEX IF NOT EXISTS idx_tdm_dgh ON term_doc_matrix(dgh_id);

-- Критериальные оценки DGH
CREATE TABLE IF NOT EXISTS dgh_trend_scores (
    dgh_id           INTEGER PRIMARY KEY REFERENCES dgh_dictionary(dgh_id) ON DELETE CASCADE,
    trend_score      INTEGER NOT NULL,
    trend_normalized REAL NOT NULL,
    n_years          INTEGER NOT NULL
);

-- Трендовые DGH по годам
CREATE TABLE IF NOT EXISTS trend_by_year (
    year   SMALLINT NOT NULL,
    dgh_id INTEGER REFERENCES dgh_dictionary(dgh_id) ON DELETE CASCADE,
    PRIMARY KEY (year, dgh_id)
);

-- Пример импорта CSV (подставьте абсолютные пути):
-- \copy patents FROM 'db_export/patents.csv' CSV HEADER;
-- \copy dgh_dictionary FROM 'db_export/dgh_dictionary.csv' CSV HEADER;
-- \copy patent_dgh FROM 'db_export/patent_dgh.csv' CSV HEADER;
-- \copy dgh_similarity FROM 'db_export/dgh_similarity.csv' CSV HEADER;
-- \copy term_doc_matrix FROM 'db_export/term_doc_matrix.csv' CSV HEADER;
-- \copy dgh_trend_scores FROM 'db_export/dgh_trend_scores.csv' CSV HEADER;
-- \copy trend_by_year FROM 'db_export/trend_by_year.csv' CSV HEADER;
