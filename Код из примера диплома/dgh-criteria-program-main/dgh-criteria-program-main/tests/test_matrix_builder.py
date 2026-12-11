"""Тесты построения матриц и TF-IDF."""
import numpy as np

from app.core.dgh_model import DGH
from app.core.matrix_builder import (
    build_dgh_dictionary, build_term_doc_matrix,
    modernize_matrix, tfidf_weight,
)


def test_build_dgh_dictionary_unique_keys(sample_patent_dghs):
    keys, by_key, key_to_idx, counts = build_dgh_dictionary(sample_patent_dghs)
    assert len(keys) == len(by_key) == len(key_to_idx)
    assert len(keys) == 5
    # DGH[0] встречается в патентах 0 и 1 → count=2
    dgh0_key = sample_patent_dghs[0][0].to_key()
    assert counts[dgh0_key] == 2


def test_build_term_doc_matrix_shape(sample_patent_dghs):
    keys, _, key_to_idx, _ = build_dgh_dictionary(sample_patent_dghs)
    tf = build_term_doc_matrix(len(sample_patent_dghs), sample_patent_dghs, key_to_idx)
    assert tf.shape == (3, 5)


def test_build_term_doc_matrix_binary(sample_patent_dghs):
    keys, _, key_to_idx, _ = build_dgh_dictionary(sample_patent_dghs)
    tf = build_term_doc_matrix(len(sample_patent_dghs), sample_patent_dghs, key_to_idx)
    unique = np.unique(tf)
    assert set(unique.tolist()).issubset({0.0, 1.0})


def test_modernize_matrix_no_change_when_sim_zero():
    tf = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.float32)
    sim = np.eye(3, dtype=np.float32)  # без подобия между разными DGH
    mod = modernize_matrix(tf, sim)
    np.testing.assert_array_equal(mod, tf)


def test_modernize_matrix_fills_absent():
    # Патент имеет DGH_1 = 1, но не имеет DGH_0; sim[0, 1] = 0.7
    tf = np.array([[0, 1]], dtype=np.float32)
    sim = np.array([[1.0, 0.7], [0.7, 1.0]], dtype=np.float32)
    mod = modernize_matrix(tf, sim)
    assert mod[0, 0] == 0.7
    assert mod[0, 1] == 1.0


def test_tfidf_weight_idf_formula():
    # 5 документов: DGH-0 во всех, DGH-1 только в одном
    tf = np.zeros((5, 2), dtype=np.float32)
    tf[:, 0] = 1.0
    tf[0, 1] = 1.0
    weighted, idf = tfidf_weight(tf)
    assert idf[0] == 0.0  # log(5/5) = 0
    assert idf[1] > 0     # log(5/1) > 0
    np.testing.assert_allclose(weighted[:, 0], 0.0)
