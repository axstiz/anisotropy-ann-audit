from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import TOP_K
from src.evaluation import (
    ann_recall_at_k,
    bootstrap_mean_ci,
    dcg_at_k,
    evaluate_rankings,
    ndcg_at_k,
    paired_bootstrap_delta,
    recall_at_k,
)
from src.geometry import (
    condition_number,
    effective_rank,
    geometry_diagnostics,
    mean_cosine,
    mean_cosine_centered,
    singular_values,
)
from src.indexing import (
    build_index,
    index_memory_kb,
    measure_query_latency_ms,
    search_index,
)
from src.run_experiment import make_fit_split
from src.transforms import (
    CenteredTransform,
    RawTransform,
    ZCATransform,
    build_transforms,
    fit_zca_basis,
    measure_transform_latency_ms,
    zca_whitening_matrix,
)


def _unit_norms(X: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X, axis=1)


def test_raw_centered_and_zca_transforms_normalize_rows() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    raw = RawTransform().fit(X)
    centered = CenteredTransform().fit(X)
    zca = ZCATransform(1e-3, name="ZCA_1e-3").fit(X)
    for transform in (raw, centered, zca):
        Y = transform.transform(X)
        assert Y.shape == X.shape
        assert Y.dtype == np.float32
        assert np.isfinite(Y).all()
        assert np.allclose(_unit_norms(Y), 1.0, atol=1e-5)
    assert raw.memory_kb == 0.0
    assert centered.memory_kb > 0.0
    assert zca.memory_kb > centered.memory_kb
    assert np.allclose(centered.transform(X), np.array([
        (row - X.mean(axis=0)) / max(np.linalg.norm(row - X.mean(axis=0)), 1e-12)
        for row in X
    ], dtype=np.float32), atol=1e-5)


def test_zca_whitening_matrix_matches_covariance_identity() -> None:
    rng = np.random.default_rng(1)
    scales = np.array([5.0, 2.0, 0.5, 0.1])
    X = rng.normal(size=(4000, 4)) * scales
    basis = fit_zca_basis(X)
    assert np.all(np.diff(basis["eigvals"]) <= 1e-9)
    X64 = X.astype(np.float64)
    Xc = X64 - X64.mean(axis=0)
    cov = (Xc.T @ Xc) / (X.shape[0] - 1)
    eps = 1e-1
    W = zca_whitening_matrix(basis["eigvals"], basis["eigvecs"], eps).astype(np.float64)
    expected = (
        basis["eigvecs"]
        @ np.diag(basis["eigvals"] / (basis["eigvals"] + eps))
        @ basis["eigvecs"].T
    )
    assert np.allclose(W @ cov @ W, expected, atol=1e-4)
    assert np.allclose(W, W.T, atol=1e-6)
    assert np.allclose(basis["mu"], X64.mean(axis=0).astype(np.float32), atol=1e-5)


def test_zca_regularization_supports_rank_deficient_fit() -> None:
    rng = np.random.default_rng(2)
    X_fit = rng.normal(size=(20, 64)).astype(np.float32)
    transform = ZCATransform(1e-5, name="ZCA_1e-5").fit(X_fit)
    X_eval = rng.normal(size=(10, 64)).astype(np.float32)
    Y = transform.transform(X_eval)
    assert np.isfinite(Y).all()
    assert np.allclose(_unit_norms(Y), 1.0, atol=1e-5)
    transforms = build_transforms(X_fit, ["Raw", "Centered", "ZCA_1e-1", "ZCA_1e-3"])
    assert set(transforms) == {"Raw", "Centered", "ZCA_1e-1", "ZCA_1e-3"}
    assert transforms["Raw"].name == "Raw"
    assert transforms["ZCA_1e-3"].name == "ZCA_1e-3"


def test_transform_latency_returns_positive_number() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 16)).astype(np.float32)
    Q = rng.normal(size=(5, 16)).astype(np.float32)
    transform = CenteredTransform().fit(X)
    latency = measure_transform_latency_ms(transform, Q, passes=1)
    assert np.isfinite(latency)
    assert latency > 0.0


def test_geometry_diagnostics_match_closed_form() -> None:
    s = singular_values(np.diag([3.0, 1.0]), normalize=False)
    assert np.allclose(s, [3.0, 1.0])
    assert math.isclose(effective_rank(np.array([1.0, 1.0])), 2.0, rel_tol=1e-12)
    assert math.isclose(condition_number(s), 3.0, rel_tol=1e-12)
    identical = np.ones((5, 4), dtype=np.float32) * 2.0
    assert math.isclose(mean_cosine(identical, n_pairs=100, seed=42), 1.0, abs_tol=1e-6)
    assert math.isclose(
        mean_cosine_centered(identical, n_pairs=100, seed=42), 0.0, abs_tol=1e-6
    )
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 8)).astype(np.float32)
    summary, spectrum = geometry_diagnostics(X, n_pairs=200, seed=42)
    assert spectrum.shape == (8,)
    assert math.isclose(float(spectrum[0]), 1.0, rel_tol=1e-12)
    assert np.all(np.diff(spectrum) <= 1e-9)
    assert set(summary) == {
        "MeanCosine",
        "MeanCosine_Centered",
        "EffectiveRank",
        "ConditionNumber",
        "SigmaMax",
        "SigmaMin",
    }
    assert all(np.isfinite(list(summary.values())))


def test_metrics_closed_form_and_shapes() -> None:
    relevant = {0, 2}
    ranked = [2, 1, 0]
    expected_dcg = 1.0 + 1.0 / math.log2(4.0)
    expected_idcg = 1.0 + 1.0 / math.log2(3.0)
    assert math.isclose(dcg_at_k(ranked, relevant, k=3), expected_dcg, rel_tol=1e-12)
    assert math.isclose(
        ndcg_at_k(ranked, relevant, k=3), expected_dcg / expected_idcg, rel_tol=1e-12
    )
    assert math.isclose(recall_at_k([0, 1, 2], {0, 2, 3, 4}, k=10), 0.5)
    assert math.isclose(recall_at_k(list(range(10)), set(range(20)), k=10), 1.0)
    retrieved = np.array([[0, 1, 2, 9, 8, 7, 6, 5, 4, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]])
    out = evaluate_rankings(retrieved, [{0, 2}, {0, 1}], k=10)
    assert out["per_query_ndcg"].shape == (2,)
    assert out["per_query_recall"].shape == (2,)
    assert out["ndcg"] == pytest.approx(float(out["per_query_ndcg"].mean()))
    assert out["recall"] == pytest.approx(float(out["per_query_recall"].mean()))


def test_ann_recall_and_bootstrap() -> None:
    reference = np.tile(np.arange(10), (2, 1))
    retrieved = reference.copy()
    retrieved[0, 5:] = np.arange(10, 15)
    assert ann_recall_at_k(reference, reference, k=10) == 1.0
    assert ann_recall_at_k(reference, retrieved, k=10) == pytest.approx(0.75)

    rng = np.random.default_rng(5)
    reference_scores = rng.uniform(0.2, 0.5, size=80)
    candidate_scores = reference_scores + 0.1
    first = paired_bootstrap_delta(candidate_scores, reference_scores, n_boot=500, seed=7)
    second = paired_bootstrap_delta(candidate_scores, reference_scores, n_boot=500, seed=7)
    assert first == second
    assert first["mean_delta"] == pytest.approx(0.1)
    assert first["ci_low"] > 0.0
    assert first["ci_high"] >= first["ci_low"]
    assert 0.0 <= first["p_value"] <= 1.0
    assert first["p_value"] < 0.05
    zero = paired_bootstrap_delta(reference_scores, reference_scores, n_boot=100, seed=7)
    assert zero["p_value"] == pytest.approx(1.0)
    ci = bootstrap_mean_ci(reference_scores, n_boot=500, seed=7)
    assert np.isfinite([ci["mean"], ci["ci_low"], ci["ci_high"]]).all()
    assert ci["ci_low"] <= ci["ci_high"]


def test_fit_split_is_deterministic_and_disjoint() -> None:
    fit_a, eval_a = make_fit_split(101, seed=42)
    fit_b, eval_b = make_fit_split(101, seed=42)
    assert np.array_equal(fit_a, fit_b)
    assert np.array_equal(eval_a, eval_b)
    assert len(fit_a) == 50 and len(eval_a) == 51
    assert set(fit_a).isdisjoint(set(eval_a))
    assert np.array_equal(np.sort(np.concatenate([fit_a, eval_a])), np.arange(101))


def test_faiss_index_builders_and_profiling() -> None:
    rng = np.random.default_rng(6)
    X = rng.normal(size=(512, 384)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.normal(size=(12, 384)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    flat, flat_build = build_index("FlatIP", X)
    assert flat_build >= 0.0
    _, flat_ids = search_index(flat, Q, k=TOP_K)
    assert flat_ids.shape == (Q.shape[0], TOP_K)
    assert ann_recall_at_k(flat_ids, flat_ids, k=TOP_K) == 1.0
    assert index_memory_kb(flat) > 0.0

    hnsw, hnsw_build = build_index("HNSW", X)
    assert hnsw_build >= 0.0
    _, hnsw_ids = search_index(hnsw, Q, k=TOP_K)
    assert hnsw_ids.shape == (Q.shape[0], TOP_K)
    assert 0.0 <= ann_recall_at_k(flat_ids, hnsw_ids, k=TOP_K) <= 1.0
    assert index_memory_kb(hnsw) > 0.0

    ivfpq, ivfpq_build = build_index("IVFPQ", X, train_embeddings=X[:256])
    assert ivfpq_build >= 0.0
    _, ivfpq_ids = search_index(ivfpq, Q, k=TOP_K)
    assert ivfpq_ids.shape == (Q.shape[0], TOP_K)
    assert 0.0 <= ann_recall_at_k(flat_ids, ivfpq_ids, k=TOP_K) <= 1.0
    assert index_memory_kb(ivfpq) > 0.0

    latency = measure_query_latency_ms(flat, Q, passes=1, warmup=False)
    assert np.isfinite(latency) and latency > 0.0
    with pytest.raises(ValueError):
        build_index("IVFPQ", X, train_embeddings=X[:10])
    with pytest.raises(ValueError):
        build_index("Unknown", X)
