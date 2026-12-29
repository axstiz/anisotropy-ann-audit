from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypedDict

import numpy as np

from .config import BOOTSTRAP_B, BOOTSTRAP_CI, BOOTSTRAP_SEED, TOP_K


class RankingMetrics(TypedDict):
    ndcg: float
    recall: float
    per_query_ndcg: np.ndarray
    per_query_recall: np.ndarray


def dcg_at_k(ranked_ids: Sequence, relevant: set, k: int = TOP_K) -> float:
    dcg = 0.0
    for position, doc_id in enumerate(ranked_ids[:k]):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(position + 2.0)
    return dcg


def ndcg_at_k(ranked_ids: Sequence, relevant: set, k: int = TOP_K) -> float:
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(position + 2.0) for position in range(ideal_hits))
    if idcg <= 0.0:
        return 0.0
    return float(dcg_at_k(ranked_ids, relevant, k=k) / idcg)


def recall_at_k(ranked_ids: Sequence, relevant: set, k: int = TOP_K) -> float:
    if not relevant:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant)
    return float(hits / min(k, len(relevant)))


def evaluate_rankings(
    retrieved_ids: np.ndarray,
    relevant_sets: Sequence[set],
    k: int = TOP_K,
) -> RankingMetrics:
    retrieved = np.asarray(retrieved_ids)
    if retrieved.ndim != 2:
        raise ValueError("retrieved_ids must be 2-D (queries x k)")
    if retrieved.shape[0] != len(relevant_sets):
        raise ValueError("Number of retrieved query rows does not match qrels")
    per_query_ndcg = np.array(
        [ndcg_at_k(row.tolist(), rel, k=k) for row, rel in zip(retrieved, relevant_sets)],
        dtype=np.float64,
    )
    per_query_recall = np.array(
        [recall_at_k(row.tolist(), rel, k=k) for row, rel in zip(retrieved, relevant_sets)],
        dtype=np.float64,
    )
    return {
        "ndcg": float(per_query_ndcg.mean()),
        "recall": float(per_query_recall.mean()),
        "per_query_ndcg": per_query_ndcg,
        "per_query_recall": per_query_recall,
    }


def ann_recall_at_k(
    reference_ids: np.ndarray,
    retrieved_ids: np.ndarray,
    k: int = TOP_K,
) -> float:
    reference = np.asarray(reference_ids)
    retrieved = np.asarray(retrieved_ids)
    if reference.shape != retrieved.shape:
        raise ValueError("Reference and retrieved rankings must have identical shapes")
    if reference.ndim != 2 or reference.shape[0] == 0:
        raise ValueError("Rankings must be non-empty 2-D arrays")
    overlaps = [
        len(set(ref_row[:k].tolist()) & set(got_row[:k].tolist())) / float(k)
        for ref_row, got_row in zip(reference, retrieved)
    ]
    return float(np.mean(overlaps))


def _resample_means(scores: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, scores.size, size=(n_boot, scores.size))
    return scores[idx].mean(axis=1)


def bootstrap_mean_ci(
    scores: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    ci: float = BOOTSTRAP_CI,
) -> dict[str, float]:
    x = np.asarray(scores, dtype=np.float64)
    boot_means = _resample_means(x, n_boot=n_boot, seed=seed)
    alpha = (1.0 - ci) / 2.0
    low, high = np.percentile(boot_means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "mean": float(x.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def paired_bootstrap_delta(
    scores: np.ndarray,
    reference_scores: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    ci: float = BOOTSTRAP_CI,
) -> dict[str, float]:
    candidate = np.asarray(scores, dtype=np.float64)
    reference = np.asarray(reference_scores, dtype=np.float64)
    if candidate.shape != reference.shape or candidate.ndim != 1 or candidate.size == 0:
        raise ValueError("Paired bootstrap requires equal non-empty 1-D score arrays")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, candidate.size, size=(n_boot, candidate.size))
    boot_deltas = candidate[idx].mean(axis=1) - reference[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.percentile(boot_deltas, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    p_left = (float(np.sum(boot_deltas <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_right = (float(np.sum(boot_deltas >= 0.0)) + 1.0) / (n_boot + 1.0)
    p_value = min(1.0, 2.0 * min(p_left, p_right))
    return {
        "mean_delta": float(candidate.mean() - reference.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(p_value),
        "bootstrap_b": int(n_boot),
    }
