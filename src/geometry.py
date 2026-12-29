from __future__ import annotations

import numpy as np

from .config import MEAN_COSINE_PAIRS, SEED
from .transforms import l2_normalize_rows


def _pair_indices(n_rows: int, n_pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n_rows < 2:
        raise ValueError("At least two rows are required to sample pairs")
    rng = np.random.default_rng(seed)
    first = rng.integers(0, n_rows, size=n_pairs)
    offset = rng.integers(1, n_rows, size=n_pairs)
    second = (first + offset) % n_rows
    return first, second


def mean_cosine(
    X: np.ndarray, n_pairs: int = MEAN_COSINE_PAIRS, seed: int = SEED
) -> float:
    Xn = l2_normalize_rows(X, dtype=np.float64)
    first, second = _pair_indices(Xn.shape[0], n_pairs, seed)
    return float(np.sum(Xn[first] * Xn[second], axis=1).mean())


def mean_cosine_centered(
    X: np.ndarray, n_pairs: int = MEAN_COSINE_PAIRS, seed: int = SEED
) -> float:
    X64 = np.asarray(X, dtype=np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    return mean_cosine(Xc, n_pairs=n_pairs, seed=seed)


def singular_values(X: np.ndarray, normalize: bool = True) -> np.ndarray:
    X64 = l2_normalize_rows(X, dtype=np.float64) if normalize else np.asarray(X, dtype=np.float64)
    _, s, _ = np.linalg.svd(X64, full_matrices=False)
    return s.astype(np.float64, copy=False)


def effective_rank(singular_values_: np.ndarray) -> float:
    s = np.asarray(singular_values_, dtype=np.float64)
    energy = s**2
    total = float(energy.sum())
    if total <= 0.0:
        return 0.0
    p = energy / total
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p))))


def condition_number(singular_values_: np.ndarray) -> float:
    s = np.asarray(singular_values_, dtype=np.float64)
    if s.size == 0:
        return 0.0
    return float(s[0] / max(float(s[-1]), 1e-12))


def geometry_diagnostics(
    X_raw: np.ndarray,
    n_pairs: int = MEAN_COSINE_PAIRS,
    seed: int = SEED,
) -> tuple[dict[str, float], np.ndarray]:
    X64 = np.asarray(X_raw, dtype=np.float64)
    raw_mean_cosine = mean_cosine(X64, n_pairs=n_pairs, seed=seed)
    centered_mean_cosine = mean_cosine_centered(X64, n_pairs=n_pairs, seed=seed)
    s = singular_values(X64, normalize=True)
    summary = {
        "MeanCosine": raw_mean_cosine,
        "MeanCosine_Centered": centered_mean_cosine,
        "EffectiveRank": effective_rank(s),
        "ConditionNumber": condition_number(s),
        "SigmaMax": float(s[0]),
        "SigmaMin": float(s[-1]),
    }
    normalized_spectrum = s / max(float(s[0]), 1e-12)
    return summary, normalized_spectrum
