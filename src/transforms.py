from __future__ import annotations

import time
from typing import Any

import numpy as np

from .config import (
    CENTERED_TRANSFORM,
    RAW_TRANSFORM,
    TRANSFORM_LATENCY_PASSES,
    TRANSFORMS,
    ZCA_EPSILONS,
)


def l2_normalize_rows(
    X: np.ndarray, eps: float = 1e-12, dtype: np.dtype = np.float32
) -> np.ndarray:
    arr = np.asarray(X, dtype=dtype)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(dtype, copy=False)


class RawTransform:
    name = RAW_TRANSFORM

    def fit(self, X_fit: np.ndarray) -> "RawTransform":
        self.n_fit_ = int(np.asarray(X_fit).shape[0])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return l2_normalize_rows(X)

    @property
    def memory_kb(self) -> float:
        return 0.0


class CenteredTransform:
    name = CENTERED_TRANSFORM

    def fit(self, X_fit: np.ndarray) -> "CenteredTransform":
        X = np.asarray(X_fit, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("CenteredTransform needs at least two fit vectors")
        self.mu_ = X.mean(axis=0).astype(np.float32)
        self.n_fit_ = int(X.shape[0])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mu_"):
            raise RuntimeError("Transform must be fitted before calling transform")
        arr = np.asarray(X, dtype=np.float32)
        return l2_normalize_rows(arr - self.mu_)

    @property
    def memory_kb(self) -> float:
        if not hasattr(self, "mu_"):
            return 0.0
        return float(self.mu_.nbytes / 1024.0)


def fit_zca_basis(X_fit: np.ndarray) -> dict[str, Any]:
    X = np.asarray(X_fit, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("ZCA fitting needs at least two fit vectors")
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / float(X.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    return {
        "mu": mu.astype(np.float32),
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "n_fit": int(X.shape[0]),
    }


def zca_whitening_matrix(
    eigvals: np.ndarray, eigvecs: np.ndarray, eps: float
) -> np.ndarray:
    if eps <= 0:
        raise ValueError("eps must be positive")
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + float(eps))
    W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return W.astype(np.float32)


class ZCATransform:
    def __init__(self, eps: float, name: str | None = None) -> None:
        self.eps = float(eps)
        self.name = name or f"ZCA_{self.eps:g}"
        self._fitted = False

    def fit(
        self, X_fit: np.ndarray | None = None, basis: dict[str, Any] | None = None
    ) -> "ZCATransform":
        if basis is None:
            if X_fit is None:
                raise ValueError("Either X_fit or basis must be provided")
            basis = fit_zca_basis(X_fit)
        self.mu_ = basis["mu"].astype(np.float32, copy=True)
        self.W_ = zca_whitening_matrix(basis["eigvals"], basis["eigvecs"], self.eps)
        self.n_fit_ = int(basis["n_fit"])
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Transform must be fitted before calling transform")
        arr = np.asarray(X, dtype=np.float32)
        centered = arr - self.mu_
        whitened = (centered @ self.W_).astype(np.float32, copy=False)
        return l2_normalize_rows(whitened)

    @property
    def memory_kb(self) -> float:
        if not self._fitted:
            return 0.0
        return float((self.W_.nbytes + self.mu_.nbytes) / 1024.0)


def build_transforms(
    X_fit: np.ndarray, names: tuple[str, ...] | list[str] = TRANSFORMS
) -> dict[str, Any]:
    transforms: dict[str, Any] = {}
    basis: dict[str, Any] | None = None
    for name in names:
        if name == RAW_TRANSFORM:
            transforms[name] = RawTransform().fit(X_fit)
        elif name == CENTERED_TRANSFORM:
            transforms[name] = CenteredTransform().fit(X_fit)
        elif name in ZCA_EPSILONS:
            if basis is None:
                basis = fit_zca_basis(X_fit)
            transforms[name] = ZCATransform(ZCA_EPSILONS[name], name=name).fit(basis=basis)
        else:
            raise ValueError(f"Unknown transform: {name}")
    return transforms


def measure_transform_latency_ms(
    transform: Any,
    queries: np.ndarray,
    passes: int = TRANSFORM_LATENCY_PASSES,
    warmup: bool = True,
) -> float:
    Q = np.asarray(queries)
    if Q.ndim != 2 or Q.shape[0] == 0:
        raise ValueError("queries must be a non-empty 2-D array")
    if warmup:
        for i in range(Q.shape[0]):
            transform.transform(Q[i : i + 1])
    timings_ms: list[float] = []
    for _ in range(passes):
        start = time.perf_counter()
        for i in range(Q.shape[0]):
            transform.transform(Q[i : i + 1])
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms / Q.shape[0])
    return float(np.mean(timings_ms))
