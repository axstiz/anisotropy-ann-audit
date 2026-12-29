from __future__ import annotations

import time

import faiss
import numpy as np

from .config import (
    FAISS_THREADS,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
    IVFPQ_M,
    IVFPQ_NBITS,
    IVFPQ_NLIST,
    IVFPQ_NPROBE,
    QUERY_LATENCY_PASSES,
    SEED,
    TOP_K,
)


def configure_faiss(threads: int = FAISS_THREADS, seed: int = SEED) -> None:
    faiss.omp_set_num_threads(int(threads))
    if hasattr(faiss, "cvar") and hasattr(faiss.cvar, "rand_seed"):
        faiss.cvar.rand_seed = int(seed)


def build_index(
    index_type: str,
    corpus_embeddings: np.ndarray,
    train_embeddings: np.ndarray | None = None,
    hnsw_m: int = HNSW_M,
    ef_construction: int = HNSW_EF_CONSTRUCTION,
    ef_search: int = HNSW_EF_SEARCH,
    nlist: int = IVFPQ_NLIST,
    pq_m: int = IVFPQ_M,
    nbits: int = IVFPQ_NBITS,
    nprobe: int = IVFPQ_NPROBE,
    seed: int = SEED,
    threads: int = FAISS_THREADS,
) -> tuple[faiss.Index, float]:
    X = np.ascontiguousarray(corpus_embeddings, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("corpus_embeddings must be 2-D")
    d = int(X.shape[1])
    start = time.perf_counter()
    if index_type == "FlatIP":
        index = faiss.IndexFlatIP(d)
        index.add(X)
    elif index_type == "HNSW":
        index = faiss.IndexHNSWFlat(d, int(hnsw_m), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = int(ef_construction)
        index.hnsw.efSearch = int(ef_search)
        index.hnsw.rng = faiss.RandomGenerator(int(seed))
        faiss.omp_set_num_threads(1)
        try:
            index.add(X)
        finally:
            faiss.omp_set_num_threads(int(threads))
    elif index_type == "IVFPQ":
        if train_embeddings is None:
            raise ValueError("IVFPQ requires train_embeddings (fit_split)")
        X_train = np.ascontiguousarray(train_embeddings, dtype=np.float32)
        if X_train.ndim != 2 or X_train.shape[1] != d:
            raise ValueError("train_embeddings must be 2-D with the same dimension")
        min_train = max(nlist, 1 << nbits)
        if X_train.shape[0] < min_train:
            raise ValueError(
                f"IVFPQ needs at least {min_train} training vectors, got {X_train.shape[0]}"
            )
        if d % pq_m != 0:
            raise ValueError(f"Dimension {d} must be divisible by pq_m={pq_m}")
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(
            quantizer,
            d,
            int(nlist),
            int(pq_m),
            int(nbits),
            faiss.METRIC_INNER_PRODUCT,
        )
        index.nprobe = int(nprobe)
        index.train(X_train)
        index.add(X)
    else:
        raise ValueError(f"Unknown index type: {index_type}")
    build_time_ms = (time.perf_counter() - start) * 1000.0
    return index, float(build_time_ms)


def search_index(
    index: faiss.Index, query_embeddings: np.ndarray, k: int = TOP_K
) -> tuple[np.ndarray, np.ndarray]:
    Q = np.ascontiguousarray(query_embeddings, dtype=np.float32)
    if Q.ndim != 2:
        raise ValueError("query_embeddings must be 2-D")
    distances, ids = index.search(Q, int(k))
    return np.asarray(distances), np.asarray(ids)


def measure_query_latency_ms(
    index: faiss.Index,
    query_embeddings: np.ndarray,
    k: int = TOP_K,
    passes: int = QUERY_LATENCY_PASSES,
    warmup: bool = True,
) -> float:
    Q = np.ascontiguousarray(query_embeddings, dtype=np.float32)
    if Q.ndim != 2 or Q.shape[0] == 0:
        raise ValueError("query_embeddings must be a non-empty 2-D array")
    if warmup:
        index.search(Q, int(k))
    timings_ms: list[float] = []
    for _ in range(passes):
        start = time.perf_counter()
        index.search(Q, int(k))
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms / Q.shape[0])
    return float(np.mean(timings_ms))


def index_memory_kb(index: faiss.Index) -> float:
    serialized = faiss.serialize_index(index)
    return float(len(serialized) / 1024.0)
