from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import logging
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .evaluation import (
    ann_recall_at_k,
    bootstrap_mean_ci,
    evaluate_rankings,
    paired_bootstrap_delta,
)
from .geometry import geometry_diagnostics
from .indexing import (
    build_index,
    configure_faiss,
    index_memory_kb,
    measure_query_latency_ms,
    search_index,
)
from .transforms import build_transforms, measure_transform_latency_ms

LOGGER = logging.getLogger("anisotropy_audit")


def log(message: str) -> None:
    print(message, flush=True)
    LOGGER.info(message)


@dataclass
class DatasetData:
    name: str
    doc_ids: list[str]
    query_ids: list[str]
    qrels: dict[str, set[int]]
    doc_texts: list[str] | None
    query_texts: list[str] | None
    corpus_size: int
    original_corpus_size: int
    synthetic: bool = False


def _stable_seed(*parts: str) -> int:
    digest = zlib.crc32("|".join(parts).encode("utf-8")) & 0xFFFFFFFF
    return int((config.SEED + digest) % (2**32))


def set_global_seeds(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    configure_faiss(seed=seed)


def make_fit_split(
    n_docs: int, seed: int = config.FIT_SPLIT_SEED
) -> tuple[np.ndarray, np.ndarray]:
    if n_docs < 2:
        raise ValueError("At least two documents are required for a 50/50 split")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_docs)
    n_fit = n_docs // 2
    fit_idx = np.sort(permutation[:n_fit])
    eval_idx = np.sort(permutation[n_fit:])
    return fit_idx.astype(np.int64), eval_idx.astype(np.int64)


def _beir_files_complete(dataset_dir: Path) -> bool:
    required = (
        dataset_dir / "corpus.jsonl",
        dataset_dir / "queries.jsonl",
        dataset_dir / "qrels" / "test.tsv",
    )
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def _download_beir_archive(
    dataset_name: str, data_root: Path, url: str, timeout_s: float = 60.0
) -> None:
    zip_path = data_root / f"{dataset_name}.zip"
    part_path = data_root / f"{dataset_name}.zip.part"
    request = urllib.request.Request(
        url, headers={"User-Agent": "anisotropy-ann-audit/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response, open(
        part_path, "wb"
    ) as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if part_path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded empty BEIR archive for {dataset_name}")
    part_path.replace(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_root)


def load_beir_with_retry(
    dataset_name: str,
    cache_dir: Path,
    retries: int = config.BEIR_DOWNLOAD_RETRIES,
    delay_s: float = config.BEIR_RETRY_DELAY_S,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from beir.datasets.data_loader import GenericDataLoader

    data_root = Path(cache_dir) / "beir"
    data_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = data_root / dataset_name
    zip_path = data_root / f"{dataset_name}.zip"
    part_path = data_root / f"{dataset_name}.zip.part"
    url = f"{config.BEIR_BASE_URL}/{dataset_name}.zip"
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            if not _beir_files_complete(dataset_dir):
                for path in (dataset_dir, zip_path, part_path):
                    if path.is_dir():
                        shutil.rmtree(path)
                    elif path.exists():
                        path.unlink()
                log(f"[{dataset_name}] downloading BEIR archive (attempt {attempt}/{retries})")
                _download_beir_archive(dataset_name, data_root, url)
                if not _beir_files_complete(dataset_dir):
                    raise RuntimeError(
                        f"BEIR archive extracted incompletely into {dataset_dir}"
                    )
            loader = GenericDataLoader(data_folder=str(dataset_dir))
            corpus, queries, qrels = loader.load(split="test")
            if not corpus or not queries or not qrels:
                raise RuntimeError(f"BEIR loader returned empty data for {dataset_name}")
            log(
                f"[{dataset_name}] loaded BEIR: {len(corpus)} docs, "
                f"{len(queries)} queries, {len(qrels)} qrels"
            )
            return corpus, queries, qrels
        except Exception as exc:
            last_error = exc
            LOGGER.warning(
                "BEIR load for %s failed on attempt %d/%d: %s",
                dataset_name,
                attempt,
                retries,
                exc,
            )
            if attempt < retries:
                if not _beir_files_complete(dataset_dir):
                    for path in (dataset_dir, zip_path, part_path):
                        if path.is_dir():
                            shutil.rmtree(path, ignore_errors=True)
                        elif path.exists():
                            path.unlink()
                time.sleep(delay_s)
    raise RuntimeError(
        f"Failed to load BEIR dataset '{dataset_name}' after {retries} attempts"
    ) from last_error


def _doc_text(entry: dict[str, Any]) -> str:
    title = str(entry.get("title", "") or "").strip()
    text = str(entry.get("text", "") or "").strip()
    if title and text:
        return f"{title} {text}"
    return title or text


def prepare_beir_dataset(dataset_name: str, cache_dir: Path) -> DatasetData:
    cfg = config.DATASET_BY_NAME[dataset_name]
    corpus, queries, qrels = load_beir_with_retry(dataset_name, cache_dir)
    original_corpus_size = len(corpus)
    all_doc_ids = sorted(corpus.keys())

    if cfg.subsample_docs is not None and len(all_doc_ids) > cfg.subsample_docs:
        positive_ids = {
            doc_id
            for rel_map in qrels.values()
            for doc_id, score in rel_map.items()
            if score > 0 and doc_id in corpus
        }
        if len(positive_ids) > cfg.subsample_docs:
            raise ValueError(
                f"Positive qrels documents ({len(positive_ids)}) exceed "
                f"subsample size ({cfg.subsample_docs}) for {dataset_name}"
            )
        remaining = [doc_id for doc_id in all_doc_ids if doc_id not in positive_ids]
        n_fill = cfg.subsample_docs - len(positive_ids)
        rng = np.random.default_rng(config.SEED)
        fill_positions = rng.choice(len(remaining), size=n_fill, replace=False)
        selected = sorted(positive_ids | {remaining[i] for i in fill_positions})
        log(
            f"[{dataset_name}] deterministic subsample: {len(selected)} docs "
            f"(original {original_corpus_size}, positive qrels docs {len(positive_ids)})"
        )
    else:
        selected = all_doc_ids

    doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(selected)}
    query_ids: list[str] = []
    query_qrels: dict[str, set[int]] = {}
    for qid in sorted(queries.keys()):
        rel_map = qrels.get(qid, {})
        rel_indices = {
            doc_id_to_idx[doc_id]
            for doc_id, score in rel_map.items()
            if score > 0 and doc_id in doc_id_to_idx
        }
        if not rel_indices:
            continue
        query_ids.append(qid)
        query_qrels[qid] = rel_indices

    doc_texts = [_doc_text(corpus[doc_id]) for doc_id in selected]
    query_texts = [str(queries[qid]) for qid in query_ids]
    return DatasetData(
        name=dataset_name,
        doc_ids=selected,
        query_ids=query_ids,
        qrels=query_qrels,
        doc_texts=doc_texts,
        query_texts=query_texts,
        corpus_size=len(selected),
        original_corpus_size=original_corpus_size,
        synthetic=False,
    )


def prepare_smoke_dataset(dataset_name: str) -> DatasetData:
    n_docs = config.SMOKE_CORPUS_SIZE
    n_queries = config.SMOKE_NUM_QUERIES
    rng = np.random.default_rng(_stable_seed("smoke-qrels", dataset_name))
    doc_ids = [f"{dataset_name}-doc-{i}" for i in range(n_docs)]
    query_ids = [f"{dataset_name}-q-{i}" for i in range(n_queries)]
    qrels: dict[str, set[int]] = {}
    for qid in query_ids:
        n_rel = int(rng.integers(1, 4))
        rel = rng.choice(n_docs, size=n_rel, replace=False)
        qrels[qid] = {int(i) for i in rel}
    return DatasetData(
        name=dataset_name,
        doc_ids=doc_ids,
        query_ids=query_ids,
        qrels=qrels,
        doc_texts=None,
        query_texts=None,
        corpus_size=n_docs,
        original_corpus_size=n_docs,
        synthetic=True,
    )


def generate_smoke_embeddings(
    model_short: str, data: DatasetData, dim: int = config.EMBEDDING_DIM
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(_stable_seed("smoke-emb", model_short, data.name))
    scales = 1.0 / np.sqrt(np.arange(1, dim + 1, dtype=np.float64))
    mean_direction = rng.normal(size=dim)
    mean_direction /= np.linalg.norm(mean_direction)
    doc_emb = rng.normal(size=(data.corpus_size, dim)) * scales[None, :]
    doc_emb = doc_emb + 2.0 * mean_direction[None, :]
    query_emb = np.empty((len(data.query_ids), dim), dtype=np.float64)
    for row_idx, qid in enumerate(data.query_ids):
        positives = sorted(data.qrels[qid])
        query_emb[row_idx] = doc_emb[positives].mean(axis=0) + rng.normal(
            size=dim
        ) * 0.35
    return doc_emb.astype(np.float32), query_emb.astype(np.float32)


def _ids_hash(ids: list[str]) -> str:
    digest = hashlib.sha256()
    for item in ids:
        digest.update(item.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _cache_paths(cache_dir: Path, model_short: str, dataset_name: str) -> tuple[Path, Path, Path]:
    base = Path(cache_dir) / "embeddings" / model_short
    return (
        base / f"{dataset_name}_docs.npy",
        base / f"{dataset_name}_queries.npy",
        base / f"{dataset_name}_meta.json",
    )


def _load_cached_embeddings(
    data: DatasetData, model_cfg: config.ModelConfig, cache_dir: Path
) -> tuple[np.ndarray, np.ndarray] | None:
    import json

    docs_path, queries_path, meta_path = _cache_paths(
        cache_dir, model_cfg.short_name, data.name
    )
    if not (docs_path.is_file() and queries_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = {
            "model": model_cfg.name,
            "dataset": data.name,
            "corpus_size": data.corpus_size,
            "num_queries": len(data.query_ids),
            "corpus_hash": _ids_hash(data.doc_ids),
            "queries_hash": _ids_hash(data.query_ids),
            "dim": config.EMBEDDING_DIM,
        }
        if any(meta.get(key) != value for key, value in expected.items()):
            return None
        doc_emb = np.load(docs_path, allow_pickle=False).astype(np.float32, copy=False)
        query_emb = np.load(queries_path, allow_pickle=False).astype(np.float32, copy=False)
        if doc_emb.shape != (data.corpus_size, config.EMBEDDING_DIM):
            return None
        if query_emb.shape != (len(data.query_ids), config.EMBEDDING_DIM):
            return None
        return doc_emb, query_emb
    except Exception:
        return None


def _get_encoder(model_cfg: config.ModelConfig, models_cache: dict[str, Any]) -> Any:
    if model_cfg.short_name not in models_cache:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"Loading encoder {model_cfg.name} on {device}")
        models_cache[model_cfg.short_name] = SentenceTransformer(
            model_cfg.name, device=device
        )
    return models_cache[model_cfg.short_name]


def get_embeddings(
    data: DatasetData,
    model_cfg: config.ModelConfig,
    cache_dir: Path,
    models_cache: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if data.synthetic:
        return generate_smoke_embeddings(model_cfg.short_name, data)
    cached = _load_cached_embeddings(data, model_cfg, cache_dir)
    if cached is not None:
        log(f"[{data.name}/{model_cfg.short_name}] loaded cached embeddings")
        return cached
    import json

    encoder = _get_encoder(model_cfg, models_cache)
    assert data.doc_texts is not None and data.query_texts is not None
    doc_inputs = [f"{model_cfg.doc_prefix}{text}" for text in data.doc_texts]
    query_inputs = [f"{model_cfg.query_prefix}{text}" for text in data.query_texts]
    log(
        f"[{data.name}/{model_cfg.short_name}] encoding {len(doc_inputs)} docs "
        f"and {len(query_inputs)} queries"
    )
    doc_emb = encoder.encode(
        doc_inputs,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)
    query_emb = encoder.encode(
        query_inputs,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)
    if doc_emb.shape[1] != config.EMBEDDING_DIM or query_emb.shape[1] != config.EMBEDDING_DIM:
        raise ValueError(
            f"Unexpected embedding dimension for {model_cfg.name}: "
            f"{doc_emb.shape[1]} / {query_emb.shape[1]}"
        )
    docs_path, queries_path, meta_path = _cache_paths(
        cache_dir, model_cfg.short_name, data.name
    )
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(docs_path, doc_emb)
    np.save(queries_path, query_emb)
    meta = {
        "model": model_cfg.name,
        "dataset": data.name,
        "corpus_size": data.corpus_size,
        "num_queries": len(data.query_ids),
        "corpus_hash": _ids_hash(data.doc_ids),
        "queries_hash": _ids_hash(data.query_ids),
        "dim": int(doc_emb.shape[1]),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return doc_emb, query_emb


def write_requirements_lock(path: Path) -> None:
    text: str | None = None
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            text = proc.stdout
    except Exception:
        text = None
    if text is None:
        lines = sorted(
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
            if dist.metadata.get("Name")
        )
        text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    log(f"Wrote environment snapshot: {path}")


def _assert_scifact_baseline(model_short: str, value: float) -> None:
    low, high = config.SCIFACT_NDCG_BOUNDS
    if not (low <= value <= high):
        raise AssertionError(
            f"Sanity check failed: scifact Raw FlatIP nDCG@10={value:.4f} "
            f"for {model_short} is outside [{low}, {high}]"
        )
    log(
        f"Sanity check passed: scifact Raw FlatIP nDCG@10={value:.4f} "
        f"for {model_short} in [{low}, {high}]"
    )


IN_DOMAIN_COLUMNS = [
    "Model",
    "Dataset",
    "CorpusSize",
    "OriginalCorpusSize",
    "FitSplitSize",
    "EvalOnlySplitSize",
    "NumQueries",
    "Transform",
    "Index",
    "nDCG@10",
    "Recall@10",
    "ANN_Recall@10",
    "BuildTime_ms",
    "QueryLatency_ms",
    "TransformLatency_ms",
    "Memory_KB",
    "TransformMemory_KB",
]

GEOMETRY_COLUMNS = [
    "Model",
    "Dataset",
    "CorpusSize",
    "MeanCosine",
    "MeanCosine_Centered",
    "EffectiveRank",
    "ConditionNumber",
    "SigmaMax",
    "SigmaMin",
]

SPECTRUM_COLUMNS = ["Model", "Dataset", "Rank", "Sigma", "SigmaNorm"]

BOOTSTRAP_COLUMNS = [
    "Model",
    "Dataset",
    "Index",
    "Transform",
    "MeanDelta_nDCG10",
    "CI95_Low",
    "CI95_High",
    "p_value",
    "BootstrapB",
]

OOD_COLUMNS = [
    "Model",
    "SourceDataset",
    "TargetDataset",
    "CorpusSize",
    "Transform",
    "Index",
    "nDCG_InDomain",
    "nDCG_OOD",
    "CI95_Low_InDomain",
    "CI95_High_InDomain",
    "CI95_Low_OOD",
    "CI95_High_OOD",
    "Delta_OOD_vs_InDomain",
    "Delta_InDomain_vs_Raw",
    "Delta_OOD_vs_Raw",
]


def _run_ood(
    models: tuple[config.ModelConfig, ...],
    data_by_name: dict[str, DatasetData],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    raw_embeddings: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    source_transforms: dict[str, dict[str, Any]],
    per_query: dict[tuple[str, str, str, str], np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_cfg in models:
        model_short = model_cfg.short_name
        model_source_transforms = source_transforms[model_short]
        for target_name in config.OOD_TARGETS:
            data = data_by_name[target_name]
            doc_emb, query_emb = raw_embeddings[(model_short, target_name)]
            fit_idx, _ = splits[target_name]
            relevant_sets = [data.qrels[qid] for qid in data.query_ids]

            raw_means: dict[str, float] = {}
            for index_type in config.OOD_ADDITIONAL_INDEX_TYPES:
                raw_scores = per_query[(model_short, target_name, config.RAW_TRANSFORM, index_type)]
                raw_ci = bootstrap_mean_ci(raw_scores)
                raw_mean = raw_ci["mean"]
                raw_means[index_type] = raw_mean
                rows.append(
                    {
                        "Model": model_short,
                        "SourceDataset": config.OOD_SOURCE,
                        "TargetDataset": target_name,
                        "CorpusSize": data.corpus_size,
                        "Transform": config.RAW_TRANSFORM,
                        "Index": index_type,
                        "nDCG_InDomain": raw_mean,
                        "nDCG_OOD": raw_mean,
                        "CI95_Low_InDomain": raw_ci["ci_low"],
                        "CI95_High_InDomain": raw_ci["ci_high"],
                        "CI95_Low_OOD": raw_ci["ci_low"],
                        "CI95_High_OOD": raw_ci["ci_high"],
                        "Delta_OOD_vs_InDomain": 0.0,
                        "Delta_InDomain_vs_Raw": 0.0,
                        "Delta_OOD_vs_Raw": 0.0,
                    }
                )

            for transform_name in config.NON_RAW_TRANSFORMS:
                source_transform = model_source_transforms[transform_name]
                docs_t = np.ascontiguousarray(
                    source_transform.transform(doc_emb), dtype=np.float32
                )
                queries_t = np.ascontiguousarray(
                    source_transform.transform(query_emb), dtype=np.float32
                )
                for index_type in config.OOD_ADDITIONAL_INDEX_TYPES:
                    in_scores = per_query[
                        (model_short, target_name, transform_name, index_type)
                    ]
                    in_ci = bootstrap_mean_ci(in_scores)
                    train_emb = docs_t[fit_idx] if index_type == "IVFPQ" else None
                    index_obj, _ = build_index(index_type, docs_t, train_embeddings=train_emb)
                    _, ids = search_index(index_obj, queries_t, k=config.TOP_K)
                    ood_metrics = evaluate_rankings(
                        ids, relevant_sets, k=config.TOP_K
                    )
                    ood_scores = ood_metrics["per_query_ndcg"]
                    ood_ci = bootstrap_mean_ci(ood_scores)
                    raw_mean = raw_means[index_type]
                    rows.append(
                        {
                            "Model": model_short,
                            "SourceDataset": config.OOD_SOURCE,
                            "TargetDataset": target_name,
                            "CorpusSize": data.corpus_size,
                            "Transform": transform_name,
                            "Index": index_type,
                            "nDCG_InDomain": in_ci["mean"],
                            "nDCG_OOD": ood_ci["mean"],
                            "CI95_Low_InDomain": in_ci["ci_low"],
                            "CI95_High_InDomain": in_ci["ci_high"],
                            "CI95_Low_OOD": ood_ci["ci_low"],
                            "CI95_High_OOD": ood_ci["ci_high"],
                            "Delta_OOD_vs_InDomain": float(ood_ci["mean"] - in_ci["mean"]),
                            "Delta_InDomain_vs_Raw": float(in_ci["mean"] - raw_mean),
                            "Delta_OOD_vs_Raw": float(ood_ci["mean"] - raw_mean),
                        }
                    )
                    del index_obj
    return rows


def validate_outputs(results_dir: Path, smoke: bool) -> None:
    required = (
        "geometry_stats.csv",
        "in_domain_main.csv",
        "ood_transfer.csv",
        "bootstrap_ci.csv",
    )
    for name in required:
        path = results_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Required output is missing or empty: {path}")
    csv_files = sorted(results_dir.glob("*.csv"))
    if not csv_files:
        raise AssertionError(f"No CSV files found in {results_dir}")
    for csv_path in csv_files:
        frame = pd.read_csv(csv_path)
        if frame.empty:
            raise AssertionError(f"CSV is empty: {csv_path}")
        if frame.isna().any().any():
            raise AssertionError(f"CSV contains NaN/empty cells: {csv_path}")
        numeric_cols = frame.select_dtypes(include=[np.number]).columns
        for column in numeric_cols:
            values = frame[column].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise AssertionError(f"CSV contains non-finite values: {csv_path}:{column}")
        object_cols = frame.select_dtypes(exclude=[np.number]).columns
        for column in object_cols:
            text = frame[column].astype(str)
            if (text.str.strip() == "").any():
                raise AssertionError(f"CSV contains empty cells: {csv_path}:{column}")

    main = pd.read_csv(results_dir / "in_domain_main.csv")
    flat = main[main["Index"] == "FlatIP"]
    if flat.empty:
        raise AssertionError("No FlatIP rows found in in_domain_main.csv")
    if not np.allclose(
        flat["ANN_Recall@10"].to_numpy(dtype=np.float64), 1.0, rtol=0.0, atol=1e-12
    ):
        raise AssertionError("ANN_Recall@10 must be exactly 1.0 for all FlatIP rows")

    if not smoke:
        for model_short in config.SCIFACT_BOUND_MODELS:
            subset = main[
                (main["Dataset"] == config.OOD_SOURCE)
                & (main["Model"] == model_short)
                & (main["Transform"] == config.RAW_TRANSFORM)
                & (main["Index"] == "FlatIP")
            ]
            if len(subset) != 1:
                raise AssertionError(
                    f"Expected exactly one scifact Raw FlatIP row for {model_short}, "
                    f"got {len(subset)}"
                )
            _assert_scifact_baseline(model_short, float(subset["nDCG@10"].iloc[0]))


def print_summary(results_dir: Path) -> None:
    main = pd.read_csv(results_dir / "in_domain_main.csv")
    boot = pd.read_csv(results_dir / "bootstrap_ci.csv")
    ood = pd.read_csv(results_dir / "ood_transfer.csv")

    print("\n=== Scifact Raw FlatIP nDCG@10 ===", flush=True)
    scifact_raw = main[
        (main["Dataset"] == config.OOD_SOURCE)
        & (main["Transform"] == config.RAW_TRANSFORM)
        & (main["Index"] == "FlatIP")
    ]
    print(
        scifact_raw[["Model", "nDCG@10", "Recall@10"]].to_string(index=False),
        flush=True,
    )

    print("\n=== Mean nDCG@10 by Index/Transform (all models & datasets) ===", flush=True)
    pivot = (
        main.groupby(["Index", "Transform"])["nDCG@10"]
        .mean()
        .unstack("Transform")
        .reindex(columns=list(config.TRANSFORMS))
    )
    print(pivot.round(4).to_string(), flush=True)

    print("\n=== Bootstrap vs Raw: mean Delta nDCG@10 and share p<0.05 ===", flush=True)
    boot_summary = (
        boot.groupby(["Index", "Transform"])
        .agg(
            mean_delta=("MeanDelta_nDCG10", "mean"),
            sig_share=("p_value", lambda s: float((s < 0.05).mean())),
            n=("p_value", "size"),
        )
        .reset_index()
    )
    print(boot_summary.round(4).to_string(index=False), flush=True)

    print("\n=== OOD deltas for ZCA_1e-5 ===", flush=True)
    ood_view = ood[
        (ood["Transform"] == "ZCA_1e-5")
        & (ood["Index"].isin(config.OOD_ADDITIONAL_INDEX_TYPES))
    ]
    if not ood_view.empty:
        ood_summary = (
            ood_view.groupby(["Index", "TargetDataset"])[
                ["Delta_OOD_vs_InDomain", "Delta_InDomain_vs_Raw", "Delta_OOD_vs_Raw"]
            ]
            .mean()
            .round(4)
        )
        print(ood_summary.to_string(), flush=True)

    print(f"\nTotal in-domain rows: {len(main)}", flush=True)
    print(f"Total bootstrap rows: {len(boot)}", flush=True)
    print(f"Total OOD rows: {len(ood)}", flush=True)


def run_experiment(args: argparse.Namespace) -> None:
    smoke = bool(args.smoke)
    if args.artifacts_dir:
        artifacts_dir = Path(args.artifacts_dir).resolve()
    else:
        artifacts_dir = (
            (config.ROOT_DIR / "artifacts" / "smoke") if smoke else config.DEFAULT_ARTIFACTS_DIR
        )
    results_dir = artifacts_dir / "results"
    figures_dir = artifacts_dir / "figures"
    cache_dir = artifacts_dir / "cache"
    for directory in (results_dir, figures_dir, cache_dir):
        directory.mkdir(parents=True, exist_ok=True)

    configure_faiss()
    set_global_seeds(config.SEED)
    log(
        f"Starting {'SMOKE' if smoke else 'FULL'} experiment | seed={config.SEED} | "
        f"artifacts={artifacts_dir}"
    )
    write_requirements_lock(artifacts_dir / "requirements_lock.txt")

    models = config.SMOKE_MODELS if smoke else config.MODELS
    geometry_rows: list[dict[str, Any]] = []
    spectrum_rows: list[dict[str, Any]] = []
    main_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    per_query: dict[tuple[str, str, str, str], np.ndarray] = {}
    raw_embeddings: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    source_transforms: dict[str, dict[str, Any]] = {}
    data_by_name: dict[str, DatasetData] = {}
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    models_cache: dict[str, Any] = {}

    for dataset_name in config.DATASET_ORDER:
        log(f"=== Dataset: {dataset_name} ===")
        data = (
            prepare_smoke_dataset(dataset_name)
            if smoke
            else prepare_beir_dataset(dataset_name, cache_dir)
        )
        data_by_name[dataset_name] = data
        fit_idx, eval_idx = make_fit_split(data.corpus_size, config.FIT_SPLIT_SEED)
        splits[dataset_name] = (fit_idx, eval_idx)
        relevant_sets = [data.qrels[qid] for qid in data.query_ids]
        log(
            f"[{dataset_name}] corpus={data.corpus_size} "
            f"(original={data.original_corpus_size}), fit_split={len(fit_idx)}, "
            f"eval_only_split={len(eval_idx)}, queries={len(data.query_ids)}"
        )

        for model_cfg in models:
            model_short = model_cfg.short_name
            doc_emb, query_emb = get_embeddings(
                data, model_cfg, cache_dir, models_cache
            )
            if doc_emb.shape[0] != data.corpus_size:
                raise ValueError(
                    f"Embedding/doc count mismatch for {dataset_name}/{model_short}"
                )
            if query_emb.shape[0] != len(data.query_ids):
                raise ValueError(
                    f"Embedding/query count mismatch for {dataset_name}/{model_short}"
                )
            raw_embeddings[(model_short, dataset_name)] = (doc_emb, query_emb)

            geom_summary, sigma_norm = geometry_diagnostics(doc_emb)
            geometry_rows.append(
                {
                    "Model": model_short,
                    "Dataset": dataset_name,
                    "CorpusSize": data.corpus_size,
                    "MeanCosine": geom_summary["MeanCosine"],
                    "MeanCosine_Centered": geom_summary["MeanCosine_Centered"],
                    "EffectiveRank": geom_summary["EffectiveRank"],
                    "ConditionNumber": geom_summary["ConditionNumber"],
                    "SigmaMax": geom_summary["SigmaMax"],
                    "SigmaMin": geom_summary["SigmaMin"],
                }
            )
            sigma = sigma_norm * geom_summary["SigmaMax"]
            for rank_idx, (sigma_value, norm_value) in enumerate(
                zip(sigma, sigma_norm), start=1
            ):
                spectrum_rows.append(
                    {
                        "Model": model_short,
                        "Dataset": dataset_name,
                        "Rank": rank_idx,
                        "Sigma": float(sigma_value),
                        "SigmaNorm": float(norm_value),
                    }
                )

            X_fit = doc_emb[fit_idx]
            transforms = build_transforms(X_fit, config.TRANSFORMS)
            if dataset_name == config.OOD_SOURCE:
                source_transforms[model_short] = {
                    name: transform
                    for name, transform in transforms.items()
                    if name != config.RAW_TRANSFORM
                }

            log(
                f"[{dataset_name}/{model_short}] running {len(config.TRANSFORMS)} "
                f"transforms x {len(config.INDEX_TYPES)} indexes"
            )
            for transform_name in config.TRANSFORMS:
                transform_obj = transforms[transform_name]
                docs_t = np.ascontiguousarray(
                    transform_obj.transform(doc_emb), dtype=np.float32
                )
                queries_t = np.ascontiguousarray(
                    transform_obj.transform(query_emb), dtype=np.float32
                )
                transform_latency_ms = measure_transform_latency_ms(
                    transform_obj, query_emb
                )
                transform_memory_kb = float(transform_obj.memory_kb)
                flat_reference_ids: np.ndarray | None = None

                for index_type in config.INDEX_TYPES:
                    train_emb = docs_t[fit_idx] if index_type == "IVFPQ" else None
                    index_obj, build_ms = build_index(
                        index_type, docs_t, train_embeddings=train_emb
                    )
                    query_latency_ms = measure_query_latency_ms(index_obj, queries_t)
                    _, ids = search_index(index_obj, queries_t, k=config.TOP_K)
                    metrics = evaluate_rankings(
                        ids, relevant_sets, k=config.TOP_K
                    )
                    if index_type == "FlatIP":
                        flat_reference_ids = ids.copy()
                        ann_recall = 1.0
                    else:
                        if flat_reference_ids is None:
                            raise RuntimeError("FlatIP reference must be computed first")
                        ann_recall = ann_recall_at_k(
                            flat_reference_ids, ids, k=config.TOP_K
                        )
                    memory_kb = index_memory_kb(index_obj)
                    main_rows.append(
                        {
                            "Model": model_short,
                            "Dataset": dataset_name,
                            "CorpusSize": data.corpus_size,
                            "OriginalCorpusSize": data.original_corpus_size,
                            "FitSplitSize": int(len(fit_idx)),
                            "EvalOnlySplitSize": int(len(eval_idx)),
                            "NumQueries": int(len(data.query_ids)),
                            "Transform": transform_name,
                            "Index": index_type,
                            "nDCG@10": float(metrics["ndcg"]),
                            "Recall@10": float(metrics["recall"]),
                            "ANN_Recall@10": float(ann_recall),
                            "BuildTime_ms": float(build_ms),
                            "QueryLatency_ms": float(query_latency_ms),
                            "TransformLatency_ms": float(transform_latency_ms),
                            "Memory_KB": float(memory_kb),
                            "TransformMemory_KB": transform_memory_kb,
                        }
                    )
                    per_query[
                        (model_short, dataset_name, transform_name, index_type)
                    ] = metrics["per_query_ndcg"]
                    if (
                        not smoke
                        and dataset_name == config.OOD_SOURCE
                        and transform_name == config.RAW_TRANSFORM
                        and index_type == "FlatIP"
                        and model_short in config.SCIFACT_BOUND_MODELS
                    ):
                        _assert_scifact_baseline(model_short, float(metrics["ndcg"]))
                    del index_obj

    for model_cfg in models:
        model_short = model_cfg.short_name
        for dataset_name in config.DATASET_ORDER:
            for index_type in config.BOOTSTRAP_INDEX_TYPES:
                raw_scores = per_query[
                    (model_short, dataset_name, config.RAW_TRANSFORM, index_type)
                ]
                for transform_name in config.NON_RAW_TRANSFORMS:
                    candidate_scores = per_query[
                        (model_short, dataset_name, transform_name, index_type)
                    ]
                    boot = paired_bootstrap_delta(candidate_scores, raw_scores)
                    bootstrap_rows.append(
                        {
                            "Model": model_short,
                            "Dataset": dataset_name,
                            "Index": index_type,
                            "Transform": transform_name,
                            "MeanDelta_nDCG10": boot["mean_delta"],
                            "CI95_Low": boot["ci_low"],
                            "CI95_High": boot["ci_high"],
                            "p_value": boot["p_value"],
                            "BootstrapB": boot["bootstrap_b"],
                        }
                    )

    log("Running OOD transfer experiment")
    ood_rows = _run_ood(
        models=models,
        data_by_name=data_by_name,
        splits=splits,
        raw_embeddings=raw_embeddings,
        source_transforms=source_transforms,
        per_query=per_query,
    )

    pd.DataFrame(geometry_rows, columns=GEOMETRY_COLUMNS).to_csv(
        results_dir / "geometry_stats.csv", index=False
    )
    pd.DataFrame(spectrum_rows, columns=SPECTRUM_COLUMNS).to_csv(
        results_dir / "singular_spectra.csv", index=False
    )
    pd.DataFrame(main_rows, columns=IN_DOMAIN_COLUMNS).to_csv(
        results_dir / "in_domain_main.csv", index=False
    )
    pd.DataFrame(bootstrap_rows, columns=BOOTSTRAP_COLUMNS).to_csv(
        results_dir / "bootstrap_ci.csv", index=False
    )
    pd.DataFrame(ood_rows, columns=OOD_COLUMNS).to_csv(
        results_dir / "ood_transfer.csv", index=False
    )
    log(f"Saved CSV results to {results_dir}")

    validate_outputs(results_dir, smoke=smoke)
    log("All output sanity checks passed")
    print_summary(results_dir)
    log("Experiment finished successfully")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    parser = argparse.ArgumentParser(description="Anisotropy, quantization and OOD audit")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run the full pipeline on deterministic synthetic data",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Directory for results/figures/cache (default: artifacts or artifacts/smoke)",
    )
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
