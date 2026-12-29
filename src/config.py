from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SEED = 42
EMBEDDING_DIM = 384
TOP_K = 10
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = SEED
BOOTSTRAP_CI = 0.95

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "artifacts"

FIT_SPLIT_FRACTION = 0.5
MEAN_COSINE_PAIRS = 10000

FAISS_THREADS = 4
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 64
HNSW_EF_SEARCH = 32
IVFPQ_NLIST = 64
IVFPQ_M = 16
IVFPQ_NBITS = 8
IVFPQ_NPROBE = 8
QUERY_LATENCY_PASSES = 3
TRANSFORM_LATENCY_PASSES = 3

DATASET_ORDER = ("scifact", "nfcorpus", "arguana", "fiqa")
OOD_SOURCE = "scifact"
OOD_TARGETS = ("nfcorpus", "arguana", "fiqa")
SCIFACT_NDCG_BOUNDS = (0.65, 0.76)
SCIFACT_BOUND_MODELS = ("bge-small", "e5-small")
FIT_SPLIT_SEED = SEED


@dataclass(frozen=True)
class ModelConfig:
    name: str
    short_name: str
    query_prefix: str = ""
    doc_prefix: str = ""


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    label: str
    subsample_docs: int | None = None


MODELS: tuple[ModelConfig, ...] = (
    ModelConfig("BAAI/bge-small-en-v1.5", "bge-small"),
    ModelConfig("intfloat/e5-small-v2", "e5-small", "query: ", "passage: "),
    ModelConfig("sentence-transformers/all-MiniLM-L6-v2", "minilm"),
)

SMOKE_MODELS: tuple[ModelConfig, ...] = (
    ModelConfig("synthetic-model-a", "synth-a"),
    ModelConfig("synthetic-model-b", "synth-b"),
    ModelConfig("synthetic-model-c", "synth-c"),
)

DATASETS: tuple[DatasetConfig, ...] = (
    DatasetConfig("scifact", "SciFact"),
    DatasetConfig("nfcorpus", "NFCorpus"),
    DatasetConfig("arguana", "ArguAna"),
    DatasetConfig("fiqa", "FiQA", subsample_docs=15000),
)

DATASET_BY_NAME = {cfg.name: cfg for cfg in DATASETS}

RAW_TRANSFORM = "Raw"
CENTERED_TRANSFORM = "Centered"
ZCA_EPSILONS = {
    "ZCA_1e-1": 1e-1,
    "ZCA_1e-3": 1e-3,
    "ZCA_1e-5": 1e-5,
}
TRANSFORMS = (RAW_TRANSFORM, CENTERED_TRANSFORM, *ZCA_EPSILONS.keys())
ZCA_TRANSFORMS = tuple(ZCA_EPSILONS.keys())
NON_RAW_TRANSFORMS = tuple(t for t in TRANSFORMS if t != RAW_TRANSFORM)

INDEX_TYPES = ("FlatIP", "HNSW", "IVFPQ")
BOOTSTRAP_INDEX_TYPES = ("FlatIP", "IVFPQ")
OOD_ADDITIONAL_INDEX_TYPES = ("FlatIP", "IVFPQ")

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
BEIR_DOWNLOAD_RETRIES = 3
BEIR_RETRY_DELAY_S = 5.0

SMOKE_CORPUS_SIZE = 512
SMOKE_NUM_QUERIES = 32
