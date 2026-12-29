# Anisotropy, Quantization, and OOD Fragility in Vector Search

Reproducibility audit of geometric embedding transformations (mean-centering and
regularized ZCA whitening) across exact (`FlatIP`), graph-based (`HNSW`), and
quantized (`IVFPQ`) FAISS indexes. The pipeline tests three hypotheses:

- **H1:** Whitening improves `IVFPQ` retrieval significantly more than exact `FlatIP`.
- **H2:** A whitening operator fitted on a source domain (`scifact`) degrades on
  unseen domains under weak regularization.
- **H3:** Query-time whitening has negligible latency and memory overhead.

## Repository layout

```text
anisotropy-ann-audit/
├── README.md
├── requirements.txt
├── colab_runner.ipynb
├── src/
│   ├── config.py
│   ├── geometry.py
│   ├── transforms.py
│   ├── indexing.py
│   ├── evaluation.py
│   ├── run_experiment.py
│   └── plot_figures.py
├── tests/test_core.py
└── artifacts/
    ├── results/
    ├── figures/
    └── (cache/, smoke/ are generated and git-ignored)
```

## Execution environment and hardware notes

- Full experiment: Google Colab, NVIDIA T4 16 GB VRAM, ~12 GB RAM, Linux.
  `requirements.txt` uses compatible ranges for shared Colab packages (Torch,
  Transformers, Hugging Face Hub, Datasets, pyarrow) so the preinstalled CUDA
  stack is not downgraded; the exact environment is recorded by
  `run_experiment.py` in `artifacts/requirements_lock.txt`. Wheels are available
  for Python 3.11-3.13 (including current Colab Python 3.13).
- FAISS runs on CPU with `faiss.omp_set_num_threads(4)` for reproducible timing.
- Encoding runs on CUDA when available, otherwise on CPU.
- Local smoke test: AMD Ryzen 5 7430U, CPU-only, Python 3.11 in a temporary `uv`
  virtual environment. Synthetic smoke results are for correctness only.
- `BuildTime_ms`, `QueryLatency_ms`, and `TransformLatency_ms` are host-dependent;
  compare values only within one run on the same machine.
- `SEED = 42` is fixed for `random`, NumPy, PyTorch, and FAISS setup. GPU kernels
  may still introduce minor floating-point non-determinism.
- `artifacts/requirements_lock.txt` is written by `run_experiment.py` from the
  exact environment used for the run (`pip freeze`, with an
  `importlib.metadata` fallback).

## Quick start on Colab

Open `colab_runner.ipynb` in Colab and run its three cells:

1. Clone the repository and install `requirements.txt`.
2. `git pull`, run `python -m src.run_experiment`, then `python -m src.plot_figures`.
3. Zip and download `artifacts/results`, `artifacts/figures`, and
   `artifacts/requirements_lock.txt`.

The repository is private by default. Either make it public or add a Colab secret
named `GITHUB_TOKEN` with repository read access before running cell 1.

Manual equivalent from a checkout:

```bash
pip install -q -r requirements.txt
python -m src.run_experiment
python -m src.plot_figures
```

A full run encodes ~32.5k documents per model (FiQA is subsampled to 15,000),
builds 180 in-domain indexes and 72 OOD indexes, and runs 96 paired bootstrap
comparisons at `B = 2000`. Expect tens of minutes on a Colab T4 plus CPU indexing
time; query latency measurements are CPU-bound.

## Local synthetic smoke test

The smoke test uses synthetic data only; it does not download models, BEIR
datasets, or PyTorch.

```bash
uv venv --python 3.11 /tmp/opencode/smoke-venv
source /tmp/opencode/smoke-venv/bin/activate
uv pip install numpy==2.2.6 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
  seaborn==0.13.2 faiss-cpu==1.11.0 pytest==8.3.4
python -m pytest -q
python -m src.run_experiment --smoke --artifacts-dir artifacts/smoke
python -m src.plot_figures --artifacts-dir artifacts/smoke
```

The smoke run exercises the full pipeline (geometry diagnostics, transforms,
all three FAISS indexes, OOD transfer, bootstrap, CSV validation, and figure
generation) and writes to the git-ignored `artifacts/smoke/`.

On NixOS, `uv`-managed standalone Python cannot launch dynamically linked
executables. Use the nixpkgs interpreter instead and expose `libstdc++`/`zlib`:

```bash
PY311=$(nix build nixpkgs#python311 --no-link --print-out-paths)
uv venv --clear --python "$PY311/bin/python3.11" /tmp/opencode/smoke-venv
# install the smoke packages as above, then prefix test/smoke commands with:
export LD_LIBRARY_PATH="$(nix build nixpkgs#stdenv.cc.cc.lib --no-link --print-out-paths)/lib:$(nix build nixpkgs#zlib --no-link --print-out-paths)/lib:${LD_LIBRARY_PATH:-}"
```

## Protocol

### Data and anti-leakage

- BEIR datasets: `scifact` (5,183 docs), `nfcorpus` (3,633 docs), `arguana`
  (8,674 docs), and `fiqa` (subsampled deterministically to 15,000 docs).
- BEIR archives from the public UKP URL are downloaded with a streaming HTTP
  client with a socket timeout and extracted locally; loading is wrapped in a
  3-attempt retry loop (5 s delay, clean re-download on failure). Datasets are
  loaded with the standard `GenericDataLoader(..., load(split="test"))`.
- For `fiqa`, the 15,000-document subset always includes 100% of positive qrels
  documents present in the corpus; remaining documents are sampled with seed 42.
- Documents are sorted by ID before splitting. Each corpus is split 50/50 into
  `fit_split` and `eval_only_split` by a seeded permutation (`n_fit = N // 2`).
- Mean `mu` and whitening matrix `W` are fitted strictly on raw embeddings of
  `fit_split`.
- `IVFPQ` coarse quantizer and PQ codebooks are trained strictly on transformed
  `fit_split` embeddings, then the full transformed corpus is added to the index.
- The full corpus is indexed and evaluated on all official test queries that
  have at least one positive qrels document in the corpus. Queries with no
  positive document present in the corpus are skipped (5 of 1406 ArguAna test
  queries reference qrels documents absent from the corpus); exact query counts
  are logged and stored in `NumQueries`.
- Positive qrels are binary (`score > 0`).
- Geometry diagnostics are descriptive and use the full corpus, so no fitted
  parameters are involved. `MeanCosine` uses raw L2-normalized embeddings;
  `MeanCosine_Centered` centers by the corpus mean for illustration only.

### Encoding and models

- `BAAI/bge-small-en-v1.5`: no query/document prefixes.
- `intfloat/e5-small-v2`: `"query: "` and `"passage: "` prefixes.
- `sentence-transformers/all-MiniLM-L6-v2`: no prefixes.
- Documents are encoded as `"title text"` (whitespace-trimmed).
- All encoders use `encode(..., normalize_embeddings=False)`; the only L2
  normalization happens at the end of the transforms module.
- Embeddings are cached under `artifacts/cache/embeddings/` and keyed by model,
  dataset, corpus/query sizes, and ID hashes.

### Geometry diagnostics (`src/geometry.py`)

On raw L2-normalized full-corpus embeddings (`float64` for computation):

- `MeanCosine`: mean cosine over 10,000 sampled distinct vector pairs.
- `SingularValues`: full SVD spectrum; saved as normalized `sigma_i / sigma_1`.
- `EffectiveRank`: `exp(-sum p_i ln p_i)`, `p_i = sigma_i^2 / sum_j sigma_j^2`.
- `ConditionNumber`: `sigma_1 / max(sigma_d, 1e-12)`.

### Transformations (`src/transforms.py`)

All transforms end with strict row L2-normalization:

- `Raw`: identity + L2 normalization.
- `Centered`: `(x - mu)` + L2 normalization, `mu` from raw `fit_split`.
- `ZCA_1e-1`, `ZCA_1e-3`, `ZCA_1e-5`: covariance-based ZCA whitening.
  With `Xc = X_fit - mu` and `C = Xc^T Xc / (n - 1) = U diag(lambda) U^T`,
  `W = U diag((lambda + eps)^(-1/2)) U^T`, output `(x - mu) W` + L2
  normalization. Eigenvalues are covariance eigenvalues, not scatter-matrix
  eigenvalues, so the epsilon grid is independent of `N`.
- One eigendecomposition per model/dataset is shared across the three epsilon
  values.

### Indexing and profiling (`src/indexing.py`)

- `FlatIP`: `faiss.IndexFlatIP(d)`.
- `HNSW`: `faiss.IndexHNSWFlat(d, 32, METRIC_INNER_PRODUCT)`,
  `efConstruction=64`, `efSearch=32`, seeded `hnsw.rng`. Graph construction is
  forced to one OpenMP thread because FAISS parallel HNSW insertion is
  non-deterministic; graph search and timing use the configured 4 threads.
  Consequently HNSW `BuildTime_ms` reflects single-thread construction.
- `IVFPQ`: `IndexIVFPQ(IndexFlatIP(d), d, nlist=64, M=16, nbits=8)`,
  `METRIC_INNER_PRODUCT`, `nprobe=8`; trained on transformed `fit_split`.
- `BuildTime_ms`: training + adding vectors, measured once per index.
- `QueryLatency_ms`: one warm-up query pass, then mean over 3 full query passes
  (`passes = 3`) divided by the number of queries.
- `TransformLatency_ms`: per-query transform application `(x - mu) W` + L2
  normalization, timed one vector at a time after one warm-up pass, then
  averaged over 3 passes.
- `Memory_KB`: `len(faiss.serialize_index(index)) / 1024`.
- `TransformMemory_KB`: serialized `W` and `mu` bytes / 1024 (`0` for Raw).
- `ANN_Recall@10`: mean top-10 neighbor overlap ratio against `FlatIP` on the
  same transformed embeddings. It is exactly 1.0 for every `FlatIP` row.

### Retrieval metrics and statistics (`src/evaluation.py`)

- `nDCG@10`: binary relevance, standard `1 / log2(rank + 2)` gain discount.
- `Recall@10`: `|retrieved_10 ∩ relevant| / min(10, |relevant|)`.
- Paired bootstrap `B = 2000`, seed 42, resampling queries with replacement.
- 95% CI from bootstrap percentiles `[2.5, 97.5]`.
- Two-sided empirical p-value:
  `2 * min((1 + #{delta* <= 0}) / (B + 1), (1 + #{delta* >= 0}) / (B + 1))`,
  clipped to `[0, 1]`, where `delta*` are bootstrap paired mean differences.
- `bootstrap_ci.csv` compares every non-Raw transform against `Raw` on `FlatIP`
  and `IVFPQ`.
- OOD bootstrap confidence intervals for In-Domain and OOD `nDCG@10` are computed
  with the same query-resampling procedure and stored in `ood_transfer.csv`.

### OOD transfer (`src/run_experiment.py`)

- `Centered` and ZCA transforms are fitted on `scifact` `fit_split` only.
- The same fitted `mu` and `W` are applied to both corpus documents and queries
  of `nfcorpus`, `arguana`, and `fiqa`.
- In-Domain references use transforms fitted on the target dataset's own
  `fit_split`.
- For each target and index (`FlatIP`, `IVFPQ`):
  - `Delta_OOD_vs_InDomain = nDCG_OOD - nDCG_InDomain`
  - `Delta_InDomain_vs_Raw = nDCG_InDomain - nDCG_Raw`
  - `Delta_OOD_vs_Raw = nDCG_OOD - nDCG_Raw`
- `Raw` rows have identical In-Domain/OOD values and zero deltas.

## Outputs

### `artifacts/results/`

| File | Contents |
| --- | --- |
| `geometry_stats.csv` | Per model/dataset geometry diagnostics |
| `singular_spectra.csv` | Full normalized singular spectra for Fig. 1 |
| `in_domain_main.csv` | All in-domain index/transform metrics, timings, memory |
| `ood_transfer.csv` | In-Domain/OOD nDCG, bootstrap CIs, and deltas |
| `bootstrap_ci.csv` | Paired bootstrap transform-vs-Raw comparisons |

Main columns: `Model`, `Dataset`, `CorpusSize`, `OriginalCorpusSize`,
`FitSplitSize`, `EvalOnlySplitSize`, `NumQueries`, `Transform`, `Index`,
`nDCG@10`, `Recall@10`, `ANN_Recall@10`, `BuildTime_ms`, `QueryLatency_ms`,
`TransformLatency_ms`, `Memory_KB`, `TransformMemory_KB`.

### `artifacts/figures/`

All figures are saved as 300 DPI `.png` and vector `.pdf` with the
colorblind-safe Okabe-Ito palette and embedded TrueType fonts (`pdf.fonttype=42`).

- `fig1_singular_spectrum.*`: 1×3 model panels, normalized singular decay per domain.
- `fig2_quantization_gain.*`: 2×3 grouped bars, `Delta nDCG@10` vs Raw on
  `FlatIP` (top) and `IVFPQ` (bottom).
- `fig3_ood_fragility.*`: 1×3 model panels for `FlatIP`, In-Domain vs OOD curves
  over `epsilon` with 95% bootstrap bands (main H2 figure).
- `fig3b_ood_fragility_ivfpq.*`: same curves for `IVFPQ` (appendix/supplementary).

## Result Snapshot

The full Colab run stored in `artifacts/` (180 in-domain rows, 96 bootstrap
rows, 90 OOD rows; exact environment in `artifacts/requirements_lock.txt`)
passed all programmatic checks. Key observed patterns:

### Geometry diagnostics (`geometry_stats.csv`)

| Model | MeanCosine | EffectiveRank | ConditionNumber |
| --- | --- | --- | --- |
| `bge-small` | 0.549–0.674 | 9.7–20.0 | 6.8e3–1.0e4 |
| `e5-small` | 0.781–0.814 | 4.3–5.5 | 1.6e5–2.2e5 |
| `minilm` | 0.083–0.205 | 73.1–141.9 | 2.9e13–3.9e13 |

`MeanCosine_Centered` is essentially zero for every model/dataset
(`|value| < 0.002`): the anisotropy cone is driven by the non-zero mean vector.
`scifact` Raw `FlatIP` `nDCG@10` is 0.7200 (`bge-small`), 0.6875 (`e5-small`),
and 0.6451 (`minilm`), within the expected literature baseline range for the
two sanity-checked models.

### H1: quantization alignment is model- and epsilon-dependent

Mean `Delta nDCG@10` vs Raw across the 12 model x dataset pairs:

| Index | Centered | ZCA_1e-1 | ZCA_1e-3 | ZCA_1e-5 |
| --- | --- | --- | --- | --- |
| `FlatIP` | -0.0138 | -0.0112 | -0.0148 | -0.0831 |
| `IVFPQ` | +0.0102 | +0.0150 | -0.0116 | -0.1049 |

Significant positive paired-bootstrap results (`p < 0.05`): `IVFPQ` 5/12 for
Centered, 5/12 for ZCA_1e-1, 2/12 for ZCA_1e-3, 1/12 for ZCA_1e-5; `FlatIP`
0/12, 0/12, 1/12, 0/12 respectively. The largest gains are concentrated in
`e5-small`, the most anisotropic model: `ZCA_1e-3` on ArguAna `IVFPQ`
`+0.1274`, `ZCA_1e-1` on SciFact `IVFPQ` `+0.0986`, and Centered on SciFact
`IVFPQ` `+0.0898`. `bge-small` shows smaller significant `IVFPQ` gains on
ArguAna/FiQA (`+0.024` to `+0.035`); `minilm` has no significant positive
effects. Weak regularization (`ZCA_1e-5`) is negative for all 12 FlatIP and
11/12 IVFPQ configurations.

### H2: OOD fragility appears only for the extreme-anisotropy model

For `e5-small` with `ZCA_1e-5` on `FlatIP`:

- ArguAna: In-Domain `0.1778` -> OOD `0.0706` (`Delta = -0.1072`, vs Raw
  `-0.2406`);
- FiQA: In-Domain `0.3996` -> OOD `0.2595` (`Delta = -0.1401`, vs Raw
  `-0.2366`).

For `bge-small` and `minilm` at `ZCA_1e-5`, OOD-InDomain differences are small
(`-0.018` to `+0.026`) rather than an `e5`-scale collapse, although OOD
remains below Raw. Mean `FlatIP`
`Delta OOD - InDomain`: ZCA_1e-1 `+0.0019`, ZCA_1e-3 `-0.0072`, ZCA_1e-5
`-0.0192`. H2 is therefore supported as a model-specific consequence of
extreme anisotropy under weak regularization, not as a universal effect.

### H3: latency is small, memory overhead is not negligible for IVFPQ

Mean per-query transform latency: Raw `0.019` ms, Centered `0.014` ms, ZCA
`0.040-0.050` ms, versus `0.056-0.099` ms index search time. The absolute
overhead is small, although comparable to search latency when queries are
transformed one at a time.

Transform state (`W + mu`) is `577.5` KB. Mean serialized index memory is
`12,184` KB (`FlatIP`), `14,343` KB (`HNSW`), and `671` KB (`IVFPQ`); the ZCA
matrix is therefore about 86% of the IVFPQ index size. The mean IVFPQ-FlatIP
nDCG gap narrows from `-0.1873` (Raw) to `-0.1610` (`ZCA_1e-1`) and `-0.1633`
(Centered), a modest recovery rather than a free quantization fix.

### Overall interpretation

The results support H1 only for moderate regularization and high-anisotropy
embeddings (especially `e5-small`), H2 as model-specific OOD fragility under
weak regularization, and H3 only with the caveat that the ZCA matrix memory is
non-negligible relative to a compact IVFPQ index.

## Programmatic sanity checks

`run_experiment.py` raises on any failure:

1. Every generated CSV exists, is non-empty, and has no NaN, Inf, or empty cells.
2. `ANN_Recall@10 == 1.0` for all `FlatIP` rows.
3. Full run only: `scifact` Raw `FlatIP` `nDCG@10` is in `[0.65, 0.76]` for
   `bge-small` and `e5-small`. The check fires immediately after the first
   scifact configuration for fail-fast behavior because `scifact` is processed
   first, and is re-checked at final validation.
4. A summary of main findings is printed to stdout after validation.

## Reproducibility limitations

- Timing and memory are hardware- and thread-dependent; they are not comparable
  across machines.
- FAISS IVFPQ training uses FAISS's fixed internal clustering seed under 4
  threads; HNSW construction is single-threaded and seeded for deterministic
  graphs. Low-level floating-point ordering can still vary across CPU
  architectures and FAISS versions.
- Query latency includes a warm-up pass not included in the reported average.
- The smoke test uses synthetic data and deliberately skips the scifact
  literature-bounds check.
