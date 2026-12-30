from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
RESULTS_DIR = ROOT / "artifacts" / "results"

TRANSFORMS = ["Centered", "ZCA_1e-1", "ZCA_1e-3", "ZCA_1e-5"]
MODEL_LABELS = {
    "e5-small-v2": "e5-small",
    "bge-small-en-v1.5": "bge-small",
    "all-MiniLM-L6-v2": "minilm",
}


def _read(name: str) -> str:
    return (PAPER_DIR / name).read_text(encoding="utf-8")


def _table_block(tex: str, label: str) -> str:
    start = tex.index(f"\\label{{{label}}}")
    end = tex.index("\\end{table", start)
    return tex[start:end]


def _sci_latex(value: float) -> str:
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def _range3(df: pd.DataFrame, column: str) -> str:
    return f"{df[column].min():.3f}--{df[column].max():.3f}"


def _strip_cell(cell: str) -> str:
    return cell.replace("$", "").strip()


def _parse_table1(tex: str) -> dict[str, list[str]]:
    block = _table_block(tex, "tab:geometry")
    rows: dict[str, list[str]] = {}
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("\\texttt{") or "&" not in line:
            continue
        if line.endswith("\\\\"):
            line = line[:-2].strip()
        cells = [_strip_cell(c) for c in line.split("&")]
        label = re.search(r"\\texttt\{([^}]+)\}", cells[0]).group(1)
        rows[label] = cells[1:]
    return rows


def _parse_table2(tex: str) -> dict[tuple[str, str], list[str]]:
    block = _table_block(tex, "tab:indomain")
    rows: dict[tuple[str, str], list[str]] = {}
    current_model: str | None = None
    for line in block.splitlines():
        line = line.strip()
        multi = re.search(r"\\multirow\{4\}\{\*\}\{\\texttt\{([^}]+)\}\}", line)
        if multi:
            current_model = multi.group(1)
            continue
        if (
            current_model is None
            or not line.startswith("&")
            or "\\\\" not in line
        ):
            continue
        body = line.split("\\\\")[0].strip()
        cells = [c.strip() for c in body.split("&")]
        if not cells[1].startswith("\\texttt{"):
            continue
        assert len(cells) == 9, cells
        dataset = re.search(r"\\texttt\{([^}]+)\}", cells[1]).group(1)
        rows[(current_model, dataset)] = cells[2:]
    return rows


def _parse_table3(tex: str) -> dict[str, str]:
    block = _table_block(tex, "tab:systems")
    patterns = {
        "FlatIP Raw": r"\texttt{FlatIP} + \texttt{Raw}",
        "HNSW Raw": r"\texttt{HNSW} + \texttt{Raw}",
        "IVFPQ Raw": r"\texttt{IVFPQ} + \texttt{Raw}",
        "IVFPQ Centered": r"\texttt{IVFPQ} + \texttt{Centered}",
        "IVFPQ ZCA_1e-1": r"\texttt{IVFPQ} + \texttt{ZCA\_1e-1}",
    }
    rows: dict[str, str] = {}
    for name, pattern in patterns.items():
        matches = [line for line in block.splitlines() if pattern in line]
        assert len(matches) == 1, (name, matches)
        rows[name] = matches[0]
    return rows


def test_abstract_highlights_and_cover_letter_constraints() -> None:
    tex = _read("main.tex")
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    stripped = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^]]*\])?", " ", abstract)
    stripped = re.sub(r"\$[^$]*\$", " MATH ", stripped)
    stripped = re.sub(r"[{}~]", " ", stripped)
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-'.]*", stripped)
    assert len(words) <= 150, f"Abstract has {len(words)} words"

    highlights = [line for line in _read("highlights.txt").splitlines() if line.strip()]
    assert len(highlights) == 4
    for line in highlights:
        assert len(line) <= 85, (len(line), line)
    joined_highlights = "\n".join(highlights)
    assert "eps<=1e-5" not in joined_highlights
    assert "50k" not in joined_highlights

    cover_path = PAPER_DIR / "cover_letter.txt"
    if cover_path.exists():
        cover = cover_path.read_text(encoding="utf-8")
        assert "strictly governed" not in cover
        assert "effective-rank diagnostic" in cover

    for figure in (
        "fig1_singular_spectrum.pdf",
        "fig2_quantization_gain.pdf",
        "fig3_ood_fragility.pdf",
    ):
        path = PAPER_DIR / figure
        assert path.is_file() and path.stat().st_size > 0
        assert f"\\includegraphics[width=\\textwidth]{{{figure}}}" in tex


def test_table1_geometry_matches_csv() -> None:
    geometry = pd.read_csv(RESULTS_DIR / "geometry_stats.csv")
    rows = _parse_table1(_read("main.tex"))
    expected_labels = {
        "e5-small": "e5-small-v2",
        "bge-small": "bge-small-en-v1.5",
        "minilm": "all-MiniLM-L6-v2",
    }
    for model, label in expected_labels.items():
        group = geometry[geometry["Model"] == model]
        assert len(group) == 4
        expected = [
            f"{group['MeanCosine'].mean():.4f}",
            f"{group['MeanCosine_Centered'].mean():.4f}",
            (
                f"{group['EffectiveRank'].mean():.2f} "
                f"[{group['EffectiveRank'].min():.2f}--{group['EffectiveRank'].max():.2f}]"
            ),
            _sci_latex(group["ConditionNumber"].mean()),
        ]
        assert rows[label] == expected, (label, rows[label], expected)


def test_table2_indomain_matches_csv_with_bold_rules() -> None:
    main = pd.read_csv(RESULTS_DIR / "in_domain_main.csv")
    boot = pd.read_csv(RESULTS_DIR / "bootstrap_ci.csv")
    rows = _parse_table2(_read("main.tex"))
    assert len(rows) == 12
    for (model, dataset), cells in rows.items():
        raw = {
            index: float(
                main[
                    (main["Model"] == model)
                    & (main["Dataset"] == dataset)
                    & (main["Index"] == index)
                    & (main["Transform"] == "Raw")
                ]["nDCG@10"].iloc[0]
            )
            for index in ("FlatIP", "HNSW", "IVFPQ")
        }
        assert cells[:3] == [
            f"${raw['FlatIP']:.4f}$",
            f"${raw['HNSW']:.4f}$",
            f"${raw['IVFPQ']:.4f}$",
        ]
        for offset, transform in enumerate(TRANSFORMS, start=3):
            value = float(
                main[
                    (main["Model"] == model)
                    & (main["Dataset"] == dataset)
                    & (main["Index"] == "IVFPQ")
                    & (main["Transform"] == transform)
                ]["nDCG@10"].iloc[0]
            )
            delta = value - raw["IVFPQ"]
            stat = boot[
                (boot["Model"] == model)
                & (boot["Dataset"] == dataset)
                & (boot["Index"] == "IVFPQ")
                & (boot["Transform"] == transform)
            ].iloc[0]
            p_value = float(stat["p_value"])
            significant = p_value < 0.01 and delta > 0.0
            value_text = f"\\mathbf{{{value:.4f}}}" if significant else f"{value:.4f}"
            expected = f"${value_text}$ (${delta:+.3f}$)"
            assert cells[offset] == expected, (
                model,
                dataset,
                transform,
                cells[offset],
                expected,
            )


def test_table3_systems_matches_fiqa_csv() -> None:
    main = pd.read_csv(RESULTS_DIR / "in_domain_main.csv")
    tex = _read("main.tex")
    rows = _parse_table3(tex)
    fiqa = main[main["Dataset"] == "fiqa"]
    configs = {
        "FlatIP Raw": ("FlatIP", "Raw"),
        "HNSW Raw": ("HNSW", "Raw"),
        "IVFPQ Raw": ("IVFPQ", "Raw"),
        "IVFPQ Centered": ("IVFPQ", "Centered"),
        "IVFPQ ZCA_1e-1": ("IVFPQ", "ZCA_1e-1"),
    }
    for config, (index, transform) in configs.items():
        line = rows[config]
        subset = fiqa[(fiqa["Index"] == index) & (fiqa["Transform"] == transform)]
        assert len(subset) == 3
        memory = float(subset["Memory_KB"].mean())
        transform_state = float(subset["TransformMemory_KB"].mean())
        query_range = _range3(subset, "QueryLatency_ms")
        transform_range = _range3(subset, "TransformLatency_ms")
        memory_text = f"{memory:,.1f}".replace(",", "{,}")
        state_text = f"{transform_state:.1f}"
        line_plain = line.replace("$", "")
        for token in (memory_text, state_text, query_range, transform_range):
            assert token in line_plain, (config, token, line)

    paragraph = tex[tex.index("\\subsection{Systems Overhead") : tex.index("\\begin{table}[t]", tex.index("\\subsection{Systems Overhead"))]
    plain = paragraph.replace("$", "").replace("{,}", ",")
    zca_latency = fiqa[
        (fiqa["Index"] == "IVFPQ") & (fiqa["Transform"] == "ZCA_1e-1")
    ]["TransformLatency_ms"]
    latency_range = f"{zca_latency.min():.3f}--{zca_latency.max():.3f}"
    assert latency_range in plain
    assert "0.031--0.087" not in plain

    w_kb = float(
        fiqa[
            (fiqa["Index"] == "IVFPQ") & (fiqa["Transform"] == "ZCA_1e-1")
        ]["TransformMemory_KB"].iloc[0]
    )
    ivfpq_raw = fiqa[fiqa["Index"] == "IVFPQ"]
    memory_fiqa = float(
        ivfpq_raw[ivfpq_raw["Transform"] == "Raw"]["Memory_KB"].iloc[0]
    )
    overhead = 100.0 * w_kb / memory_fiqa
    assert f"{overhead:.1f}\\%" in paragraph.replace("$", "")

    sizes = (
        main[(main["Index"] == "IVFPQ") & (main["Transform"] == "Raw")]
        .groupby("Dataset")
        .agg(N=("CorpusSize", "first"), memory=("Memory_KB", "first"))
        .reset_index()
    )
    slope, intercept = np.polyfit(sizes["N"], sizes["memory"], 1)
    n50 = (w_kb / 0.5 - intercept) / slope
    n10 = (w_kb / 0.1 - intercept) / slope
    break_even = (intercept + w_kb) / (1.5 - slope)
    assert f"{intercept:.1f}" in paragraph
    assert f"{slope:.4f}" in paragraph
    assert f"{n50 / 1000:.1f}" in paragraph
    assert f"{n10 / 1000:.0f}" in paragraph
    assert f"{break_even:.0f}" in paragraph


def test_text_claims_match_csv_and_stale_values_removed() -> None:
    tex = _read("main.tex")
    tex_plain = tex.replace("$", "")
    boot = pd.read_csv(RESULTS_DIR / "bootstrap_ci.csv")
    ood = pd.read_csv(RESULTS_DIR / "ood_transfer.csv")

    checks = [
        ("e5-small", "scifact", "IVFPQ", "ZCA_1e-1", "+0.0986", "0.001"),
        ("e5-small", "nfcorpus", "IVFPQ", "ZCA_1e-1", "+0.0264", "0.002"),
        ("e5-small", "arguana", "IVFPQ", "ZCA_1e-1", "+0.0499", "0.001"),
        ("e5-small", "fiqa", "IVFPQ", "ZCA_1e-1", "+0.0147", "0.198"),
        ("e5-small", "arguana", "IVFPQ", "ZCA_1e-3", "+0.1274", "0.001"),
        ("e5-small", "fiqa", "IVFPQ", "ZCA_1e-3", "+0.0368", "0.001"),
        ("bge-small", "arguana", "IVFPQ", "ZCA_1e-1", "+0.0343", "0.001"),
        ("bge-small", "fiqa", "IVFPQ", "ZCA_1e-1", "+0.0349", "0.002"),
        ("e5-small", "arguana", "FlatIP", "ZCA_1e-3", "+0.0495", "0.001"),
        ("e5-small", "arguana", "IVFPQ", "ZCA_1e-5", "+0.0255", "0.001"),
        ("bge-small", "scifact", "FlatIP", "ZCA_1e-1", "-0.0151", "0.026"),
        ("bge-small", "scifact", "IVFPQ", "ZCA_1e-5", "-0.2483", "0.001"),
    ]
    for model, dataset, index, transform, delta_token, p_token in checks:
        row = boot[
            (boot["Model"] == model)
            & (boot["Dataset"] == dataset)
            & (boot["Index"] == index)
            & (boot["Transform"] == transform)
        ].iloc[0]
        assert f"{row['MeanDelta_nDCG10']:+.4f}" == delta_token
        assert f"{row['p_value']:.3f}" == p_token
        assert delta_token in tex
        assert f"p={p_token}" in tex

    assert "+0.0536" in tex and "+0.1433" in tex

    minilm = boot[
        (boot["Model"] == "minilm")
        & (boot["Index"] == "IVFPQ")
        & (boot["Transform"] == "ZCA_1e-1")
    ]["MeanDelta_nDCG10"]
    assert f"{minilm.min():.4f}" == "-0.0291"
    assert f"{minilm.max():.4f}" == "-0.0064"
    assert "-0.0291" in tex and "-0.0064" in tex

    ood_checks = [
        ("e5-small", "arguana", "FlatIP", "ZCA_1e-3", "Delta_OOD_vs_InDomain", "-0.0967"),
        ("e5-small", "arguana", "FlatIP", "ZCA_1e-5", "Delta_OOD_vs_InDomain", "-0.1072"),
        ("e5-small", "arguana", "FlatIP", "ZCA_1e-5", "Delta_OOD_vs_Raw", "-0.2406"),
        ("e5-small", "fiqa", "FlatIP", "ZCA_1e-5", "Delta_OOD_vs_InDomain", "-0.1401"),
        ("e5-small", "fiqa", "FlatIP", "ZCA_1e-5", "Delta_OOD_vs_Raw", "-0.2366"),
        ("bge-small", "fiqa", "IVFPQ", "ZCA_1e-1", "Delta_OOD_vs_Raw", "+0.0568"),
    ]
    for model, target, index, transform, column, token in ood_checks:
        value = float(
            ood[
                (ood["Model"] == model)
                & (ood["TargetDataset"] == target)
                & (ood["Index"] == index)
                & (ood["Transform"] == transform)
            ][column].iloc[0]
        )
        assert f"{value:+.4f}" == token
        assert token in tex

    mild = ood[
        (ood["Index"] == "FlatIP")
        & (ood["Model"].isin(["bge-small", "minilm"]))
        & (ood["Transform"] == "ZCA_1e-5")
    ]
    assert f"{mild['Delta_OOD_vs_InDomain'].min():+.3f}" == "-0.018"
    assert f"{mild['Delta_OOD_vs_InDomain'].max():+.3f}" == "+0.026"
    assert "-0.018" in tex and "+0.026" in tex

    strong = ood[
        (ood["Index"] == "FlatIP") & (ood["Transform"] == "ZCA_1e-1")
    ]["Delta_OOD_vs_InDomain"]
    assert f"{strong.min():+.4f}" == "-0.0219"
    assert f"{strong.max():+.4f}" == "+0.0111"
    assert "-0.0219" in tex and "+0.0111" in tex

    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    abstract_plain = abstract.replace("$", "").replace("{,}", ",")
    for token in (
        "+0.0986",
        "4.80",
        "107.40",
        "-0.2406",
        "577.5",
        "0.001",
    ):
        assert token in abstract_plain, token

    assert "50{,}000" not in tex
    assert "50,000" not in tex.replace("{,}", ",")
    assert "\\epsilon \\le 10^{-5}" not in tex
    assert "\\epsilon \\le 10^{-3}" in tex
    assert "0.031--0.087" not in tex_plain
    assert "range of" not in _read("highlights.txt")


def test_latex_compile_guards() -> None:
    tex = _read("main.tex")
    assert "\\journal{Data \\& Knowledge Engineering}" in tex
    assert "Effective Rank Governs the Quantization-Generalization Trade-Off" in tex
    assert "\\section{Limitations, Pre-Specification, and Practical Guidelines}" in tex
    assert "\\subsection{Pre-Specification Protocol and Multiple Comparisons}" in tex
    assert "\\subsection{Generalizability: What Transfers vs.\\ What Does Not}" in tex
    assert "\\usepackage{lmodern}" in tex
    assert "\\usepackage[pdfusetitle=false]{hyperref}" in tex
    assert "\\pdfstringdefDisableCommands" in tex
    assert "\\setlength{\\emergencystretch}" in tex
    table2 = _table_block(tex, "tab:indomain")
    assert "\\begin{table*}" not in tex
    assert "\\end{table*}" not in tex
    assert "\\resizebox{\\textwidth}{!}" in table2
    assert "\\multirow{2}{*}" in table2
    assert "\\multicolumn{5}{c}{\\textbf{IVFPQ}}" in table2
    assert "\\scriptsize" in table2
    assert "\\footnotesize" not in table2
    assert "\\setlength{\\tabcolsep}{2.5pt}" in table2
    table3 = _table_block(tex, "tab:systems")
    assert "\\scriptsize" in table3
    assert "\\resizebox{\\textwidth}{!}" in table3
    for match in re.finditer(r"\\texttt\{([^{}]*)\}", tex):
        raw = match.group(1)
        visible = raw.replace("\\allowbreak", "").replace("\\_", "_")
        if len(visible) >= 22:
            assert "\\allowbreak" in raw, raw

    bib = _read("references.bib")
    assert "@misc{thakur2021beir" in bib
    assert "pages = {}" not in bib


def test_pre_specification_and_transferability_wording() -> None:
    tex = _read("main.tex")
    assert "$0.3303$" not in tex
    assert "\\textbf{Multiple Testing and Conditioning Caveat.}" in tex
    assert (
        "$3 \\text{ models} \\times 4 \\text{ datasets} \\times "
        "4 \\text{ non-raw transforms} \\times 2 \\text{ primary indexes "
        "[\\texttt{FlatIP}, \\texttt{IVFPQ}]}$"
    ) in tex
    assert (
        "these intervals condition on the single-seed (\\texttt{SEED = 42}) "
        "codebook initialization and do not capture codebook-training variance "
        "across random seeds"
    ) in tex
    assert "conservative Benjamini--Hochberg check across all $96$ tests" in tex
    assert "What Does Not Transfer Directly" in tex
    assert "represent analytical extrapolations" in tex
    assert "rather than empirical measurements at $N \\gg 15\\text{k}$ or $d \\ge 1024$" in tex
    assert "excluded here to isolate non-parametric covariance whitening" in tex
    assert "were fixed locally and recorded in the repository" in tex
    assert "they were not externally preregistered" in tex
    assert "The interval $20 \\le r_{\\mathrm{eff}} \\le 50$ was not empirically populated" in tex
    assert "not monotone in inner-product scores" in tex
    assert (
        "(the fraction of exact top-10 neighbors recovered by the approximate index)"
        in tex
    )
    assert "We hypothesize that the qualitative relationship" in tex
    assert "broader architectural sweeps are needed to establish universality" in tex
    assert "all $50$ comparisons across the $96$-test suite whose empirical two-sided $p$-value satisfies $p \\le 0.002$ (including all of our primary IVFPQ-compression and OOD-shift effects) lie within this rejected set" in tex
    assert "consistent with this hypothesis" in tex
    assert "$0.4305$ vs.\\ $0.4303$ on \\texttt{bge-small}/\\texttt{ArguAna} for \\texttt{HNSW (Raw)} vs.\\ \\texttt{FlatIP (Raw)}" in tex


def test_benjamini_hochberg_claim_matches_artifacts() -> None:
    boot = pd.read_csv(RESULTS_DIR / "bootstrap_ci.csv")
    p_values = np.sort(boot["p_value"].to_numpy(dtype=float))
    m = p_values.size
    thresholds = 0.05 * np.arange(1, m + 1) / m
    passed = p_values <= thresholds
    max_rank = int(np.max(np.where(passed)[0]) + 1)
    n_primary = int((p_values <= 0.002).sum())
    assert m == 96
    assert max_rank == 62
    assert n_primary == 50
    assert n_primary <= max_rank
    assert f"{p_values[max_rank - 1]:.4f}" == "0.0310"
    assert f"{thresholds[max_rank - 1]:.4f}" == "0.0323"
    tex = _read("main.tex")
    rank62 = boot.sort_values("p_value", kind="mergesort").iloc[61]
    assert rank62["Model"] == "e5-small"
    assert rank62["Dataset"] == "nfcorpus"
    assert rank62["Transform"] == "Centered"
    assert rank62["Index"] == "IVFPQ"
    assert "BH at $\\text{FDR}=0.05$ rejects $62$ of the $96$ tests" in tex
    assert (
        "the 62nd ordered $p$-value is $0.0310$ "
        "($\\texttt{e5-small}/\\texttt{nfcorpus}/\\texttt{Centered}/\\texttt{IVFPQ}$) "
        "against a threshold of $0.0323$"
    ) in tex
