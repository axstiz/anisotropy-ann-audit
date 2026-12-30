from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
}
DATASET_COLORS = [
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["green"],
    OKABE_ITO["purple"],
]
DATASET_COLOR_MAP = {
    "scifact": OKABE_ITO["blue"],
    "nfcorpus": OKABE_ITO["vermilion"],
    "arguana": OKABE_ITO["green"],
    "fiqa": OKABE_ITO["purple"],
}
TRANSFORM_COLORS = {
    "Centered": OKABE_ITO["orange"],
    "ZCA_1e-1": OKABE_ITO["sky"],
    "ZCA_1e-3": OKABE_ITO["green"],
    "ZCA_1e-5": OKABE_ITO["vermilion"],
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _dataset_label(dataset: str) -> str:
    cfg = config.DATASET_BY_NAME.get(dataset)
    return cfg.label if cfg is not None else dataset


def _dataset_color(dataset: str, fallback_index: int = 0) -> str:
    if dataset in DATASET_COLOR_MAP:
        return DATASET_COLOR_MAP[dataset]
    return DATASET_COLORS[fallback_index % len(DATASET_COLORS)]


def _ordered_unique(values: list[str], preferred: list[str]) -> list[str]:
    present = set(values)
    ordered = [item for item in preferred if item in present]
    ordered.extend(item for item in values if item not in ordered)
    return list(dict.fromkeys(ordered))


def _model_order(frame: pd.DataFrame) -> list[str]:
    preferred = [m.short_name for m in config.MODELS + config.SMOKE_MODELS]
    return _ordered_unique(frame["Model"].tolist(), preferred)


def _dataset_order(frame: pd.DataFrame) -> list[str]:
    return _ordered_unique(frame["Dataset"].tolist(), list(config.DATASET_ORDER))


def _save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_singular_spectrum(results_dir: Path, figures_dir: Path) -> None:
    spectrum = pd.read_csv(results_dir / "singular_spectra.csv")
    geometry = pd.read_csv(results_dir / "geometry_stats.csv")
    mean_effective_rank = (
        geometry.groupby("Model")["EffectiveRank"].mean().to_dict()
    )
    models = _model_order(spectrum)
    datasets = _dataset_order(spectrum)
    fig, axes = plt.subplots(
        1, len(models), figsize=(7.2, 2.35), sharey=True, squeeze=False
    )
    axes = axes[0]
    max_rank = min(383, int(spectrum["Rank"].max()))
    xticks = [tick for tick in (1, 2, 5, 10, 20, 50, 100, 383) if tick <= max_rank]
    for ax, model in zip(axes, models):
        model_frame = spectrum[
            (spectrum["Model"] == model) & (spectrum["Rank"] <= max_rank)
        ]
        for idx, dataset in enumerate(datasets):
            frame = model_frame[model_frame["Dataset"] == dataset].sort_values("Rank")
            if frame.empty:
                continue
            ax.plot(
                frame["Rank"].to_numpy(),
                frame["SigmaNorm"].to_numpy(),
                color=_dataset_color(dataset, idx),
                linewidth=1.2,
                label=_dataset_label(dataset),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, max_rank)
        ax.set_ylim(1e-4, 1.3)
        ax.minorticks_off()
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(tick) for tick in xticks])
        ax.set_xlabel(r"Singular value rank $i$ (log scale)")
        ax.set_title(model)
        ax.grid(alpha=0.25, linewidth=0.4, which="major")
        if model in mean_effective_rank:
            badge = (
                f"Mean $r_{{\\mathrm{{eff}}}} = "
                f"{mean_effective_rank[model]:.1f}$"
            )
            ax.text(
                0.97,
                0.95,
                badge,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
            )
    axes[0].set_ylabel(r"Normalized singular value $\sigma_i / \sigma_1$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, max(1, len(datasets))),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save_figure(fig, figures_dir, "fig1_singular_spectrum")


def plot_quantization_gain(results_dir: Path, figures_dir: Path) -> None:
    main = pd.read_csv(results_dir / "in_domain_main.csv")
    models = _model_order(main)
    datasets = _dataset_order(main)
    transforms = list(config.NON_RAW_TRANSFORMS)
    fig, axes = plt.subplots(
        2, len(models), figsize=(7.2, 4.4), sharex=False, squeeze=False
    )
    width = 0.8 / len(transforms)
    for row_idx, index_type in enumerate(("FlatIP", "IVFPQ")):
        for col_idx, model in enumerate(models):
            ax = axes[row_idx, col_idx]
            x_positions = np.arange(len(datasets))
            for transform_idx, transform in enumerate(transforms):
                values: list[float] = []
                for dataset in datasets:
                    raw_rows = main[
                        (main["Model"] == model)
                        & (main["Dataset"] == dataset)
                        & (main["Transform"] == config.RAW_TRANSFORM)
                        & (main["Index"] == index_type)
                    ]
                    candidate_rows = main[
                        (main["Model"] == model)
                        & (main["Dataset"] == dataset)
                        & (main["Transform"] == transform)
                        & (main["Index"] == index_type)
                    ]
                    if raw_rows.empty or candidate_rows.empty:
                        values.append(0.0)
                    else:
                        values.append(
                            float(
                                candidate_rows["nDCG@10"].iloc[0]
                                - raw_rows["nDCG@10"].iloc[0]
                            )
                        )
                offsets = x_positions + (
                    transform_idx - (len(transforms) - 1) / 2.0
                ) * width
                ax.bar(
                    offsets,
                    values,
                    width=width * 0.95,
                    color=TRANSFORM_COLORS[transform],
                    edgecolor=OKABE_ITO["black"],
                    linewidth=0.25,
                    label=transform if (row_idx == 0 and col_idx == 0) else None,
                )
            ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.6)
            ax.set_title(f"{model} | {index_type}")
            ax.set_xticks(x_positions)
            ax.set_xticklabels(
                [_dataset_label(dataset) for dataset in datasets],
                rotation=25,
                ha="right",
            )
            if col_idx == 0:
                ax.set_ylabel(r"$\Delta$ nDCG@10 vs Raw")
            ax.grid(axis="y", alpha=0.25, linewidth=0.4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(transforms),
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(fig, figures_dir, "fig2_quantization_gain")


def _plot_ood_figure(
    results_dir: Path, figures_dir: Path, index_type: str, stem: str
) -> None:
    ood = pd.read_csv(results_dir / "ood_transfer.csv")
    frame = ood[ood["Index"] == index_type].copy()
    if frame.empty:
        raise ValueError(f"No OOD rows for index {index_type}")
    models = _model_order(frame)
    targets = [
        dataset for dataset in config.OOD_TARGETS if dataset in set(frame["TargetDataset"])
    ]
    eps_transforms = list(config.ZCA_TRANSFORMS)
    x_positions = np.arange(len(eps_transforms))
    fig, axes = plt.subplots(
        1, len(models), figsize=(7.2, 2.55), sharey=False, squeeze=False
    )
    axes = axes[0]

    for col_idx, model in enumerate(models):
        ax = axes[col_idx]
        for target_idx, target in enumerate(targets):
            color = _dataset_color(target, target_idx + 1)
            for regime in ("InDomain", "OOD"):
                means: list[float] = []
                lows: list[float] = []
                highs: list[float] = []
                for transform in eps_transforms:
                    rows = frame[
                        (frame["Model"] == model)
                        & (frame["TargetDataset"] == target)
                        & (frame["Transform"] == transform)
                    ]
                    if len(rows) != 1:
                        raise ValueError(
                            f"Expected one OOD row for {model}/{target}/{transform}/"
                            f"{index_type}, got {len(rows)}"
                        )
                    row = rows.iloc[0]
                    if regime == "InDomain":
                        means.append(float(row["nDCG_InDomain"]))
                        lows.append(float(row["CI95_Low_InDomain"]))
                        highs.append(float(row["CI95_High_InDomain"]))
                    else:
                        means.append(float(row["nDCG_OOD"]))
                        lows.append(float(row["CI95_Low_OOD"]))
                        highs.append(float(row["CI95_High_OOD"]))
                linestyle = "-" if regime == "InDomain" else "--"
                marker = "o" if regime == "InDomain" else "s"
                ax.plot(
                    x_positions,
                    means,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=3.0,
                    linewidth=1.1,
                )
                ax.fill_between(
                    x_positions, lows, highs, color=color, alpha=0.12, linewidth=0
                )
        ax.set_xticks(x_positions)
        ax.set_xticklabels([r"$10^{-1}$", r"$10^{-3}$", r"$10^{-5}$"])
        ax.set_xlabel(r"ZCA regularization $\epsilon$")
        if col_idx == 0:
            ax.set_ylabel("nDCG@10")
        ax.set_title(model)
        ax.grid(alpha=0.25, linewidth=0.4)

    dataset_handles = [
        Line2D(
            [0],
            [0],
            color=_dataset_color(target, idx + 1),
            linewidth=2.0,
            label=_dataset_label(target),
        )
        for idx, target in enumerate(targets)
    ]
    style_handles = [
        Line2D(
            [0],
            [0],
            color=OKABE_ITO["black"],
            linestyle="-",
            marker="o",
            markersize=3.0,
            label="In-Domain",
        ),
        Line2D(
            [0],
            [0],
            color=OKABE_ITO["black"],
            linestyle="--",
            marker="s",
            markersize=3.0,
            label="OOD",
        ),
    ]
    fig.legend(
        dataset_handles + style_handles,
        [handle.get_label() for handle in dataset_handles + style_handles],
        loc="lower center",
        ncol=len(dataset_handles) + len(style_handles),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save_figure(fig, figures_dir, stem)


def generate_figures(artifacts_dir: Path) -> list[Path]:
    results_dir = artifacts_dir / "results"
    figures_dir = artifacts_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for required in (
        "singular_spectra.csv",
        "in_domain_main.csv",
        "ood_transfer.csv",
        "bootstrap_ci.csv",
        "geometry_stats.csv",
    ):
        path = results_dir / required
        if not path.is_file():
            raise FileNotFoundError(f"Missing results file: {path}")
    configure_style()
    plot_singular_spectrum(results_dir, figures_dir)
    plot_quantization_gain(results_dir, figures_dir)
    _plot_ood_figure(results_dir, figures_dir, "FlatIP", "fig3_ood_fragility")
    _plot_ood_figure(
        results_dir, figures_dir, "IVFPQ", "fig3b_ood_fragility_ivfpq"
    )
    expected_stems = (
        "fig1_singular_spectrum",
        "fig2_quantization_gain",
        "fig3_ood_fragility",
        "fig3b_ood_fragility_ivfpq",
    )
    outputs: list[Path] = []
    for stem in expected_stems:
        for suffix in (".pdf", ".png"):
            path = figures_dir / f"{stem}{suffix}"
            if not path.is_file() or path.stat().st_size == 0:
                raise AssertionError(f"Figure was not generated: {path}")
            outputs.append(path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--artifacts-dir", type=str, default=None)
    args = parser.parse_args()
    if args.artifacts_dir:
        artifacts_dir = Path(args.artifacts_dir).resolve()
    else:
        artifacts_dir = (
            (config.ROOT_DIR / "artifacts" / "smoke")
            if args.smoke
            else config.DEFAULT_ARTIFACTS_DIR
        )
    outputs = generate_figures(artifacts_dir)
    for path in outputs:
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
