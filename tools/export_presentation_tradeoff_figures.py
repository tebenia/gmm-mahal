"""Export separate presentation figures from the original two-seed paper means."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results/experiment 1/plots/final_result/poison_1p_seed_comparison/two_seed_mean_std_effectiveness_detectability.csv"
DEFAULT_OUTPUT = ROOT / "paper/figure/presentation_tradeoff_seed42_seed43"
SELECTORS = {
    "min_population_new": "MinPopulation*",
    "argmin_Nv_sum_abs_shap": "CountAbsSHAP*",
    "combined_shap": "CombinedSHAP*",
    "low_shap_signed": "LowSignedSHAP",
    "frequency_bounded_signed_shap": "FreqBoundedSigned",
    "corr_count_abs_shap": "CorrCountAbsSHAP",
    "benign_prototype": "BenignPrototype",
    "quantile_95": "Quantile95",
}
MARKERS = {"Random": "o", "Distribution-based": "^"}
DATASETS = {"EMBER 2018": "ember2018", "EMBER 2024 Win64": "ember2024_win64"}
X, Y = "poison_recall_mean_isolation_forest", "asr_mean"


def draw_point(ax, row, color, size=340):
    # Keep exact source coordinates: no numerical jitter or display nudge.
    dist = row["sampling"] == "Distribution-based"
    return ax.scatter(
        float(row[X]), float(row[Y]), s=size,
        marker=MARKERS[row["sampling"]],
        facecolors="none" if dist else color,
        edgecolors=color if dist else "#20252B",
        linewidths=2.7 if dist else 1.3,
        alpha=1 if dist else .86, zorder=5 if dist else 4,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-zoom", action="store_true", help="Omit the baseline inset zoom")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    df["dataset"] = df["dataset"].replace({"EMBER2018": "EMBER 2018", "EMBER2024 Win64": "EMBER 2024 Win64"})
    df = df[df["dataset"].isin(DATASETS) & df["value_selector"].isin(SELECTORS) & df["sampling"].isin(MARKERS)].copy()
    key = ["dataset", "sampling", "value_selector"]
    if len(df) != 32 or df.duplicated(key).any() or set(df["seed_count"]) != {2}:
        raise ValueError("Expected 32 unique conditions, each with two seeds")
    if not np.isfinite(df[[X, Y]].to_numpy()).all() or not df[[X, Y]].apply(lambda x: x.between(0, 100).all()).all():
        raise ValueError("Missing, nonfinite or invalid percentage means")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(SELECTORS, plt.get_cmap("tab10").colors[:8]))
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#20252B", "axes.labelcolor": "#20252B", "xtick.color": "#20252B", "ytick.color": "#20252B", "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})
    exports = []
    for dataset, slug in DATASETS.items():
        rows = df[df["dataset"] == dataset]
        if len(rows) != 16:
            raise ValueError(f"Incomplete condition coverage: {dataset}")
        fig = plt.figure(figsize=(16, 9), facecolor="white")
        ax = fig.add_axes([.085, .335, .885, .505])
        for selector in SELECTORS:
            for sampling in MARKERS:
                row = rows[(rows["value_selector"] == selector) & (rows["sampling"] == sampling)].iloc[0]
                draw_point(ax, row, colors[selector])
        ax.set(xlim=(-3, 103), ylim=(-4, 104), xticks=range(0, 101, 20), yticks=range(0, 101, 20))
        ax.set_xlabel("Poison Recall (%)", fontsize=25, labelpad=10)
        ax.set_ylabel("ASR / Evasion (%)", fontsize=25, labelpad=10)
        ax.tick_params(labelsize=22, length=6)
        ax.grid(color="#CFD5DB", linewidth=1.2)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#A6AFB8")
            spine.set_linewidth(1)
        ax.annotate("Attacker-preferred direction\nHigher ASR, lower recall", xy=(13, 91), xytext=(31, 61), fontsize=17, color="#23486B", ha="left", va="center", arrowprops={"arrowstyle": "-|>", "color": "#23486B", "lw": 2, "mutation_scale": 18}, bbox={"boxstyle": "square,pad=0.3", "facecolor": "white", "edgecolor": "none", "alpha": .94})

        # A zoom, rather than shifted values, distinguishes near-identical baselines.
        if not args.no_zoom:
            zoom_rows = rows[(rows["sampling"] == "Distribution-based") & rows["value_selector"].isin(["min_population_new", "argmin_Nv_sum_abs_shap"])]
            zoom = ax.inset_axes([.64, .24, .30, .28])
            zoom.set_facecolor("#FAFBFC")
            for _, row in zoom_rows.iterrows():
                draw_point(zoom, row, colors[row["value_selector"]], size=140)
            zoom.set_xlim(zoom_rows[X].min() - .18, zoom_rows[X].max() + .18)
            zoom.set_ylim(zoom_rows[Y].min() - .10, zoom_rows[Y].max() + .10)
            zoom.set_title("Distribution-based baseline zoom", fontsize=13, pad=6)
            zoom.tick_params(labelsize=12, length=3)
            zoom.xaxis.set_major_locator(MaxNLocator(3))
            zoom.yaxis.set_major_locator(MaxNLocator(3))
            zoom.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            zoom.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            zoom.grid(color="#E0E4E8", linewidth=.7)
            for sp in zoom.spines.values():
                sp.set_color("#A6AFB8")
        fig.text(.5, .958, dataset, ha="center", va="center", fontsize=32, fontweight="bold", color="#23486B")
        fig.text(.5, .905, "Effectiveness vs. detectability  |  Isolation Forest  |  1% poisoning  |  Mean of seeds 42 and 43", ha="center", fontsize=17, color="#53616D")
        handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=colors[k], markeredgecolor="#20252B", markersize=11, label=v) for k, v in SELECTORS.items()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .226), ncol=4, frameon=False, fontsize=18, handletextpad=.45, columnspacing=1.4, labelspacing=.75)
        sample_handles = [Line2D([], [], marker=m, linestyle="none", markerfacecolor="#65737E" if k == "Random" else "none", markeredgecolor="#20252B", markeredgewidth=1.5, markersize=12, label=k) for k, m in MARKERS.items()]
        fig.legend(handles=sample_handles, loc="upper center", bbox_to_anchor=(.5, .106), ncol=2, frameon=False, fontsize=18, columnspacing=2.5, handletextpad=.6)
        fig.text(.5, .022, "* Severi-derived selectors. Points show exact means; no error bars or coordinate shifts.", ha="center", fontsize=13, color="#64707A")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas = fig.bbox
        for txt in [*fig.texts, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            bb = txt.get_window_extent(renderer)
            if not (bb.x0 >= -1 and bb.y0 >= -1 and bb.x1 <= canvas.width + 1 and bb.y1 <= canvas.height + 1):
                raise RuntimeError(f"Text outside figure: {txt.get_text()}")
        stem = args.output_dir / f"asr_vs_poison_recall_{slug}_1p_2seeds_presentation"
        if args.no_zoom:
            stem = stem.with_name(stem.name + "_no_zoom")
        for extension in ["png", "pdf", "svg"]:
            path = stem.with_suffix("." + extension)
            fig.savefig(path, dpi=360 if extension == "png" else 120)
            exports.append(str(path.resolve()))
        plt.close(fig)
        print(f"Exported {dataset}: 16 conditions, PNG 5760 x 3240, PDF and SVG")
    df.to_csv(args.output_dir / "plotted_values_2seeds.csv", index=False)
    (args.output_dir / "provenance.json").write_text(json.dumps({"input": str(args.input.resolve()), "seeds": [42, 43], "poison_rate": .01, "sanitizer": "isolation_forest", "coordinates": "exact means; no jitter", "inset_zoom": not args.no_zoom, "png_pixels": [5760, 3240], "exports": exports}, indent=2))


if __name__ == "__main__":
    main()
