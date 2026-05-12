"""
plot_deepfake_metrics.py
========================
Generates one figure per metric (EER, ROC AUC, F1, PR AUC).
Each figure contains one subplot per dataset (binary rows only),
arranged in an auto grid. Each subplot is a grouped bar chart
with one bar per model, colour-coded consistently.

Usage:
    python plot_deepfake_metrics.py --csv path/to/data.csv [--out ./deepfake_plots]
"""

import argparse
import math
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


# ── Configuration ──────────────────────────────────────────────────────────────

# Consistent colour per model
MODEL_COLORS = {
    "biological": "#4e79a7",
    "llava":      "#f28e2b",
    "efnet":      "#e15759",
    "geometry":   "#76b7b2",
    "npr":        "#59a14f",
    "fused":      "#edc948",
    "freqnet":    "#b07aa1",
    "vlm":        "#ff9da7",
    "metadata":   "#9c755f",
    "mfad":       "#bab0ac",
}

# Metrics to plot: key → (csv_column, display_label, y_limits, reference_line, lower_is_better)
METRICS = {
    "EER": (
        "eer",
        "Equal Error Rate  (↓ lower is better)",
        (0.0, 0.65),
        0.5,          # chance reference
        True,
    ),
    "ROC_AUC": (
        "roc_auc",
        "ROC AUC  (↑ higher is better)",
        (0.0, 1.05),
        0.5,          # chance reference
        False,
    ),
    "F1": (
        "f1",
        "F1 Score  (↑ higher is better)",
        (0.0, 1.05),
        None,
        False,
    ),
    "PR_AUC": (
        "pr_auc",
        "PR AUC  (↑ higher is better)",
        (0.0, 1.05),
        None,
        False,
    ),
}

# Human-readable dataset names (long CSV names → short plot titles)
DATASET_LABELS = {
    "celebA-HQ_10K,Flickr-Faces-HQ_10K,100KFake_10K,thispersondoesntexists_10K": "FaceHQ Pool",
    "original,FaceSwap":          "FF++ FaceSwap",
    "original,FaceShifter":       "FF++ FaceShifter",
    "original,Face2Face":         "FF++ Face2Face",
    "original,Deepfakes":         "FF++ Deepfakes",
    "original,DeepFakeDetection": "FF++ DeepFakeDetection",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def pretty_dataset(name: str) -> str:
    return DATASET_LABELS.get(name, name)


def grid_shape(n: int):
    """Return (rows, cols) for an approximately square grid."""
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    return rows, cols


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, quotechar='"')
    df.columns = df.columns.str.strip()

    # Keep only binary classification rows
    df = df[df["kind"] == "binary"].copy()

    # Coerce metric columns to numeric (handles 'inf', '', NaN)
    numeric_cols = ["eer", "roc_auc", "f1", "pr_auc",
                    "balanced_accuracy", "mcc", "brier"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["dataset_label"] = df["dataset"].apply(pretty_dataset)
    return df


# ── Core plot function ─────────────────────────────────────────────────────────

def plot_metric(df: pd.DataFrame, metric_key: str, out_dir: str) -> str:
    col, ylabel, ylim, ref_line, lower_better = METRICS[metric_key]

    # Ordered list of models present in data, preserve colour-map order
    all_models  = list(MODEL_COLORS.keys())
    models      = [m for m in all_models if m in df["model"].unique()]
    n_models    = len(models)

    # Datasets sorted alphabetically for consistency
    datasets    = sorted(df["dataset_label"].unique())
    n_datasets  = len(datasets)

    rows, cols  = grid_shape(n_datasets)
    bar_width   = 0.72
    x           = np.arange(n_models)

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(cols * 4.6, rows * 3.8),
        constrained_layout=True,
    )
    fig.suptitle(
        f"{ylabel}  —  per Dataset & Model",
        fontsize=14, fontweight="bold", y=1.01,
    )

    # Flatten axes array safely
    axes_flat = np.array(axes).flatten() if n_datasets > 1 else np.array([axes])

    for idx, ds in enumerate(datasets):
        ax  = axes_flat[idx]
        sub = df[df["dataset_label"] == ds]

        vals   = []
        colors = []
        for m in models:
            row = sub[sub["model"] == m]
            if row.empty or pd.isna(row[col].values[0]):
                vals.append(np.nan)
            else:
                vals.append(float(row[col].values[0]))
            colors.append(MODEL_COLORS[m])

        # Draw bars (skip NaN — draw a hatched placeholder)
        for xi, (v, c) in enumerate(zip(vals, colors)):
            if np.isnan(v):
                ax.bar(xi, ylim[1] * 0.05, width=bar_width,
                       color="#dddddd", edgecolor="#aaaaaa",
                       hatch="//", linewidth=0.5, zorder=3)
            else:
                bar = ax.bar(xi, v, width=bar_width, color=c,
                             edgecolor="white", linewidth=0.6, zorder=3)
                # Value label above bar
                label_y = v + (ylim[1] - ylim[0]) * 0.013
                if label_y > ylim[1] * 0.97:
                    label_y = v - (ylim[1] - ylim[0]) * 0.04
                    va = "top"
                else:
                    va = "bottom"
                ax.text(xi, label_y, f"{v:.2f}",
                        ha="center", va=va, fontsize=6.0,
                        color="#222222", fontweight="bold", zorder=5)

        # Reference line (e.g. chance level)
        if ref_line is not None:
            ax.axhline(ref_line, color="#cc0000", linewidth=1.3,
                       linestyle="--", zorder=4, alpha=0.8)
            ax.text(n_models - 0.5, ref_line + (ylim[1] - ylim[0]) * 0.015,
                    f"chance={ref_line}", color="#cc0000",
                    fontsize=6.5, ha="right", va="bottom")

        # Axes formatting
        title_str = textwrap.fill(ds, width=24)
        ax.set_title(title_str, fontsize=9, fontweight="bold", pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=38, ha="right", fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(col.upper(), fontsize=8, labelpad=3)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.7, alpha=0.55, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7.5)

        # Subtle background tint: green for good side
        if lower_better:
            ax.axhspan(ylim[0], ref_line if ref_line else ylim[1] * 0.3,
                       color="#e8f5e9", alpha=0.25, zorder=0)
        else:
            ax.axhspan(ref_line if ref_line else ylim[1] * 0.7, ylim[1],
                       color="#e8f5e9", alpha=0.25, zorder=0)

    # Hide unused subplot slots
    for idx in range(n_datasets, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Shared legend at bottom
    legend_handles = [
        mpatches.Patch(facecolor=MODEL_COLORS[m], edgecolor="white",
                       linewidth=0.6, label=m)
        for m in models
    ]
    if ref_line is not None:
        legend_handles.append(
            plt.Line2D([0], [0], color="#cc0000", linewidth=1.5,
                       linestyle="--", label=f"Chance ({ref_line})")
        )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(len(legend_handles), 6),
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.045),
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
    )

    # Save
    filename = f"{metric_key.lower()}_per_dataset.png"
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    return path


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot EER / ROC AUC / F1 / PR AUC grouped bar charts per dataset.")
    parser.add_argument("--csv", required=True, help="Path to the CSV data file.")
    parser.add_argument("--out", default="deepfake_plots",
                        help="Output folder (created if absent). Default: ./deepfake_plots")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"\n📂  Output folder : {os.path.abspath(args.out)}")

    print(f"📄  Loading data  : {args.csv}")
    df = load_data(args.csv)
    print(f"    → {len(df)} binary rows, "
          f"{df['dataset_label'].nunique()} datasets, "
          f"{df['model'].nunique()} models\n")

    for metric_key in METRICS:
        col = METRICS[metric_key][0]
        available = df[col].notna().sum()
        if available == 0:
            print(f"  ⚠  Skipping {metric_key} — no valid values found.")
            continue
        path = plot_metric(df, metric_key, args.out)
        print(f"  ✅  {metric_key:10s}  →  {os.path.basename(path)}")

    print(f"\n🎉  Done! All plots saved to: {os.path.abspath(args.out)}\n")


if __name__ == "__main__":
    main()