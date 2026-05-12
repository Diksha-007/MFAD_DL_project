"""
plot_deepfake_metrics.py
========================
Generates EER curves and bar charts for MFAD best-performing datasets.
Shows 2x2 subplot layout focusing on where MFAD beats individual agents.

Usage:
    python plot_deepfake_metrics.py --csv path/to/data.csv [--out ./deepfake_plots]
"""

import argparse
import os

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
    "llava":      "#f28e2b",    # Displayed as "vlm" in plots
    "geometry":   "#76b7b2",
    "npr":        "#59a14f",
    "freqnet":    "#b07aa1",
    "mfad":       "#000000",  # Black for emphasis
}

# Model display names (for plotting)
MODEL_DISPLAY_NAMES = {
    "biological": "biological",
    "llava": "vlm",              # Rename llava → vlm for display
}

# Agent models (exclude efnet, vlm, fused, metadata)
AGENT_MODELS = ["biological", "llava", "geometry", "npr", "freqnet"]
MFAD_MODEL = "mfad"


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    """Load and prepare CSV data."""
    df = pd.read_csv(csv_path, quotechar='"')
    df.columns = df.columns.str.strip()
    
    # Keep only binary classification rows
    df = df[df["kind"] == "binary"].copy()
    
    # Coerce metric columns to numeric
    numeric_cols = ["eer", "roc_auc", "f1", "pr_auc", "balanced_accuracy", "mcc", "brier"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    
    return df


def get_mfad_score(df: pd.DataFrame, dataset: str) -> float:
    """Get MFAD EER score for sorting (lower is better)."""
    sub = df[df["dataset"] == dataset]
    mfad_row = sub[sub["model"] == MFAD_MODEL]
    if mfad_row.empty or pd.isna(mfad_row["eer"].values[0]):
        return float('inf')
    return float(mfad_row["eer"].values[0])


def plot_dataset_2x2_grid(df: pd.DataFrame, datasets: list, start_idx: int, 
                          out_dir: str, grid_num: int) -> str:
    """
    Create a 2x2 grid showing 4 datasets with EER, ROC AUC, F1, PR AUC.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    fig.suptitle(f"MFAD Performance — Datasets {start_idx+1} to {start_idx+4}"
                 f"(Grid {grid_num})", 
                 fontsize=15, fontweight="bold", y=0.995)
    
    axes_flat = axes.flatten()
    
    for subplot_idx, dataset in enumerate(datasets[:4]):
        if subplot_idx >= len(datasets):
            break
            
        ax = axes_flat[subplot_idx]
        sub = df[df["dataset"] == dataset]
        
        if sub.empty:
            continue
        
        # Get models in order: MFAD first, then agents
        all_models = [MFAD_MODEL] + AGENT_MODELS
        models = [m for m in all_models if m in sub["model"].unique()]
        
        # Display names for models
        display_names = []
        for m in models:
            if m in MODEL_DISPLAY_NAMES:
                display_names.append(MODEL_DISPLAY_NAMES[m])
            else:
                display_names.append(m)
        
        # Prepare data for all metrics
        x = np.arange(len(models))
        width = 0.2
        
        eer_vals = []
        roc_vals = []
        f1_vals = []
        pr_vals = []
        
        for m in models:
            row = sub[sub["model"] == m]
            if row.empty:
                eer_vals.append(np.nan)
                roc_vals.append(np.nan)
                f1_vals.append(np.nan)
                pr_vals.append(np.nan)
            else:
                eer_vals.append(float(row["eer"].values[0]) if pd.notna(row["eer"].values[0]) else np.nan)
                roc_vals.append(float(row["roc_auc"].values[0]) if pd.notna(row["roc_auc"].values[0]) else np.nan)
                f1_vals.append(float(row["f1"].values[0]) if pd.notna(row["f1"].values[0]) else np.nan)
                pr_vals.append(float(row["pr_auc"].values[0]) if pd.notna(row["pr_auc"].values[0]) else np.nan)
        
        # Normalize EER to 0-1 range for comparison (invert since lower is better)
        eer_normalized = [1 - min(v, 0.5) / 0.5 if not np.isnan(v) else np.nan for v in eer_vals]
        
        # Plot grouped bars
        bars1 = ax.bar(x - 1.5*width, eer_normalized, width, label='EER (normalized)', 
                      color='#ff7f0e', alpha=0.8)
        bars2 = ax.bar(x - 0.5*width, roc_vals, width, label='ROC AUC',
                      color='#2ca02c', alpha=0.8)
        bars3 = ax.bar(x + 0.5*width, f1_vals, width, label='F1 Score',
                      color='#d62728', alpha=0.8)
        bars4 = ax.bar(x + 1.5*width, pr_vals, width, label='PR AUC',
                      color='#9467bd', alpha=0.8)
        
        # Highlight MFAD bars with thicker edge
        mfad_idx = models.index(MFAD_MODEL) if MFAD_MODEL in models else None
        if mfad_idx is not None:
            for bars in [bars1, bars2, bars3, bars4]:
                bars[mfad_idx].set_linewidth(2.5)
                bars[mfad_idx].set_edgecolor('#000000')
        
        # Get MFAD EER for title
        mfad_eer = eer_vals[mfad_idx] if mfad_idx is not None else None
        mfad_eer_str = f"{mfad_eer:.4f}" if mfad_eer is not None else "N/A"
        
        ax.set_title(f"{dataset}\n(MFAD EER: {mfad_eer_str})", 
                    fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
    
    # Hide unused subplots
    for idx in range(4, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    # Save
    filename = f"mfad_grid_{grid_num:02d}_datasets.png"
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot MFAD performance on all datasets in decreasing order (2x2 grids).")
    parser.add_argument("--csv", default="evaluation_results.csv",
                       help="Path to CSV data file. Default: evaluation_results.csv")
    parser.add_argument("--out", default="deepfake_plots",
                       help="Output folder. Default: ./deepfake_plots")
    args = parser.parse_args()
    
    os.makedirs(args.out, exist_ok=True)
    print(f"\n📂  Output folder : {os.path.abspath(args.out)}")
    
    print(f"📄  Loading data  : {args.csv}")
    df = load_data(args.csv)
    
    # Get all datasets where MFAD exists
    all_datasets = df[df["model"] == MFAD_MODEL]["dataset"].unique()
    print(f"    → Found {len(all_datasets)} datasets with MFAD results\n")
    
    # Sort datasets by MFAD EER (best to worst)
    print("🎯  Sorting datasets by MFAD performance (EER)...\n")
    sorted_datasets = sorted(all_datasets, key=lambda ds: get_mfad_score(df, ds))
    
    # Print ranking
    print("Datasets ranked by MFAD EER (lower is better):")
    print("=" * 70)
    for rank, ds in enumerate(sorted_datasets[:10], 1):
        score = get_mfad_score(df, ds)
        print(f"  {rank:2d}. {ds:40s} EER: {score:.4f}")
    if len(sorted_datasets) > 10:
        print(f"  ... and {len(sorted_datasets) - 10} more")
    print("=" * 70 + "\n")
    
    # Create 2x2 grids
    print("📊  Creating 2x2 grid plots...\n")
    grid_num = 1
    for i in range(0, len(sorted_datasets), 4):
        batch = sorted_datasets[i:i+4]
        path = plot_dataset_2x2_grid(df, batch, i, args.out, grid_num)
        print(f"  ✅  Grid {grid_num:02d}  →  mfad_grid_{grid_num:02d}_datasets.png")
        grid_num += 1
    
    print(f"\n🎉  Done! All plots saved to: {os.path.abspath(args.out)}\n")


if __name__ == "__main__":
    main()