#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def apply_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.size": 12,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def save_figure(path):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
OUTDIR = Path("results/step_3_program_scores")
OUTDIR.mkdir(parents=True, exist_ok=True)

ANGIO = [
    "VEGFA","KDR","FLT1","FLT4","ANGPT1","ANGPT2","TEK",
    "PECAM1","VWF","PDGFB","PDGFRA","PDGFRB","HIF1A","HIF3A"
]

EMT = [
    "VIM","CDH2","FN1","SNAI1","SNAI2","TWIST1","TWIST2",
    "ZEB1","ZEB2","ITGA5","ITGB1","MMP2","MMP9","CDH1"
]

def row_zscore(df):
    """
    Z-score each gene across samples.
    Handles zero-variance rows safely.
    """
    means = df.mean(axis=1)
    stds = df.std(axis=1, ddof=0)

    # avoid division by zero
    stds = stds.replace(0, np.nan)

    z = df.sub(means, axis=0).div(stds, axis=0)
    z = z.fillna(0.0)
    return z

def score_signature(rna, genes, label="signature"):
    keep = [g for g in genes if g in rna.index]

    print(f"{label}: requested={len(genes)}, found={len(keep)}")

    if len(keep) == 0:
        raise ValueError(f"No genes from {label} signature were found in RNA matrix.")

    x = rna.loc[keep].copy()
    x = row_zscore(x)

    return x.mean(axis=0)

def main():
    rna = pd.read_csv(RNA_FILE, index_col=0)

    # genes should be rows
    if rna.shape[0] < rna.shape[1]:
        rna = rna.T

    rna.index = rna.index.astype(str).str.upper()

    print("RNA shape:", rna.shape)
    print("First 5 genes:", list(rna.index[:5]))
    print("First 5 samples:", list(rna.columns[:5]))

    ang = score_signature(rna, ANGIO, label="ANGIO")
    emt = score_signature(rna, EMT, label="EMT")

    out = pd.DataFrame({
        "Angiogenesis_score": ang,
        "EMT_score": emt,
        "Interface_score": ang * emt
    })

    out.to_csv(OUTDIR / "program_scores.csv")
    print("Saved:", OUTDIR / "program_scores.csv")

if __name__ == "__main__":
    main()
