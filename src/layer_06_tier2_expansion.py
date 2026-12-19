#!/usr/bin/env python3
import pandas as pd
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

INFILE = "results/step_5_bridge_genes/gene_program_correlations_full.csv"
OUTDIR = Path("results/step_5_bridge_genes")
OUTDIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(INFILE)

    print("Input shape:", df.shape)

    filt = df[
        (df["Same_direction"] == True) &
        (df["Angio_p"] < 1e-4) &
        (df["EMT_p"] < 1e-4) &
        (df["Angio_r"].abs() > 0.40) &
        (df["EMT_r"].abs() > 0.40)
    ].copy()

    filt["Mean_abs_r"] = (filt["Angio_r"].abs() + filt["EMT_r"].abs()) / 2.0
    filt = filt.sort_values("Mean_abs_r", ascending=False)

    top300 = filt.head(300).copy()
    top100 = filt.head(100).copy()

    filt.to_csv(OUTDIR / "bridge_genes_filtered_strict.csv", index=False)
    top300.to_csv(OUTDIR / "top_300_bridge_genes.csv", index=False)
    top100.to_csv(OUTDIR / "top_100_bridge_genes.csv", index=False)
    top300[["Gene"]].to_csv(OUTDIR / "top_300_bridge_genes.txt", index=False, header=False)

    print("Strict filtered genes:", filt.shape[0])
    print("Saved:", OUTDIR / "bridge_genes_filtered_strict.csv")
    print("Saved:", OUTDIR / "top_300_bridge_genes.csv")
    print("Saved:", OUTDIR / "top_100_bridge_genes.csv")
    print("Saved:", OUTDIR / "top_300_bridge_genes.txt")

if __name__ == "__main__":
    main()
