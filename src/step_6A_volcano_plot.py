#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

INFILE = "results/step_6_mirna/mirna_DE_HH_vs_LL.csv"
OUTDIR = Path("results/step_6_mirna")

def main():
    df = pd.read_csv(INFILE)

    # Clean accidental index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Define correct columns
    fccol = "log2FC_HH_vs_LL"
    pcol = "pvalue"
    fdrcol = "FDR"

    df["-log10(p)"] = -np.log10(df[pcol] + 1e-300)

    # Significance thresholds
    sig = (abs(df[fccol]) > 1) & (df[fdrcol] < 0.05)

    plt.figure(figsize=(7,6))

    # Non-significant
    plt.scatter(
        df.loc[~sig, fccol],
        df.loc[~sig, "-log10(p)"],
        color="lightgray",
        alpha=0.6,
        s=20
    )

    # Significant
    plt.scatter(
        df.loc[sig, fccol],
        df.loc[sig, "-log10(p)"],
        color="red",
        alpha=0.8,
        s=25
    )

    # Threshold lines
    plt.axvline(1, linestyle="--", color="black")
    plt.axvline(-1, linestyle="--", color="black")
    plt.axhline(-np.log10(0.05), linestyle="--", color="black")

    plt.xlabel("log2 Fold Change (HH vs LL)")
    plt.ylabel("-log10(p-value)")
    plt.title("miRNA Differential Expression: HH vs LL")

    plt.tight_layout()
    plt.savefig(OUTDIR / "Figure_6A_miRNA_volcano.png", dpi=300)
    plt.close()

    print("6A COMPLETE")
    print("Saved → Figure_6A_miRNA_volcano.png")

if __name__ == "__main__":
    main()
