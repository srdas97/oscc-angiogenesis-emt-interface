#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INFILE = "results/step_6_mirna/mirna_DE_HH_vs_LL.csv"
OUTDIR = Path("results/step_6_mirna")
OUTDIR.mkdir(exist_ok=True, parents=True)

TOP_N = 10

def main():
    print("Loading miRNA differential results...")
    df = pd.read_csv(INFILE)

    # Remove unnamed column if present
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Sort by FDR significance
    df = df.sort_values("FDR")

    # Select top up and top down
    top_up = df[df["log2FC_HH_vs_LL"] > 0].head(TOP_N)
    top_down = df[df["log2FC_HH_vs_LL"] < 0].head(TOP_N)

    plot_df = pd.concat([top_up, top_down])

    # Plot
    plt.figure(figsize=(10,6))
    colors = ["red" if x > 0 else "blue" for x in plot_df["log2FC_HH_vs_LL"]]

    plt.barh(
        plot_df["miRNA"],
        plot_df["log2FC_HH_vs_LL"],
        color=colors
    )

    plt.axvline(0, linestyle="--", color="black")
    plt.xlabel("log2 Fold Change (HH vs LL)")
    plt.title("Top Differential miRNAs (HH vs LL)")
    plt.tight_layout()

    plt.savefig(OUTDIR / "Figure_6C_top_miRNAs_HH_vs_LL.png", dpi=300)
    plt.close()

    print("6C COMPLETE")
    print("Saved → Figure_6C_top_miRNAs_HH_vs_LL.png")

if __name__ == "__main__":
    main()
