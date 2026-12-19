#!/usr/bin/env python3

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

CORR_FILE = "results/step_6_mirna/mirna_bridge_correlations.csv"
OUTFILE = "results/step_6_mirna/Figure_6B_miRNA_bridge_heatmap.png"

def main():
    print("Loading correlation file...")
    df = pd.read_csv(CORR_FILE)

    # Use correct column name
    df = df[(df["Spearman_r"] < -0.3) & (df["FDR"] < 0.05)]

    if df.shape[0] == 0:
        print("No significant negative correlations found.")
        return

    # Pivot table for heatmap
    heat = df.pivot_table(
        index="miRNA",
        columns="Gene",
        values="Spearman_r"
    )

    # Optional: keep top 20 miRNAs by strongest signal
    heat = heat.loc[heat.abs().mean(axis=1).sort_values(ascending=False).head(20).index]

    plt.figure(figsize=(12, 6))
    sns.heatmap(
        heat,
        cmap="coolwarm",
        center=0,
        xticklabels=False
    )

    plt.title("miRNA–Bridge Gene Negative Correlations")
    plt.tight_layout()
    plt.savefig(OUTFILE, dpi=300)
    plt.close()

    print("6B Heatmap COMPLETE")
    print("Saved →", OUTFILE)


if __name__ == "__main__":
    main()
