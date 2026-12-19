#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from pathlib import Path

MIRNA_FILE = "data_processed_new/tcga_mirna_oscc.csv"
SCORE_FILE = "results/step_3_program_scores/program_scores.csv"

OUTDIR = Path("results/step_6_mirna")
OUTDIR.mkdir(exist_ok=True, parents=True)

MIN_UNIQUE = 5


def collapse_duplicates(df):
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()
    return df


def main():
    print("Loading miRNA expression...")
    mirna = pd.read_csv(MIRNA_FILE, index_col=0)

    print("Loading program scores...")
    scores = pd.read_csv(SCORE_FILE, index_col=0)

    # Collapse duplicate miRNAs
    mirna = collapse_duplicates(mirna)

    # Align samples
    common = mirna.columns.intersection(scores.index)
    mirna = mirna[common]
    scores = scores.loc[common]

    print("Common samples:", len(common))

    angio = scores["Angiogenesis_score"]
    emt = scores["EMT_score"]

    results = []

    print("Computing correlations...")

    for m in mirna.index:
        x = mirna.loc[m]

        # Ensure it's a Series
        if isinstance(x, pd.DataFrame):
            x = x.mean(axis=0)

        if x.nunique() < MIN_UNIQUE:
            continue

        r_angio, p_angio = spearmanr(x, angio)
        r_emt, p_emt = spearmanr(x, emt)

        if np.isnan(r_angio):
            continue

        results.append([
            m,
            r_angio,
            p_angio,
            r_emt,
            p_emt
        ])

    if len(results) == 0:
        print("No valid correlations found.")
        return

    res = pd.DataFrame(
        results,
        columns=[
            "miRNA",
            "Angio_r",
            "Angio_p",
            "EMT_r",
            "EMT_p"
        ]
    )

    # FDR correction
    res["Angio_FDR"] = multipletests(res["Angio_p"], method="fdr_bh")[1]
    res["EMT_FDR"] = multipletests(res["EMT_p"], method="fdr_bh")[1]

    res.to_csv(OUTDIR / "mirna_program_correlations.csv", index=False)

    # Scatter plot
    plt.figure(figsize=(7,7))
    plt.scatter(res["Angio_r"], res["EMT_r"], alpha=0.6)

    plt.axhline(0, linestyle="--", color="black")
    plt.axvline(0, linestyle="--", color="black")

    plt.xlabel("Correlation with Angiogenesis")
    plt.ylabel("Correlation with EMT")
    plt.title("miRNA–Program Coupling")

    plt.tight_layout()
    plt.savefig(OUTDIR / "Figure_6D_miRNA_program_coupling.png", dpi=300)
    plt.close()

    print("6D COMPLETE")
    print("Saved → mirna_program_correlations.csv")
    print("Saved → Figure_6D_miRNA_program_coupling.png")


if __name__ == "__main__":
    main()
