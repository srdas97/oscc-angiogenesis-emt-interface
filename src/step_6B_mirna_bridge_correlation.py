#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from pathlib import Path

# -----------------------------
# File paths
# -----------------------------
MIRNA_FILE = "data_processed_new/tcga_mirna_oscc.csv"
RNA_FILE = "data_processed_new/tcga_rna_oscc_clean.csv"
BRIDGE_FILE = "results/step_5_bridge_genes/bridge_genes_filtered.csv"

OUTDIR = Path("results/step_6_mirna")
OUTDIR.mkdir(parents=True, exist_ok=True)

MIN_UNIQUE = 5


def collapse_duplicates(df):
    """Collapse duplicated row names by mean."""
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()
    return df


def main():
    print("Loading miRNA...")
    mirna = pd.read_csv(MIRNA_FILE, index_col=0)

    print("Loading RNA...")
    rna = pd.read_csv(RNA_FILE, index_col=0)

    print("Loading bridge genes...")
    bridge = pd.read_csv(BRIDGE_FILE)

    # --------------------------------------------------
    # FIX 1: Ensure RNA is genes x samples
    # --------------------------------------------------
    # If index is numeric (expression values), matrix is flipped
    if not isinstance(rna.index[0], str):
        print("Transposing RNA matrix (genes were columns)...")
        rna = rna.T

    # Clean gene names
    rna.index = rna.index.astype(str)
    rna.index = rna.index.str.split("|").str[0]
    rna.index = rna.index.str.upper()

    # Clean bridge gene names
    bridge["Gene"] = bridge["Gene"].astype(str).str.upper()
    bridge_genes = set(bridge["Gene"])

    # Collapse duplicates
    mirna = collapse_duplicates(mirna)
    rna = collapse_duplicates(rna)

    # Keep only bridge genes in RNA
    rna = rna.loc[rna.index.intersection(bridge_genes)]

    print("Bridge genes used:", rna.shape[0])

    # --------------------------------------------------
    # FIX 2: Align samples
    # --------------------------------------------------
    common_samples = mirna.columns.intersection(rna.columns)

    mirna = mirna[common_samples]
    rna = rna[common_samples]

    print("Common samples:", len(common_samples))

    if rna.shape[0] == 0:
        print("No overlapping bridge genes found. Exiting safely.")
        return

    results = []

    print("Computing miRNA–bridge gene correlations...")

    for mir in mirna.index:
        x = mirna.loc[mir]

        if x.nunique() < MIN_UNIQUE:
            continue

        for gene in rna.index:
            g = rna.loc[gene]

            if g.nunique() < MIN_UNIQUE:
                continue

            rho, p = spearmanr(x, g)

            if np.isnan(rho):
                continue

            results.append([mir, gene, rho, p])

    if len(results) == 0:
        print("No valid correlations computed. Exiting safely.")
        return

    res = pd.DataFrame(
        results,
        columns=["miRNA", "Gene", "Spearman_r", "pvalue"]
    )

    print("Total pairs computed:", res.shape[0])

    # --------------------------------------------------
    # FDR correction
    # --------------------------------------------------
    res["FDR"] = multipletests(res["pvalue"], method="fdr_bh")[1]

    # Save results
    res.to_csv(OUTDIR / "mirna_bridge_correlations.csv", index=False)

    print("6B COMPLETE")
    print("Saved → results/step_6_mirna/mirna_bridge_correlations.csv")


if __name__ == "__main__":
    main()
