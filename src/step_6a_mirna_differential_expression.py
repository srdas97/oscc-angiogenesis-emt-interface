#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from pathlib import Path

MIRNA_FILE = "data_processed/tcga_mirna.csv"
GROUP_FILE = "results/step_4_angio_emt/sample_quadrant_assignments.csv"
OUTDIR = Path("results/step_6_mirna")
OUTDIR.mkdir(parents=True, exist_ok=True)

def bh_fdr(pvals):
    """
    Benjamini-Hochberg FDR correction
    """
    pvals = np.array(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked_pvals = pvals[order]

    fdr = ranked_pvals * n / (np.arange(1, n + 1))
    fdr = np.minimum.accumulate(fdr[::-1])[::-1]
    fdr[fdr > 1] = 1

    out = np.empty(n)
    out[order] = fdr
    return out

def main():
    print("Loading miRNA expression...")
    mirna = pd.read_csv(MIRNA_FILE, index_col=0)

    print("Loading Angio–EMT group assignments...")
    groups = pd.read_csv(GROUP_FILE, index_col=0)

    # Keep HH vs LL only
    groups = groups[groups["Angio_EMT_Group"].isin(["HH", "LL"])]

    common_samples = mirna.columns.intersection(groups.index)
    mirna = mirna[common_samples]
    groups = groups.loc[common_samples]

    hh = groups.index[groups["Angio_EMT_Group"] == "HH"]
    ll = groups.index[groups["Angio_EMT_Group"] == "LL"]

    results = []

    print("Running differential expression (HH vs LL)...")
    for mir in mirna.index:
        x_hh = mirna.loc[mir, hh]
        x_ll = mirna.loc[mir, ll]

        if x_hh.nunique() < 3 or x_ll.nunique() < 3:
            continue

        stat, p = mannwhitneyu(x_hh, x_ll, alternative="two-sided")
        log2fc = np.log2(x_hh.mean() + 1) - np.log2(x_ll.mean() + 1)

        results.append([mir, log2fc, p])

    df = pd.DataFrame(results, columns=["miRNA", "log2FC_HH_vs_LL", "pvalue"])

    print("Applying Benjamini–Hochberg FDR...")
    df["FDR"] = bh_fdr(df["pvalue"].values)

    df = df.sort_values("FDR")
    df.to_csv(OUTDIR / "mirna_DE_HH_vs_LL.csv")

    print("STEP 6A COMPLETE")
    print(f"Saved → {OUTDIR}/mirna_DE_HH_vs_LL.csv")

if __name__ == "__main__":
    main()
