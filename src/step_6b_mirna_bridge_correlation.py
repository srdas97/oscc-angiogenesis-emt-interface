#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

MIRNA_FILE  = "data_processed/tcga_mirna.csv"
RNA_FILE    = "data_processed_new/tcga_rna_oscc.csv"
BRIDGE_FILE = "results/step_5_bridge_genes/bridge_genes.csv"

OUTDIR = Path("results/step_6_mirna")
OUTDIR.mkdir(parents=True, exist_ok=True)

MIN_UNIQUE = 3

def bh_fdr(pvals):
    pvals = np.array(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]

    fdr = ranked * n / (np.arange(1, n + 1))
    fdr = np.minimum.accumulate(fdr[::-1])[::-1]
    fdr[fdr > 1] = 1

    out = np.empty(n)
    out[order] = fdr
    return out

def main():
    print("Loading miRNA expression...")
    mirna = pd.read_csv(MIRNA_FILE, index_col=0)

    print("Loading RNA expression...")
    rna = pd.read_csv(RNA_FILE, index_col=0)

    print("Loading bridge genes...")
    bridge = pd.read_csv(BRIDGE_FILE)
    bridge_genes = set(bridge["Gene"])

    # Keep only bridge genes
    rna = rna.loc[rna.index.intersection(bridge_genes)]

    # Match samples
    common_samples = mirna.columns.intersection(rna.columns)
    mirna = mirna[common_samples]
    rna = rna[common_samples]

    print(f"Common samples: {len(common_samples)}")
    print("Computing miRNA–gene correlations...")

    results = []

    for mir in mirna.index:
        m = mirna.loc[mir].astype(float).dropna()

        if m.nunique() < MIN_UNIQUE:
            continue

        for gene in rna.index:
            g = rna.loc[gene].astype(float).dropna()

            # Align samples explicitly
            common = m.index.intersection(g.index)
            if len(common) < MIN_UNIQUE:
                continue

            m_vec = m.loc[common].values
            g_vec = g.loc[common].values

            if len(np.unique(g_vec)) < MIN_UNIQUE:
                continue

            r, p = spearmanr(m_vec, g_vec)
            if np.isnan(r):
                continue

            results.append([mir, gene, r, p])

    df = pd.DataFrame(
        results,
        columns=["miRNA", "Gene", "SpearmanR", "pvalue"]
    )

    print("Applying FDR correction...")
    df["FDR"] = bh_fdr(df["pvalue"].values)

    df = df.sort_values("FDR")
    df.to_csv(OUTDIR / "mirna_bridge_correlations.csv", index=False)

    print("STEP 6B COMPLETE")
    print(f"Saved → {OUTDIR}/mirna_bridge_correlations.csv")
    print("Significant links (FDR < 0.05):", (df["FDR"] < 0.05).sum())

if __name__ == "__main__":
    main()
