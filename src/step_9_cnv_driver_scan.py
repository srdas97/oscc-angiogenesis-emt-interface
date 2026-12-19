#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from pathlib import Path

# ==============================
# FILE PATHS
# ==============================

CNV_FILE = "data_raw/xena/TCGA_HNSC_GISTIC2.tsv"
RNA_FILE = "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv"
BRIDGE_FILE = "results/step_5_bridge_genes/bridge_genes_filtered.csv"

OUTDIR = Path("results/step_9_cnv")
OUTDIR.mkdir(parents=True, exist_ok=True)

# ==============================
# MAIN
# ==============================

def main():

    print("Loading CNV matrix...")
    cnv = pd.read_csv(CNV_FILE, sep="\t", index_col=0)

    print("Loading RNA expression...")
    rna = pd.read_csv(RNA_FILE, sep="\t", index_col=0)

    print("Loading bridge genes...")
    bridge = pd.read_csv(BRIDGE_FILE)
    bridge_genes = set(bridge["Gene"])

    # -------------------------------------------------
    # Harmonize TCGA barcodes (first 15 characters)
    # -------------------------------------------------
    cnv.columns = [c[:15] for c in cnv.columns]
    rna.columns = [c[:15] for c in rna.columns]

    # Remove duplicated columns if any
    cnv = cnv.loc[:, ~pd.Index(cnv.columns).duplicated()]
    rna = rna.loc[:, ~pd.Index(rna.columns).duplicated()]

    # -------------------------------------------------
    # Ensure gene orientation is correct
    # -------------------------------------------------
    if not set(bridge_genes).intersection(cnv.index):
        print("Transposing CNV matrix (genes were columns)...")
        cnv = cnv.T

    # Keep only bridge genes present in CNV
    genes = list(set(cnv.index).intersection(bridge_genes))
    print("Bridge genes with CNV data:", len(genes))

    if len(genes) == 0:
        print("No overlapping genes found. Exiting.")
        return

    # Align samples
    common_samples = list(set(cnv.columns).intersection(rna.columns))
    print("Common samples:", len(common_samples))

    if len(common_samples) == 0:
        print("No overlapping samples found. Check barcode formatting.")
        return

    cnv = cnv[common_samples]
    rna = rna[common_samples]

    results = []

    print("Testing CNV-expression associations...")

    for gene in genes:

        if gene not in rna.index:
            continue

        cnv_vec = cnv.loc[gene]
        expr_vec = rna.loc[gene]

        # Require CNV variation
        if cnv_vec.nunique() < 2:
            continue

        rho, p = spearmanr(cnv_vec, expr_vec)

        if np.isnan(rho) or np.isnan(p):
            continue

        amp_freq = (cnv_vec >= 1).mean()
        del_freq = (cnv_vec <= -1).mean()

        results.append([
            gene,
            rho,
            p,
            amp_freq,
            del_freq
        ])

    if len(results) == 0:
        print("No genes passed minimal variation filter.")
        return

    res = pd.DataFrame(results, columns=[
        "Gene",
        "CNV_expression_rho",
        "pvalue",
        "Amplification_frequency",
        "Deletion_frequency"
    ])

    # Multiple testing correction
    res["FDR"] = multipletests(res["pvalue"], method="fdr_bh")[1]

    # Sort by FDR then effect size
    res = res.sort_values(["FDR", "CNV_expression_rho"], ascending=[True, False])

    res.to_csv(OUTDIR / "cnv_expression_associations.csv", index=False)

    # Define biologically meaningful drivers
    drivers = res[
        (res["FDR"] < 0.1) &
        (abs(res["CNV_expression_rho"]) > 0.2)
    ]

    drivers.to_csv(OUTDIR / "significant_cnv_drivers.csv", index=False)

    print("\n✅ Layer 9 COMPLETE")
    print("Total genes tested:", len(res))
    print("Significant CNV drivers:", len(drivers))
    print("Results saved to:", OUTDIR)


if __name__ == "__main__":
    main()
