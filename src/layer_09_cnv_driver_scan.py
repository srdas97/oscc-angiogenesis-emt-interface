#!/usr/bin/env python3

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
CNV_FILE = "data_raw/xena/TCGA_HNSC_GISTIC2.tsv"
BRIDGE_FILE = "results/step_5_bridge_genes/top_300_bridge_genes.csv"

OUTDIR = Path("results/step_9_cnv")
OUTDIR.mkdir(parents=True, exist_ok=True)

RHO_CUTOFF = 0.20
PVALUE_CUTOFF = 0.05
FDR_CUTOFF = 0.10


def clean_gene(x):
    if pd.isna(x):
        return None
    return str(x).upper().split("|")[0].strip()


def main():
    print("Loading RNA...")
    rna = pd.read_csv(RNA_FILE, index_col=0)
    rna.index = rna.index.map(clean_gene)

    print("RNA shape:", rna.shape)

    print("Loading CNV...")
    cnv = pd.read_csv(CNV_FILE, sep="\t", index_col=0)
    cnv.index = cnv.index.map(clean_gene)

    print("CNV shape:", cnv.shape)

    print("Loading bridge genes...")
    bridge = pd.read_csv(BRIDGE_FILE)
    gene_col = "Gene" if "Gene" in bridge.columns else bridge.columns[0]
    bridge_genes = set(bridge[gene_col].map(clean_gene).dropna())

    common_genes = sorted(set(rna.index) & set(cnv.index) & bridge_genes)
    common_samples = sorted(set(rna.columns) & set(cnv.columns))

    print("Common bridge genes:", len(common_genes))
    print("Common samples:", len(common_samples))

    rows = []

    for gene in common_genes:
        x = pd.to_numeric(cnv.loc[gene, common_samples], errors="coerce")
        y = pd.to_numeric(rna.loc[gene, common_samples], errors="coerce")

        valid = x.notna() & y.notna()

        if valid.sum() < 20:
            continue

        if x[valid].nunique() < 2 or y[valid].nunique() < 3:
            continue

        rho, p = spearmanr(x[valid], y[valid])

        amp_freq = (x[valid] > 0).mean()
        del_freq = (x[valid] < 0).mean()

        rows.append({
            "Gene": gene,
            "CNV_expression_rho": rho,
            "pvalue": p,
            "Amplification_frequency": amp_freq,
            "Deletion_frequency": del_freq,
            "n_samples": int(valid.sum())
        })

    df = pd.DataFrame(rows)

    if df.empty:
        print("No CNV associations found.")
        df.to_csv(OUTDIR / "cnv_expression_associations.csv", index=False)
        df.to_csv(OUTDIR / "significant_cnv_drivers.csv", index=False)
        return

    df["FDR"] = multipletests(df["pvalue"], method="fdr_bh")[1]

    df = df.sort_values(["pvalue", "FDR"])

    sig = df[
        (df["pvalue"] < PVALUE_CUTOFF) &
        (df["CNV_expression_rho"].abs() > RHO_CUTOFF)
    ].copy()

    high_conf = df[
        (df["FDR"] < FDR_CUTOFF) &
        (df["CNV_expression_rho"].abs() > RHO_CUTOFF)
    ].copy()

    df.to_csv(OUTDIR / "cnv_expression_associations.csv", index=False)
    sig.to_csv(OUTDIR / "cnv_relaxed_drivers.csv", index=False)
    high_conf.to_csv(OUTDIR / "significant_cnv_drivers.csv", index=False)

    print("All CNV associations:", df.shape)
    print("Relaxed CNV drivers:", sig.shape)
    print("High-confidence CNV drivers:", high_conf.shape)

    print("\nTop CNV associations:")
    print(df.head(20))


if __name__ == "__main__":
    main()
