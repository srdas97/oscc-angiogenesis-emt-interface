#!/usr/bin/env python3
"""
Step 3 — Program scores (Angiogenesis, EMT, InterfaceScore)
FINAL version (robust to TCGA RNA format)

Input:
- data_processed_new/tcga_rna_oscc.csv  (genes × samples, gene symbols as first column)

Output:
- results/program_scores_oscc.csv
"""

import os
import pandas as pd
import numpy as np


# ---------------------------
# Hallmark gene sets (curated)
# ---------------------------
ANGIO_GENES = [
    "VEGFA","VEGFB","VEGFC","KDR","FLT1","FLT4",
    "ANGPT1","ANGPT2","TEK","PDGFB","PDGFRA",
    "PDGFRB","HIF1A","HIF1AN","NOS3","FGF2"
]

EMT_GENES = [
    "VIM","CDH2","SNAI1","SNAI2","TWIST1","TWIST2",
    "ZEB1","ZEB2","FN1","ITGA5","ITGAV",
    "COL1A1","COL1A2","COL3A1","MMP2","MMP9"
]


# ---------------------------
# Utilities
# ---------------------------
def zscore(df):
    return (df - df.mean()) / (df.std(ddof=0) + 1e-9)


def prepare_rna_matrix(path):
    """
    Load RNA matrix and enforce:
    - gene symbols as index
    - samples as columns
    """
    rna = pd.read_csv(path)

    # Drop unnamed junk columns
    rna = rna.drop(
        columns=[c for c in rna.columns if c.lower().startswith("unnamed")],
        errors="ignore"
    )

    # Assume first column is gene symbol
    gene_col = rna.columns[0]

    rna = rna.set_index(gene_col)
    rna.index = rna.index.astype(str).str.upper().str.strip()

    return rna


# ---------------------------
# Main
# ---------------------------
def main():

    in_rna = "data_processed_new/tcga_rna_oscc.csv"
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------
    # Load & clean RNA
    # ---------------------------
    rna = prepare_rna_matrix(in_rna)

    # ---------------------------
    # Subset gene sets
    # ---------------------------
    angio_genes = [g for g in ANGIO_GENES if g in rna.index]
    emt_genes = [g for g in EMT_GENES if g in rna.index]

    if len(angio_genes) < 5:
        raise RuntimeError(
            f"Too few angiogenesis genes found: {angio_genes}"
        )

    if len(emt_genes) < 5:
        raise RuntimeError(
            f"Too few EMT genes found: {emt_genes}"
        )

    # ---------------------------
    # Z-score RNA across samples
    # ---------------------------
    rna_z = zscore(rna)

    # ---------------------------
    # Program scores
    # ---------------------------
    angio_score = rna_z.loc[angio_genes].mean(axis=0)
    emt_score = rna_z.loc[emt_genes].mean(axis=0)

    scores = pd.DataFrame({
        "Sample": rna.columns,
        "AngiogenesisScore": angio_score.values,
        "EMTScore": emt_score.values
    })

    # ---------------------------
    # InterfaceScore
    # ---------------------------
    scores["Angio_z"] = zscore(scores["AngiogenesisScore"])
    scores["EMT_z"] = zscore(scores["EMTScore"])
    scores["InterfaceScore"] = scores["Angio_z"] + scores["EMT_z"]

    scores = scores.drop(columns=["Angio_z", "EMT_z"])

    # ---------------------------
    # Save
    # ---------------------------
    scores.to_csv(
        f"{out_dir}/program_scores_oscc.csv",
        index=False
    )

    # ---------------------------
    # Report
    # ---------------------------
    print("Step 3 complete — program scores generated")
    print(f"Samples scored : {scores.shape[0]}")
    print(f"Angio genes used: {len(angio_genes)}")
    print(f"EMT genes used  : {len(emt_genes)}")
    print("\nScore summary:")
    print(scores[["AngiogenesisScore","EMTScore","InterfaceScore"]].describe())


if __name__ == "__main__":
    main()
