#!/usr/bin/env python3
"""
Step 1 — Parse Master Candidate List (Tier-1)

This script:
- Reads the master Excel file
- Robustly detects the gene column (e.g. Gene_Symbol)
- Computes a PriorScore from all evidence/score columns
- Writes clean Tier-1 tables

Authoritative, self-contained, HPC-safe.
"""

import argparse
import os
import pandas as pd


# ---------------------------
# Utility
# ---------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ---------------------------
# Main logic
# ---------------------------
def main(xlsx_path, outdir):
    ensure_dir(outdir)

    # Load Excel
    df = pd.read_excel(xlsx_path)
    df.columns = [c.strip() for c in df.columns]

    # ---------------------------
    # Detect gene column robustly
    # ---------------------------
    gene_col = None
    for c in df.columns:
        cname = c.lower().replace(" ", "").replace("_", "")
        if cname in ["gene", "genesymbol", "genename", "target"]:
            gene_col = c
            break

    if gene_col is None:
        raise RuntimeError(
            f"Could not identify gene column. Found columns: {list(df.columns)}"
        )

    # Standardize gene symbols
    df["Gene"] = (
        df[gene_col]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    # ---------------------------
    # 1. Gene list
    # ---------------------------
    genes = (
        df[["Gene"]]
        .dropna()
        .drop_duplicates()
        .sort_values("Gene")
    )

    genes.to_csv(
        os.path.join(outdir, "genes.csv"),
        index=False
    )

    # ---------------------------
    # 2. PriorScore computation
    # ---------------------------
    exclude_cols = {gene_col, "Gene"}

    evidence_cols = [
        c for c in df.columns
        if c not in exclude_cols
    ]

    if len(evidence_cols) == 0:
        raise RuntimeError("No evidence/score columns found for PriorScore")

    # Convert evidence columns to numeric safely
    for c in evidence_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # PriorScore = sum of all evidence/score columns
    df["PriorScore"] = df[evidence_cols].sum(axis=1)

    priors = (
        df[["Gene", "PriorScore"]]
        .groupby("Gene", as_index=False)
        .mean()
        .sort_values("PriorScore", ascending=False)
    )

    priors.to_csv(
        os.path.join(outdir, "gene_prior_table.csv"),
        index=False
    )

    # ---------------------------
    # Done
    # ---------------------------
    print("Step 1 complete.")
    print(f"Gene column used        : {gene_col}")
    print(f"Number of unique genes  : {genes.shape[0]}")
    print(f"Genes with PriorScore  : {priors.shape[0]}")


# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse master candidate Excel into Tier-1 tables"
    )
    parser.add_argument(
        "--xlsx",
        required=True,
        help="Path to Master Candidate Excel file"
    )
    parser.add_argument(
        "--outdir",
        default="candidate_db",
        help="Output directory"
    )

    args = parser.parse_args()
    main(args.xlsx, args.outdir)

