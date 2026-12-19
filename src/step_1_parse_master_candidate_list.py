#!/usr/bin/env python3
"""
Step 1 — Parse Master Candidate List (Tier-1)
"""

import argparse
import os
import pandas as pd

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

    # Load Excel
    df = pd.read_excel(xlsx_path)

    # Standardize column names
    df.columns = [c.strip() for c in df.columns]

    if "Gene" not in df.columns:
        raise RuntimeError("Column 'Gene' not found in Excel file")

    df["Gene"] = df["Gene"].astype(str).str.upper().str.strip()

    # -------------------------
    # 1. Gene list
    # -------------------------
    genes = (
        df[["Gene"]]
        .dropna()
        .drop_duplicates()
        .sort_values("Gene")
    )
    genes.to_csv(f"{outdir}/genes.csv", index=False)

    # -------------------------
    # 2. miRNA → gene edges (if present)
    # -------------------------
    if "miRNA" in df.columns:
        mirna_edges = df[["miRNA", "Gene"]].dropna()
        mirna_edges["miRNA"] = mirna_edges["miRNA"].astype(str).str.strip()
        mirna_edges.to_csv(f"{outdir}/mirna_gene_edges.csv", index=False)

    # -------------------------
    # 3. PriorScore computation
    # -------------------------
    exclude_cols = {"Gene", "miRNA"}
    evidence_cols = [c for c in df.columns if c not in exclude_cols]

    if len(evidence_cols) == 0:
        raise RuntimeError("No evidence columns found for PriorScore")

    # Convert evidence columns to numeric
    for c in evidence_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df["PriorScore"] = df[evidence_cols].sum(axis=1)

    priors = (
        df[["Gene", "PriorScore"]]
        .groupby("Gene", as_index=False)
        .mean()
        .sort_values("PriorScore", ascending=False)
    )

    priors.to_csv(f"{outdir}/gene_prior_table.csv", index=False)

    # -------------------------
    print("Step 1 complete.")
    print(f"Genes: {genes.shape[0]}")
    print(f"Prior table: {priors.shape[0]}")
    if "miRNA" in df.columns:
        print("miRNA edges written.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--xlsx",
        required=True,
        help="Path to Master_Candidate_List.xlsx"
    )
    parser.add_argument(
        "--outdir",
        default="candidate_db",
        help="Output directory"
    )
    args = parser.parse_args()

    main(args.xlsx, args.outdir)
