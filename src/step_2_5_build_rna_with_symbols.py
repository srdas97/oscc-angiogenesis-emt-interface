#!/usr/bin/env python3
"""
Rebuild TCGA RNA matrix with gene symbols
Required for gene-set based scoring
"""

import pandas as pd
import os

def main():

    # Adjust paths if needed
    rna_raw = "data_raw/tcga/rna_expression.csv"
    gene_annot = "data_raw/annotation/gene_annotation.csv"
    out_file = "data_processed_new/tcga_rna_oscc_symbols.csv"

    # Load raw RNA (Ensembl × samples)
    rna = pd.read_csv(rna_raw, index_col=0)

    # Load gene annotation
    annot = pd.read_csv(gene_annot)

    # Expected columns in annotation:
    # ensembl_id, gene_symbol
    annot = annot.dropna(subset=["gene_symbol"])

    # Map Ensembl → symbol
    rna["ensembl_id"] = rna.index
    rna = rna.merge(
        annot,
        left_on="ensembl_id",
        right_on="ensembl_id",
        how="left"
    )

    rna = rna.dropna(subset=["gene_symbol"])

    # Collapse duplicates by mean
    rna = (
        rna
        .drop(columns=["ensembl_id"])
        .groupby("gene_symbol")
        .mean()
    )

    # Save
    os.makedirs("data_processed_new", exist_ok=True)
    rna.to_csv(out_file)

    print("RNA rebuilt with gene symbols")
    print("Genes:", rna.shape[0])
    print("Samples:", rna.shape[1])


if __name__ == "__main__":
    main()
