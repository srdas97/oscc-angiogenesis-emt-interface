#!/usr/bin/env python3
"""
05_gene_correlations.py

Compute correlations between gene expression and
program-level scores (Angiogenesis, EMT, Hypoxia)
to identify Angio–EMT bridge genes.
"""

import argparse
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expr", required=True, help="Processed TCGA RNA expression CSV")
    parser.add_argument("--program", required=True, help="Program scores CSV")
    parser.add_argument("--genes", required=True, help="Candidate gene list CSV")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    # =========================
    # Load data
    # =========================
    expr = pd.read_csv(args.expr, index_col=0)
    prog = pd.read_csv(args.program, index_col=0)
    genes = pd.read_csv(args.genes)

    # -------------------------
    # Fix index naming (CRITICAL)
    # -------------------------
    expr.index = expr.index.astype(str)
    prog.index = prog.index.astype(str)

    expr.index.name = "sample"
    prog.index.name = "sample"

    # -------------------------
    # Align samples
    # -------------------------
    common_samples = expr.index.intersection(prog.index)
    expr = expr.loc[common_samples]
    prog = prog.loc[common_samples]

    # -------------------------
    # Prepare gene list
    # -------------------------
    gene_list = genes["Gene_Symbol"].unique().tolist()
    gene_list = [g for g in gene_list if g in expr.columns]

    if len(gene_list) == 0:
        raise ValueError("❌ No candidate genes found in expression matrix")

    # =========================
    # Correlation computation
    # =========================
    rows = []

    for gene in gene_list:
        gexpr = expr[gene]

        corr_angio = gexpr.corr(prog["AngiogenesisScore_proxy"])
        corr_emt = gexpr.corr(prog["EMT_MetastasisScore_proxy"])
        corr_hyp = gexpr.corr(prog["HypoxiaScore_proxy"])

        bridge_angio_emt = abs(corr_angio) + abs(corr_emt)
        bridge_all = abs(corr_angio) + abs(corr_emt) + abs(corr_hyp)

        rows.append({
            "Gene_Symbol": gene,
            "Corr_Angiogenesis": corr_angio,
            "Corr_EMT": corr_emt,
            "Corr_Hypoxia": corr_hyp,
            "BridgeScore_Angio_EMT": bridge_angio_emt,
            "BridgeScore_All3": bridge_all
        })

    out = pd.DataFrame(rows).sort_values(
        "BridgeScore_Angio_EMT", ascending=False
    )

    # =========================
    # Save
    # =========================
    out.to_csv(args.out, index=False)

    print(f"✅ Saved: {args.out}")
    print("Top 10 bridge genes (Angio↔EMT):")
    print(out.head(10)[[
        "Gene_Symbol",
        "Corr_Angiogenesis",
        "Corr_EMT",
        "Corr_Hypoxia",
        "BridgeScore_Angio_EMT",
        "BridgeScore_All3"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()

