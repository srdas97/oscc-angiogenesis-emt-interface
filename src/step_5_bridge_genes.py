#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
PROGRAM_SCORE_FILE = "results/step_3_program_scores/program_scores.csv"

OUTDIR = Path("results/step_5_bridge_genes")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTFILE_ALL = OUTDIR / "gene_program_correlations_full.csv"
OUTFILE_BRIDGE = OUTDIR / "bridge_genes.csv"

MIN_UNIQUE_VALUES = 5
R_THRESHOLD = 0.30
P_THRESHOLD = 0.05


def main():
    print("Loading expression matrix...")
    expr = pd.read_csv(RNA_FILE, index_col=0)

    print("Loading program scores...")
    scores = pd.read_csv(PROGRAM_SCORE_FILE, index_col=0)

    # 🔑 FIX: collapse duplicated gene symbols
    if expr.index.duplicated().any():
        print("Collapsing duplicated gene symbols (mean expression)")
        expr = expr.groupby(expr.index).mean()

    # align samples
    common_samples = expr.columns.intersection(scores.index)
    print(f"Common samples: {len(common_samples)}")

    expr = expr[common_samples]
    scores = scores.loc[common_samples]

    angio = scores["Angiogenesis_score"].values
    emt = scores["EMT_score"].values

    results = []

    print("Computing correlations...")
    for gene in expr.index:
        x = expr.loc[gene].values.astype(float)

        if np.unique(x).size < MIN_UNIQUE_VALUES:
            continue

        r_angio, p_angio = spearmanr(x, angio)
        r_emt, p_emt = spearmanr(x, emt)

        if np.isnan(r_angio) or np.isnan(r_emt):
            continue

        results.append({
            "Gene": gene,
            "R_Angiogenesis": r_angio,
            "P_Angiogenesis": p_angio,
            "R_EMT": r_emt,
            "P_EMT": p_emt
        })

    corr_df = pd.DataFrame(results).set_index("Gene")
    corr_df.to_csv(OUTFILE_ALL)

    bridge = corr_df[
        (corr_df["R_Angiogenesis"].abs() >= R_THRESHOLD) &
        (corr_df["R_EMT"].abs() >= R_THRESHOLD) &
        (corr_df["P_Angiogenesis"] <= P_THRESHOLD) &
        (corr_df["P_EMT"] <= P_THRESHOLD)
    ].sort_values(
        by=["R_Angiogenesis", "R_EMT"],
        key=lambda x: x.abs(),
        ascending=False
    )

    bridge.to_csv(OUTFILE_BRIDGE)

    print("STEP 5 COMPLETE")
    print(f"Bridge genes identified: {bridge.shape[0]}")


if __name__ == "__main__":
    main()
