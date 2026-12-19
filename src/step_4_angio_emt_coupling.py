#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

INFILE = "results/step_3_program_scores/program_scores.csv"
OUTDIR = Path("results/step_4_angio_emt")

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INFILE, index_col=0)

    angio = df["Angiogenesis_score"]
    emt = df["EMT_score"]

    # Correlations
    pearson_r, pearson_p = pearsonr(angio, emt)
    spearman_r, spearman_p = spearmanr(angio, emt)

    with open(OUTDIR / "angio_emt_correlation.txt", "w") as f:
        f.write(f"Pearson r = {pearson_r:.3f}, p = {pearson_p:.2e}\n")
        f.write(f"Spearman r = {spearman_r:.3f}, p = {spearman_p:.2e}\n")

    # Median-based stratification
    angio_med = angio.median()
    emt_med = emt.median()

    def assign_group(row):
        if row["Angiogenesis_score"] >= angio_med and row["EMT_score"] >= emt_med:
            return "HH"
        elif row["Angiogenesis_score"] >= angio_med and row["EMT_score"] < emt_med:
            return "HL"
        elif row["Angiogenesis_score"] < angio_med and row["EMT_score"] >= emt_med:
            return "LH"
        else:
            return "LL"

    df["Angio_EMT_Group"] = df.apply(assign_group, axis=1)

    df.to_csv(OUTDIR / "sample_quadrant_assignments.csv")

    print("Step 4A COMPLETE")
    print(f"Pearson r  : {pearson_r:.3f}")
    print(f"Spearman r: {spearman_r:.3f}")
    print("Saved:")
    print(" - angio_emt_correlation.txt")
    print(" - sample_quadrant_assignments.csv")

if __name__ == "__main__":
    main()
