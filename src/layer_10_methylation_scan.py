#!/usr/bin/env python3

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

METH_FILE = "data_raw/methylation/methylation.csv"
SCORE_FILE = "results/step_3_program_scores/program_scores.csv"

OUTDIR = Path("results/step_10_methylation")
OUTDIR.mkdir(parents=True, exist_ok=True)

PVALUE_CUTOFF = 1e-4
RHO_CUTOFF = 0.20


def read_table_auto(path):
    return pd.read_csv(path, sep=None, engine="python", index_col=0)


def align_samples(meth, scores):
    exact = meth.columns.intersection(scores.index)

    if len(exact) > 0:
        print("Exact common samples:", len(exact))
        return meth[exact], scores.loc[exact]

    print("No exact overlap. Trying patient-level matching...")

    meth_patient = pd.Series(meth.columns, index=meth.columns).astype(str).str[:12]
    score_patient = pd.Series(scores.index, index=scores.index).astype(str).str[:12]

    common = sorted(set(meth_patient) & set(score_patient))
    print("Common patients:", len(common))

    if len(common) == 0:
        return None, None

    meth_cols = [meth_patient[meth_patient == p].index[0] for p in common]
    score_rows = [score_patient[score_patient == p].index[0] for p in common]

    meth2 = meth[meth_cols].copy()
    scores2 = scores.loc[score_rows].copy()

    meth2.columns = common
    scores2.index = common

    return meth2, scores2


def main():
    print("Loading methylation...")
    meth = read_table_auto(METH_FILE)
    meth.index = meth.index.astype(str).str.upper().str.strip()

    print("Methylation shape:", meth.shape)
    print("First IDs:", list(meth.index[:5]))

    print("Loading program scores...")
    scores = pd.read_csv(SCORE_FILE, index_col=0)

    meth, scores = align_samples(meth, scores)

    if meth is None:
        print("No matched samples.")
        return

    y = pd.to_numeric(scores["Interface_score"], errors="coerce")

    rows = []

    for i, cpg in enumerate(meth.index, start=1):
        if i % 50000 == 0:
            print(f"Processed {i}/{meth.shape[0]} CpGs")

        x = pd.to_numeric(meth.loc[cpg], errors="coerce")

        valid = x.notna() & y.notna()

        if valid.sum() < 20:
            continue

        if x[valid].nunique() < 3:
            continue

        rho, p = spearmanr(x[valid], y[valid])

        rows.append({
            "Feature": cpg,
            "Mode": "CpG",
            "Methylation_Interface_rho": rho,
            "pvalue": p,
            "Mean_methylation": x[valid].mean(),
            "n_samples": int(valid.sum())
        })

    df = pd.DataFrame(rows)

    if df.empty:
        print("No methylation associations found.")
        df.to_csv(OUTDIR / "methylation_interface_associations.csv", index=False)
        df.to_csv(OUTDIR / "significant_methylation_features.csv", index=False)
        return

    df = df.dropna(subset=["pvalue", "Methylation_Interface_rho"]).copy()
    df["FDR"] = multipletests(df["pvalue"], method="fdr_bh")[1]

    df["Discovery_pass"] = (
        (df["pvalue"] < PVALUE_CUTOFF) &
        (df["Methylation_Interface_rho"].abs() > RHO_CUTOFF)
    )

    df = df.sort_values(["pvalue", "FDR"])

    sig = df[df["Discovery_pass"]].copy()

    df.to_csv(OUTDIR / "methylation_interface_associations.csv", index=False)
    sig.to_csv(OUTDIR / "significant_methylation_features.csv", index=False)

    print("Associations computed:", df.shape)
    print("Significant CpGs:", sig.shape)
    print("\nTop methylation features:")
    print(df.head(10))


if __name__ == "__main__":
    main()
