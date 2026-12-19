#!/usr/bin/env python3
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from pathlib import Path

PATHWAY_FILE = "results/step_6_pathways/pathway_scores_hallmark_reactome.csv"
PROGRAM_FILE  = "results/step_3_program_scores/program_scores.csv"
GROUP_FILE    = "results/step_4_angio_emt/sample_quadrant_assignments.csv"

OUTDIR = Path("results/step_6_pathways")
OUTDIR.mkdir(parents=True, exist_ok=True)

def main():

    P = pd.read_csv(PATHWAY_FILE, index_col=0)
    S = pd.read_csv(PROGRAM_FILE, index_col=0)
    G = pd.read_csv(GROUP_FILE, index_col=0)

    common = P.index.intersection(S.index).intersection(G.index)
    P, S, G = P.loc[common], S.loc[common], G.loc[common]

    angio = S["Angiogenesis_score"]
    emt   = S["EMT_score"]

    results = []

    for pathway in P.columns:

        x = P[pathway]

        if x.isna().mean() > 0.2:
            continue

        rA, pA = spearmanr(x, angio, nan_policy="omit")
        rE, pE = spearmanr(x, emt, nan_policy="omit")

        hh = x[G["Angio_EMT_Group"]=="HH"]
        ll = x[G["Angio_EMT_Group"]=="LL"]

        if len(hh)>10 and len(ll)>10:
            stat, pHL = mannwhitneyu(hh, ll)
            effect = hh.median() - ll.median()
        else:
            pHL = np.nan
            effect = np.nan

        results.append([pathway, rA, pA, rE, pE, effect, pHL])

    df = pd.DataFrame(results, columns=[
        "Pathway","Angio_r","Angio_p","EMT_r","EMT_p",
        "HH_minus_LL","HHLL_p"
    ])

    df["Angio_FDR"] = multipletests(df["Angio_p"].fillna(1), method="fdr_bh")[1]
    df["EMT_FDR"]   = multipletests(df["EMT_p"].fillna(1), method="fdr_bh")[1]
    df["HHLL_FDR"]  = multipletests(df["HHLL_p"].fillna(1), method="fdr_bh")[1]

    df = df.sort_values("HHLL_FDR")
    df.to_csv(OUTDIR / "pathway_program_links.csv", index=False)

    shortlist = df[
        (df["HHLL_FDR"] < 0.05) &
        ((df["Angio_FDR"] < 0.05) | (df["EMT_FDR"] < 0.05))
    ].head(50)

    shortlist.to_csv(OUTDIR / "top_pathway_mediators.csv", index=False)

    print("Saved pathway_program_links.csv")
    print("Saved top_pathway_mediators.csv")

if __name__ == "__main__":
    main()
