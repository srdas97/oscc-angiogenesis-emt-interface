#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# ===============================
# FILE PATHS
# ===============================

PATHWAY_FILE = "results/step_6_pathways/pathway_scores_hallmark_reactome.csv"
PROGRAM_FILE = "results/step_3_program_scores/program_scores.csv"
GROUP_FILE   = "results/step_4_angio_emt/sample_quadrant_assignments.csv"
LINK_FILE    = "results/step_6_pathways/pathway_program_links.csv"

OUTDIR = Path("results/step_6_pathways/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

TOP_N = 6  # number of top pathways to plot


# ===============================
# MAIN
# ===============================

def main():

    print("Loading pathway scores...")
    P = pd.read_csv(PATHWAY_FILE, index_col=0)

    print("Loading program scores...")
    S = pd.read_csv(PROGRAM_FILE, index_col=0)

    print("Loading HH/LL groups...")
    G = pd.read_csv(GROUP_FILE, index_col=0)

    print("Loading pathway significance table...")
    L = pd.read_csv(LINK_FILE)

    # Keep only pathways with HH vs LL significance
    L = L.sort_values("HHLL_FDR")
    top_pathways = L["Pathway"].head(TOP_N).tolist()

    print("Top pathways selected:")
    for p in top_pathways:
        print("  -", p)

    # Align samples
    common = P.index.intersection(S.index).intersection(G.index)
    P = P.loc[common]
    S = S.loc[common]
    G = G.loc[common]

    for pname in top_pathways:

        if pname not in P.columns:
            continue

        x = P[pname]

        # ---------------------------
        # Scatter vs Angiogenesis
        # ---------------------------
        plt.figure(figsize=(6,5))
        plt.scatter(x, S["Angiogenesis_score"], s=20, alpha=0.6)
        plt.xlabel(pname, fontsize=10)
        plt.ylabel("Angiogenesis score", fontsize=11)
        plt.title(f"{pname} vs Angiogenesis", fontsize=11)
        plt.tight_layout()
        plt.savefig(OUTDIR / f"{pname}_vs_Angio.png", dpi=300)
        plt.close()

        # ---------------------------
        # Scatter vs EMT
        # ---------------------------
        plt.figure(figsize=(6,5))
        plt.scatter(x, S["EMT_score"], s=20, alpha=0.6)
        plt.xlabel(pname, fontsize=10)
        plt.ylabel("EMT score", fontsize=11)
        plt.title(f"{pname} vs EMT", fontsize=11)
        plt.tight_layout()
        plt.savefig(OUTDIR / f"{pname}_vs_EMT.png", dpi=300)
        plt.close()

        # ---------------------------
        # HH vs LL boxplot
        # ---------------------------
        hh = x[G["Angio_EMT_Group"] == "HH"].dropna()
        ll = x[G["Angio_EMT_Group"] == "LL"].dropna()

        if len(hh) > 5 and len(ll) > 5:

            plt.figure(figsize=(5,4))
            plt.boxplot([hh, ll], labels=["HH", "LL"])
            plt.ylabel(pname, fontsize=11)
            plt.title(f"{pname} HH vs LL", fontsize=11)
            plt.tight_layout()
            plt.savefig(OUTDIR / f"{pname}_HH_vs_LL.png", dpi=300)
            plt.close()

    print("\n✅ Step 6P4 COMPLETE")
    print("Figures saved in:", OUTDIR)


if __name__ == "__main__":
    main()
