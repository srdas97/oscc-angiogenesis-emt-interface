#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path

RNA_FILE = "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv"
OUTDIR = Path("results/step_3_program_scores")

# Angiogenesis & EMT gene sets (can expand later)
ANGIO_GENES = {
    "VEGFA","KDR","FLT1","FLT4","ANGPT1","ANGPT2","TEK",
    "PDGFB","PDGFRA","PDGFRB","HIF1A","HIF3A","VWF","PECAM1"
}

EMT_GENES = {
    "VIM","CDH1","CDH2","SNAI1","SNAI2","TWIST1","TWIST2",
    "ZEB1","ZEB2","FN1","ITGA5","ITGB1","MMP2","MMP9"
}

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("Loading RNA matrix...")
    rna = pd.read_csv(RNA_FILE, sep="\t", index_col=0)

    # Fix first column if it is named "sample"
    if rna.index.name == "sample" or rna.index[0] == "sample":
        rna = rna.iloc[1:]

    # Ensure gene symbols are strings
    rna.index = rna.index.astype(str).str.upper()

    print(f"RNA shape: {rna.shape}")

    angio_found = sorted(set(rna.index) & ANGIO_GENES)
    emt_found = sorted(set(rna.index) & EMT_GENES)

    if len(angio_found) < 3:
        raise RuntimeError(f"Too few angiogenesis genes found: {angio_found}")
    if len(emt_found) < 3:
        raise RuntimeError(f"Too few EMT genes found: {emt_found}")

    print("Angiogenesis genes found:", angio_found)
    print("EMT genes found:", emt_found)

    angio_score = rna.loc[angio_found].mean(axis=0)
    emt_score = rna.loc[emt_found].mean(axis=0)

    scores = pd.DataFrame({
        "Angiogenesis_score": angio_score,
        "EMT_score": emt_score
    })

    scores.to_csv(OUTDIR / "program_scores.csv")
    print("Step 3 COMPLETE")
    print(f"Saved → {OUTDIR}/program_scores.csv")

if __name__ == "__main__":
    main()
