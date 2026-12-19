#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path

RNA_FILE = "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv"
GENESET_DIR = "data_raw/genesets"

OUTDIR = Path("results/step_6_pathways")
OUTDIR.mkdir(parents=True, exist_ok=True)

def read_gmt(gmt_file):
    sets = {}
    with open(gmt_file) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = [g.upper() for g in parts[2:] if g]
            sets[name] = set(genes)
    return sets

# IMPORTANT: No ranking inside anymore
def ss_score(ranked_vec, gene_set):
    present = [g for g in gene_set if g in ranked_vec.index]
    if len(present) < 5:
        return np.nan
    return ranked_vec.loc[present].mean()

def main():

    print("Loading RNA...")
    rna = pd.read_csv(RNA_FILE, sep="\t", index_col=0)
    rna.index = rna.index.astype(str).str.upper()

    print("Loading gene sets...")
    hallmark = read_gmt(f"{GENESET_DIR}/h.all.v2023.1.Hs.symbols.gmt")
    reactome = read_gmt(f"{GENESET_DIR}/c2.cp.reactome.v2023.1.Hs.symbols.gmt")

    all_sets = {}
    for k, v in hallmark.items():
        all_sets["HALLMARK_" + k] = v
    for k, v in reactome.items():
        all_sets["REACTOME_" + k] = v

    samples = rna.columns

    print("Scoring pathways (optimized)...")

    # initialize dictionary
    scores = {p: [] for p in all_sets}

    for s in samples:
        print(f"Processing sample: {s}")

        expr_vec = rna[s]

        # RANK ONLY ONCE PER SAMPLE
        ranked_vec = expr_vec.rank(method="average")

        for pname, gset in all_sets.items():
            scores[pname].append(ss_score(ranked_vec, gset))

    score_df = pd.DataFrame(scores, index=samples)
    score_df.to_csv(OUTDIR / "pathway_scores_hallmark_reactome.csv")

    print("Saved:", OUTDIR / "pathway_scores_hallmark_reactome.csv")

if __name__ == "__main__":
    main()
