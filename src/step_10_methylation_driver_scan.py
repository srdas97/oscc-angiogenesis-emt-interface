#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from pathlib import Path

# ==============================
# FILE PATHS
# ==============================

METH_FILE = "data_raw/xena/TCGA_HNSC_methylation_450K.tsv"
RNA_FILE = "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv"
BRIDGE_FILE = "results/step_5_bridge_genes/bridge_genes_filtered.csv"
ANNOT_FILE = "data_raw/xena/illuminaHumanMethylation450kanno.ilmn12.hg19.tsv"

OUTDIR = Path("results/step_10_methylation")
OUTDIR.mkdir(parents=True, exist_ok=True)

# ==============================
# MAIN
# ==============================

def main():

    print("Loading annotation...")
    annot = pd.read_csv(ANNOT_FILE, sep="\t")

    # Keep promoter probes only
    annot = annot[
        annot["UCSC_RefGene_Group"].str.contains("TSS200|TSS1500", na=False)
    ]

    annot = annot[["#id", "UCSC_RefGene_Name"]]
    annot.columns = ["Probe", "Gene"]

    # Split multi-gene probes
    annot = annot.assign(Gene=annot["Gene"].str.split(";")).explode("Gene")

    print("Loading bridge genes...")
    bridge = pd.read_csv(BRIDGE_FILE)
    bridge_genes = set(bridge["Gene"])

    # Keep only bridge genes
    annot = annot[annot["Gene"].isin(bridge_genes)]

    print("Bridge genes with promoter probes:", annot["Gene"].nunique())

    if annot.empty:
        print("No promoter probes found for bridge genes.")
        return

    print("Loading methylation matrix...")
    meth = pd.read_csv(METH_FILE, sep="\t", index_col=0)

    print("Loading RNA expression...")
    rna = pd.read_csv(RNA_FILE, sep="\t", index_col=0)

    # Harmonize TCGA barcodes
    meth.columns = [c[:15] for c in meth.columns]
    rna.columns = [c[:15] for c in rna.columns]

    # Remove duplicates
    meth = meth.loc[:, ~pd.Index(meth.columns).duplicated()]
    rna = rna.loc[:, ~pd.Index(rna.columns).duplicated()]

    # Keep only promoter probes
    meth = meth.loc[meth.index.intersection(annot["Probe"])]

    print("Promoter probes retained:", len(meth))

    # Map probes to genes
    probe_gene_map = annot.set_index("Probe")["Gene"]

    print("Aggregating methylation per gene...")

    gene_meth = (
        meth.assign(Gene=meth.index.map(probe_gene_map))
            .groupby("Gene")
            .mean()
    )

    # Align samples
    common_samples = list(set(gene_meth.columns).intersection(rna.columns))
    print("Common samples:", len(common_samples))

    if len(common_samples) == 0:
        print("No overlapping samples.")
        return

    gene_meth = gene_meth[common_samples]
    rna = rna[common_samples]

    results = []

    print("Testing methylation-expression associations...")

    for gene in gene_meth.index:

        if gene not in rna.index:
            continue

        meth_vec = gene_meth.loc[gene]
        expr_vec = rna.loc[gene]

        rho, p = spearmanr(meth_vec, expr_vec)

        if np.isnan(rho) or np.isnan(p):
            continue

        results.append([gene, rho, p])

    if not results:
        print("No associations computed.")
        return

    res = pd.DataFrame(results, columns=[
        "Gene",
        "Meth_expression_rho",
        "pvalue"
    ])

    res["FDR"] = multipletests(res["pvalue"], method="fdr_bh")[1]

    res = res.sort_values("FDR")

    res.to_csv(OUTDIR / "methylation_expression_associations.csv", index=False)

    drivers = res[
        (res["FDR"] < 0.1) &
        (res["Meth_expression_rho"] < -0.2)
    ]

    drivers.to_csv(OUTDIR / "significant_methylation_drivers.csv", index=False)

    print("\n✅ Layer 10 COMPLETE")
    print("Total genes tested:", len(res))
    print("Significant methylation drivers:", len(drivers))
    print("Results saved to:", OUTDIR)


if __name__ == "__main__":
    main()
