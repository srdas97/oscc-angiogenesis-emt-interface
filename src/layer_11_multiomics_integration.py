#!/usr/bin/env python3

import pandas as pd
from pathlib import Path

BRIDGE = "results/step_5_bridge_genes/top_300_bridge_genes.csv"
CNV = "results/step_9_cnv/cnv_relaxed_drivers.csv"

OUTDIR = Path("results/step_11_multiomics")
OUTDIR.mkdir(parents=True, exist_ok=True)

bridge = pd.read_csv(BRIDGE)
cnv = pd.read_csv(CNV)

gene_col = "Gene" if "Gene" in bridge.columns else bridge.columns[0]

bridge["Gene"] = bridge[gene_col].astype(str)
cnv["Gene"] = cnv["Gene"].astype(str)

# Keep useful bridge columns
bridge_keep = ["Gene"]
for c in ["Angio_r", "Angio_p", "EMT_r", "EMT_p", "Mean_abs_r"]:
    if c in bridge.columns:
        bridge_keep.append(c)

bridge_small = bridge[bridge_keep].copy()
bridge_small["Bridge_evidence"] = 1

# Keep useful CNV columns
cnv_keep = ["Gene"]
for c in [
    "CNV_expression_rho",
    "pvalue",
    "FDR",
    "Amplification_frequency",
    "Deletion_frequency",
    "n_samples"
]:
    if c in cnv.columns:
        cnv_keep.append(c)

cnv_small = cnv[cnv_keep].copy()
cnv_small["CNV_evidence"] = 1

# Merge evidence
df = pd.merge(
    bridge_small,
    cnv_small,
    on="Gene",
    how="outer",
    suffixes=("_Bridge", "_CNV")
)

df["Bridge_evidence"] = df["Bridge_evidence"].fillna(0).astype(int)
df["CNV_evidence"] = df["CNV_evidence"].fillna(0).astype(int)

df["Multiomics_score"] = df["Bridge_evidence"] + df["CNV_evidence"]

# Rank genes
sort_cols = ["Multiomics_score", "Bridge_evidence"]
ascending = [False, False]

if "Mean_abs_r" in df.columns:
    sort_cols.append("Mean_abs_r")
    ascending.append(False)

if "FDR" in df.columns:
    sort_cols.append("FDR")
    ascending.append(True)

df = df.sort_values(sort_cols, ascending=ascending)

df.to_csv(OUTDIR / "multiomics_gene_ranking.csv", index=False)

# Save strongest genes separately
df[df["Multiomics_score"] >= 2].to_csv(
    OUTDIR / "multiomics_score_2_genes.csv",
    index=False
)

print("Layer 11 multiomics ranking complete.")
print("Total genes:", len(df))
print("Genes with bridge evidence:", df["Bridge_evidence"].sum())
print("Genes with CNV evidence:", df["CNV_evidence"].sum())
print("Genes with Multiomics_score = 2:", (df["Multiomics_score"] == 2).sum())

print("\nTop multiomics genes:")
print(df.head(30).to_string(index=False))

print("\nSaved:")
print(OUTDIR / "multiomics_gene_ranking.csv")
print(OUTDIR / "multiomics_score_2_genes.csv")
PY
