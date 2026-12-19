#!/usr/bin/env python3

import os
import glob
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
from statsmodels.stats.multitest import multipletests

PROJECT = Path("/blue/rcstudents/sr.das/oscc_project")
os.chdir(PROJECT)

def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def find_gene_col(df):
    for c in df.columns:
        if str(c).lower() in ["gene", "genes", "gene_symbol", "symbol", "gene_name"]:
            return c
    return df.columns[0]

def clean_gene(x):
    if pd.isna(x):
        return None
    x = str(x).upper().strip()
    if x in ["", "NA", "NAN", "---"]:
        return None
    return x.split(";")[0].split(",")[0].strip()

def safe_read(path, **kwargs):
    if not Path(path).exists():
        print(f"Missing file: {path}")
        return None
    return pd.read_csv(path, **kwargs)

# ============================================================
# LAYER 11 — MULTIOMICS INTEGRATION
# ============================================================

def layer_11_multiomics():
    print("\n===== LAYER 11: Multiomics integration =====")
    outdir = Path("results/step_11_multiomics")
    mkdir(outdir)

    bridge = safe_read("results/step_5_bridge_genes/top_300_bridge_genes.csv")
    cnv = safe_read("results/step_9_cnv/significant_cnv_drivers.csv")
    meth = safe_read("results/step_10_methylation/significant_methylation_features.csv")

    if bridge is None:
        print("Layer 11 skipped: bridge genes missing.")
        return

    bridge_col = find_gene_col(bridge)
    bridge["Gene"] = bridge[bridge_col].map(clean_gene)
    bridge = bridge.dropna(subset=["Gene"]).drop_duplicates("Gene")
    bridge["Bridge_evidence"] = 1

    base = bridge[["Gene", "Bridge_evidence"]].copy()

    if cnv is not None and not cnv.empty:
        cnv_col = find_gene_col(cnv)
        cnv["Gene"] = cnv[cnv_col].map(clean_gene)
        cnv = cnv.dropna(subset=["Gene"]).drop_duplicates("Gene")
        cnv["CNV_evidence"] = 1
        base = base.merge(cnv[["Gene", "CNV_evidence"]], on="Gene", how="left")
    else:
        base["CNV_evidence"] = 0

    # methylation is currently CpG-level, not gene-level
    if meth is not None and not meth.empty:
        meth.to_csv(outdir / "methylation_cpg_features_for_annotation.csv", index=False)

    base["CNV_evidence"] = base["CNV_evidence"].fillna(0).astype(int)
    base["Methylation_evidence"] = 0

    base["Multiomics_score"] = (
        base["Bridge_evidence"] +
        base["CNV_evidence"] +
        base["Methylation_evidence"]
    )

    base = base.sort_values(
        ["Multiomics_score", "CNV_evidence"],
        ascending=False
    )

    base.to_csv(outdir / "multiomics_gene_ranking.csv", index=False)

    print("Saved:", outdir / "multiomics_gene_ranking.csv")
    print(base.head(20))


# ============================================================
# LAYER 12 — MICROENVIRONMENT
# ============================================================

def layer_12_microenvironment():
    print("\n===== LAYER 12: Microenvironment scoring =====")
    outdir = Path("results/step_12_microenvironment")
    mkdir(outdir)

    rna = safe_read("data_processed_new/tcga_rna_oscc.csv", index_col=0)
    if rna is None:
        return

    if rna.shape[0] < rna.shape[1]:
        rna = rna.T

    rna.index = rna.index.astype(str).str.upper()

    def score_signature(genes):
        keep = [g for g in genes if g in rna.index]
        if len(keep) == 0:
            return pd.Series(np.nan, index=rna.columns)
        return rna.loc[keep].mean(axis=0)

    scores = pd.DataFrame({
        "Endothelial_score": score_signature(["PECAM1", "VWF", "CDH5", "KDR"]),
        "CAF_score": score_signature(["FAP", "PDGFRB", "COL1A1", "COL1A2"]),
        "Immune_score": score_signature(["PTPRC", "CD3D", "CD8A", "CD68"])
    })

    scores.to_csv(outdir / "microenvironment_scores.csv")
    print("Saved:", outdir / "microenvironment_scores.csv")


# ============================================================
# LAYER 13 — HPV STRATIFICATION
# ============================================================

def layer_13_hpv():
    print("\n===== LAYER 13: HPV stratification =====")
    outdir = Path("results/step_13_hpv")
    mkdir(outdir)

    scores = safe_read("results/step_3_program_scores/program_scores.csv", index_col=0)
    clinical = safe_read("data_processed_new/tcga_clinical_oscc.csv")

    if scores is None or clinical is None:
        return

    id_col = None
    for c in clinical.columns:
        if "barcode" in str(c).lower() or "submitter" in str(c).lower():
            id_col = c
            break

    hpv_col = None
    for c in clinical.columns:
        if "hpv" in str(c).lower():
            hpv_col = c
            break

    if id_col is None or hpv_col is None:
        print("HPV column or ID column not found. Layer 13 skipped.")
        return

    clinical = clinical[[id_col, hpv_col]].copy()
    clinical.columns = ["Sample", "HPV"]
    clinical["Sample"] = clinical["Sample"].astype(str).str[:16]
    clinical = clinical.drop_duplicates("Sample").set_index("Sample")

    common = scores.index.intersection(clinical.index)
    out = scores.loc[common].join(clinical.loc[common])
    out.to_csv(outdir / "hpv_program_scores.csv")

    print("Saved:", outdir / "hpv_program_scores.csv")


# ============================================================
# LAYER 14 — MEDIATION CANDIDATES
# ============================================================

def layer_14_mediation():
    print("\n===== LAYER 14: Mediation candidate pathways =====")
    outdir = Path("results/step_14_mediation")
    mkdir(outdir)

    path_file = "results/step_6_pathways/pathway_enrichment_results.csv"

    if not Path(path_file).exists():
        print("Pathway enrichment file missing. Layer 14 skipped.")
        return

    p = pd.read_csv(path_file)
    top = p.head(20).copy()

    top.to_csv(outdir / "top_candidate_pathways_for_mediation.csv", index=False)

    summary = pd.DataFrame({
        "top_pathways_selected": [len(top)]
    })
    summary.to_csv(outdir / "mediation_summary.csv", index=False)

    print("Saved:", outdir / "top_candidate_pathways_for_mediation.csv")


# ============================================================
# LAYER 15 — GEO VALIDATION
# ============================================================

def layer_15_geo():
    print("\n===== LAYER 15: GEO validation =====")
    outdir = Path("results/step_15_geo_validation")
    mkdir(outdir)

    geo_file = "data_raw/geo/geo_rna_processed.csv"

    if not Path(geo_file).exists():
        print("GEO file missing. Layer 15 skipped.")
        return

    geo = pd.read_csv(geo_file, index_col=0)

    if geo.shape[0] < geo.shape[1]:
        geo = geo.T

    geo.index = geo.index.astype(str).str.upper()

    angio = ["VEGFA", "KDR", "PECAM1", "VWF", "FLT1"]
    emt = ["VIM", "FN1", "CDH2", "SNAI1", "ZEB1"]

    ang_keep = [g for g in angio if g in geo.index]
    emt_keep = [g for g in emt if g in geo.index]

    if len(ang_keep) == 0 or len(emt_keep) == 0:
        print("Not enough GEO genes found. Layer 15 skipped.")
        return

    ang_score = geo.loc[ang_keep].mean(axis=0)
    emt_score = geo.loc[emt_keep].mean(axis=0)

    rho, p = spearmanr(ang_score, emt_score)

    out = pd.DataFrame({
        "GEO_Angio_EMT_rho": [rho],
        "pvalue": [p],
        "n_samples": [geo.shape[1]]
    })

    out.to_csv(outdir / "geo_validation_summary.csv", index=False)
    print("Saved:", outdir / "geo_validation_summary.csv")


# ============================================================
# LAYER 16 — BOOTSTRAP STABILITY
# ============================================================

def layer_16_bootstrap():
    print("\n===== LAYER 16: Bootstrap stability =====")
    outdir = Path("results/step_16_bootstrap")
    mkdir(outdir)

    rna = safe_read("data_processed_new/tcga_rna_oscc.csv", index_col=0)
    scores = safe_read("results/step_3_program_scores/program_scores.csv", index_col=0)

    if rna is None or scores is None:
        return

    if rna.shape[0] < rna.shape[1]:
        rna = rna.T

    rna.index = rna.index.astype(str).str.upper()

    common = rna.columns.intersection(scores.index)
    rna = rna[common]
    scores = scores.loc[common]

    genes = rna.index[:1000]
    rows = []

    for i in range(50):
        sampled = np.random.choice(common, size=len(common), replace=True)
        ang = scores.loc[sampled, "Angiogenesis_score"]

        for g in genes:
            expr = rna.loc[g, sampled]
            rho, _ = spearmanr(expr, ang)
            rows.append([i, g, rho])

    out = pd.DataFrame(rows, columns=["Bootstrap", "Gene", "rho"])
    stab = out.groupby("Gene")["rho"].agg(["mean", "std"]).reset_index()
    stab = stab.sort_values("std")

    stab.to_csv(outdir / "bootstrap_stability.csv", index=False)
    print("Saved:", outdir / "bootstrap_stability.csv")


# ============================================================
# LAYER 17 — REGULATORY NETWORK
# ============================================================

def layer_17_network():
    print("\n===== LAYER 17: Regulatory network =====")
    outdir = Path("results/step_17_network")
    mkdir(outdir)

    mir_file = "results/step_6_mirna/mirna_bridge_correlations.csv"
    path_file = "results/step_6_pathways/pathway_enrichment_results.csv"

    if Path(mir_file).exists():
        mir = pd.read_csv(mir_file)

        if "FDR" in mir.columns and "Spearman_r" in mir.columns:
            mir = mir[(mir["FDR"] < 0.05) & (mir["Spearman_r"] < -0.3)]

        mir.to_csv(outdir / "mirna_gene_edges.csv", index=False)
        print("Saved:", outdir / "mirna_gene_edges.csv")

    if Path(path_file).exists():
        path = pd.read_csv(path_file).head(20)
        path.to_csv(outdir / "top_pathways_network_context.csv", index=False)
        print("Saved:", outdir / "top_pathways_network_context.csv")


# ============================================================
# LAYER 18 — FINAL RANKING
# ============================================================

def layer_18_ranking():
    print("\n===== LAYER 18: Final bridge gene ranking =====")
    outdir = Path("results/step_18_ranking")
    mkdir(outdir)

    bridge = safe_read("results/step_5_bridge_genes/bridge_genes_filtered_strict.csv")
    cnv = safe_read("results/step_9_cnv/significant_cnv_drivers.csv")
    ranking11 = safe_read("results/step_11_multiomics/multiomics_gene_ranking.csv")

    if bridge is None:
        print("Bridge strict file missing. Layer 18 skipped.")
        return

    gene_col = find_gene_col(bridge)
    bridge["Gene"] = bridge[gene_col].map(clean_gene)

    bridge["score_abs_corr"] = (
        bridge["Angio_r"].abs() + bridge["EMT_r"].abs()
    ) / 2

    if cnv is not None and not cnv.empty:
        cnv_col = find_gene_col(cnv)
        cnv["Gene"] = cnv[cnv_col].map(clean_gene)
        cnv["CNV_evidence"] = 1
        bridge = bridge.merge(cnv[["Gene", "CNV_evidence"]], on="Gene", how="left")
    else:
        bridge["CNV_evidence"] = 0

    bridge["CNV_evidence"] = bridge["CNV_evidence"].fillna(0)

    bridge["Integrated_score"] = (
        2.0 * bridge["score_abs_corr"] +
        1.0 * bridge["CNV_evidence"]
    )

    bridge = bridge.sort_values("Integrated_score", ascending=False)
    bridge.to_csv(outdir / "integrated_bridge_gene_ranking.csv", index=False)

    print("Saved:", outdir / "integrated_bridge_gene_ranking.csv")
    print(bridge.head(20))


# ============================================================
# LAYER 19 — CLINICAL ASSOCIATION
# ============================================================

def layer_19_clinical():
    print("\n===== LAYER 19: Clinical association =====")
    outdir = Path("results/step_19_clinical")
    mkdir(outdir)

    clinical = safe_read("data_processed_new/tcga_clinical_oscc.csv")
    scores = safe_read("results/step_3_program_scores/program_scores.csv", index_col=0)

    if clinical is None or scores is None:
        return

    id_col = None
    stage_col = None

    for c in clinical.columns:
        if id_col is None and ("barcode" in str(c).lower() or "submitter" in str(c).lower()):
            id_col = c
        if stage_col is None and "stage" in str(c).lower():
            stage_col = c

    if id_col is None or stage_col is None:
        print("Clinical ID or stage column missing. Layer 19 skipped.")
        return

    clinical = clinical[[id_col, stage_col]].copy()
    clinical.columns = ["Sample", "Stage"]
    clinical["Sample"] = clinical["Sample"].astype(str).str[:16]
    clinical = clinical.drop_duplicates("Sample").set_index("Sample")

    common = scores.index.intersection(clinical.index)
    df = scores.loc[common].join(clinical.loc[common])

    early = df[df["Stage"].astype(str).str.contains("stage i|stage ii", case=False, na=False)]["Interface_score"]
    late = df[df["Stage"].astype(str).str.contains("stage iii|stage iv", case=False, na=False)]["Interface_score"]

    if len(early) > 3 and len(late) > 3:
        stat, p = mannwhitneyu(early, late)
    else:
        p = np.nan

    out = pd.DataFrame({
        "n_early": [len(early)],
        "n_late": [len(late)],
        "pvalue": [p],
        "early_median": [early.median() if len(early) else np.nan],
        "late_median": [late.median() if len(late) else np.nan]
    })

    out.to_csv(outdir / "stage_interface_association.csv", index=False)
    print("Saved:", outdir / "stage_interface_association.csv")


# ============================================================
# LAYER 20 — CROSS-CANCER VALIDATION
# ============================================================

def layer_20_cross_cancer():
    print("\n===== LAYER 20: Cross-cancer validation =====")
    outdir = Path("results/step_20_cross_cancer")
    mkdir(outdir)

    files = glob.glob("data_raw/other_cancers/*.csv")

    if len(files) == 0:
        print("No other cancer files found. Layer 20 skipped.")
        return

    angio = ["VEGFA", "KDR", "PECAM1", "VWF", "FLT1"]
    emt = ["VIM", "FN1", "CDH2", "SNAI1", "ZEB1"]

    rows = []

    for fp in files:
        cancer = Path(fp).stem
        df = pd.read_csv(fp, index_col=0)

        if df.shape[0] < df.shape[1]:
            df = df.T

        df.index = df.index.astype(str).str.upper()

        a = [g for g in angio if g in df.index]
        e = [g for g in emt if g in df.index]

        if len(a) == 0 or len(e) == 0:
            continue

        ang = df.loc[a].mean(axis=0)
        emt_score = df.loc[e].mean(axis=0)

        rho, p = spearmanr(ang, emt_score)
        rows.append([cancer, rho, p, df.shape[1]])

    out = pd.DataFrame(rows, columns=[
        "Cancer", "Angio_EMT_rho", "pvalue", "n_samples"
    ])

    out.to_csv(outdir / "cross_cancer_validation_summary.csv", index=False)
    print("Saved:", outdir / "cross_cancer_validation_summary.csv")


# ============================================================
# MASTER RUN
# ============================================================

def main():
    layer_11_multiomics()
    layer_12_microenvironment()
    layer_13_hpv()
    layer_14_mediation()
    layer_15_geo()
    layer_16_bootstrap()
    layer_17_network()
    layer_18_ranking()
    layer_19_clinical()
    layer_20_cross_cancer()

    print("\n===== MASTER SCRIPT COMPLETE =====")
    print("Generated files:")
    for f in sorted(Path("results").glob("step_*/*")):
        if f.is_file():
            print(f)

if __name__ == "__main__":
    main()
