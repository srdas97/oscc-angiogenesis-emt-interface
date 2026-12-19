#!/usr/bin/env python3

import os
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from scipy.stats import ConstantInputWarning

warnings.filterwarnings("ignore", category=ConstantInputWarning)

PROJECT = Path("/blue/rcstudents/sr.das/oscc_project")
os.chdir(PROJECT)


# ============================================================
# BASIC HELPERS
# ============================================================

def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_read(path, **kwargs):
    path = Path(path)
    if not path.exists():
        print(f"[MISSING] {path}")
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        print(f"[READ ERROR] {path}: {e}")
        return None


def write_skip(outdir, reason):
    mkdir(outdir)
    pd.DataFrame({"status": ["skipped"], "reason": [reason]}).to_csv(
        Path(outdir) / "SKIPPED_REASON.csv", index=False
    )
    print(f"[SKIPPED] {reason}")


def find_gene_col(df):
    possible = ["gene", "genes", "gene_symbol", "symbol", "gene_name", "Gene"]
    for c in df.columns:
        if str(c).lower() in [x.lower() for x in possible]:
            return c
    return df.columns[0]


def clean_gene(x):
    if pd.isna(x):
        return None
    x = str(x).upper().strip()
    if x in ["", "NA", "NAN", "---", "NONE"]:
        return None
    return x.split(";")[0].split(",")[0].strip()


def normalize_tcga_id(x, n=16):
    return str(x).upper().replace(".", "-")[:n]


def orient_gene_by_sample(df):
    """
    Returns gene x sample matrix.
    Assumes genes are either index or columns.
    """
    df = df.copy()

    if df.shape[0] < df.shape[1]:
        df = df.T

    df.index = df.index.astype(str).str.upper()
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def safe_spearman(x, y):
    x = pd.Series(x).astype(float)
    y = pd.Series(y).astype(float)

    keep = x.notna() & y.notna()
    x = x[keep]
    y = y[keep]

    if len(x) < 4:
        return np.nan, np.nan

    if x.nunique() <= 1 or y.nunique() <= 1:
        return np.nan, np.nan

    try:
        rho, p = spearmanr(x, y)
    except Exception:
        return np.nan, np.nan

    if pd.isna(rho):
        return np.nan, np.nan

    return rho, p


def signature_score_z(rna, genes):
    keep = [g for g in genes if g in rna.index]

    if len(keep) == 0:
        return pd.Series(np.nan, index=rna.columns)

    mat = rna.loc[keep].copy()
    mat = mat.apply(pd.to_numeric, errors="coerce")

    std = mat.std(axis=1).replace(0, np.nan)
    z = mat.sub(mat.mean(axis=1), axis=0).div(std, axis=0)

    return z.mean(axis=0, skipna=True)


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

    if bridge is None or bridge.empty:
        write_skip(outdir, "Bridge gene file missing or empty.")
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

    if meth is not None and not meth.empty:
        meth.to_csv(outdir / "methylation_cpg_features_for_annotation.csv", index=False)

    base["CNV_evidence"] = base["CNV_evidence"].fillna(0).astype(int)
    base["Methylation_evidence"] = 0

    base["Multiomics_score"] = (
        base["Bridge_evidence"]
        + base["CNV_evidence"]
        + base["Methylation_evidence"]
    )

    base = base.sort_values(
        ["Multiomics_score", "CNV_evidence", "Gene"],
        ascending=[False, False, True]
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

    if rna is None or rna.empty:
        write_skip(outdir, "RNA file missing or empty.")
        return

    rna = orient_gene_by_sample(rna)

    signatures = {
        "Endothelial_score": ["PECAM1", "VWF", "CDH5", "KDR"],
        "CAF_score": ["FAP", "PDGFRB", "COL1A1", "COL1A2"],
        "Immune_score": ["PTPRC", "CD3D", "CD8A", "CD68"],
        "ECM_score": ["COL1A1", "COL1A2", "COL3A1", "FN1", "VCAN"],
        "Hypoxia_score": ["VEGFA", "CA9", "SLC2A1", "LDHA"]
    }

    scores = pd.DataFrame({
        name: signature_score_z(rna, genes)
        for name, genes in signatures.items()
    })

    scores.index.name = "Sample"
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

    if scores is None or scores.empty:
        write_skip(outdir, "Program scores missing or empty.")
        return

    if clinical is None or clinical.empty:
        write_skip(outdir, "Clinical file missing or empty.")
        return

    scores = scores.copy()
    scores.index = scores.index.map(normalize_tcga_id)

    id_col = None
    hpv_col = None

    for c in clinical.columns:
        cl = str(c).lower()
        if id_col is None and ("barcode" in cl or "submitter" in cl or "sample" in cl):
            id_col = c
        if hpv_col is None and "hpv" in cl:
            hpv_col = c

    if id_col is None or hpv_col is None:
        write_skip(outdir, "HPV column or sample ID column not found.")
        return

    clinical = clinical[[id_col, hpv_col]].copy()
    clinical.columns = ["Sample", "HPV"]
    clinical["Sample"] = clinical["Sample"].map(normalize_tcga_id)
    clinical = clinical.drop_duplicates("Sample").set_index("Sample")

    common = scores.index.intersection(clinical.index)

    if len(common) == 0:
        write_skip(outdir, "No common samples between program scores and clinical HPV table.")
        return

    out = scores.loc[common].join(clinical.loc[common])
    out.to_csv(outdir / "hpv_program_scores.csv")

    print("Saved:", outdir / "hpv_program_scores.csv")


# ============================================================
# LAYER 14 — MEDIATION CANDIDATE PATHWAYS
# ============================================================

def layer_14_mediation():
    print("\n===== LAYER 14: Mediation candidate pathways =====")
    outdir = Path("results/step_14_mediation")
    mkdir(outdir)

    p = safe_read("results/step_6_pathways/pathway_enrichment_results.csv")

    if p is None or p.empty:
        write_skip(outdir, "Pathway enrichment file missing or empty.")
        return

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

    geo = safe_read("data_raw/geo/geo_rna_processed.csv", index_col=0)

    if geo is None or geo.empty:
        write_skip(outdir, "GEO file missing: data_raw/geo/geo_rna_processed.csv")
        return

    geo = orient_gene_by_sample(geo)

    angio = ["VEGFA", "KDR", "PECAM1", "VWF", "FLT1"]
    emt = ["VIM", "FN1", "CDH2", "SNAI1", "ZEB1"]

    ang_score = signature_score_z(geo, angio)
    emt_score = signature_score_z(geo, emt)

    rho, p = safe_spearman(ang_score, emt_score)

    out = pd.DataFrame({
        "GEO_Angio_EMT_rho": [rho],
        "pvalue": [p],
        "n_samples": [geo.shape[1]],
        "angio_genes_found": [",".join([g for g in angio if g in geo.index])],
        "emt_genes_found": [",".join([g for g in emt if g in geo.index])]
    })

    out.to_csv(outdir / "geo_validation_summary.csv", index=False)

    print("Saved:", outdir / "geo_validation_summary.csv")


# ============================================================
# LAYER 16 — BOOTSTRAP STABILITY CLEAN VERSION
# ============================================================

def layer_16_bootstrap():
    print("\n===== LAYER 16: Bootstrap stability =====")
    outdir = Path("results/step_16_bootstrap")
    mkdir(outdir)

    rna = safe_read("data_processed_new/tcga_rna_oscc.csv", index_col=0)
    scores = safe_read("results/step_3_program_scores/program_scores.csv", index_col=0)

    if rna is None or rna.empty:
        write_skip(outdir, "RNA file missing or empty.")
        return

    if scores is None or scores.empty:
        write_skip(outdir, "Program scores missing or empty.")
        return

    rna = orient_gene_by_sample(rna)

    rna.columns = [normalize_tcga_id(x) for x in rna.columns]
    scores = scores.copy()
    scores.index = scores.index.map(normalize_tcga_id)

    common = pd.Index(rna.columns).intersection(scores.index)

    if len(common) < 10:
        write_skip(outdir, f"Too few common samples between RNA and scores: {len(common)}")
        return

    if "Angiogenesis_score" not in scores.columns:
        write_skip(outdir, "Angiogenesis_score missing from program_scores.csv.")
        return

    rna = rna.loc[:, common]
    scores = scores.loc[common]

    genes = rna.index.tolist()

    variances = rna.var(axis=1, skipna=True)
    genes = variances[variances > 0].sort_values(ascending=False).head(1000).index.tolist()

    if len(genes) == 0:
        write_skip(outdir, "No variable genes found for bootstrap.")
        return

    rows = []
    rng = np.random.default_rng(42)

    n_bootstrap = 50

    for i in range(n_bootstrap):
        sampled = rng.choice(common, size=len(common), replace=True)
        sampled = pd.Index(sampled)

        ang = scores.loc[sampled, "Angiogenesis_score"]

        if pd.Series(ang).nunique() <= 1:
            continue

        for g in genes:
            expr = rna.loc[g, sampled]
            rho, p = safe_spearman(expr, ang)

            if pd.isna(rho):
                continue

            rows.append([i, g, rho, p])

    if len(rows) == 0:
        write_skip(outdir, "No valid bootstrap correlations after removing constant vectors.")
        return

    out = pd.DataFrame(rows, columns=["Bootstrap", "Gene", "rho", "pvalue"])

    stab = (
        out.groupby("Gene")["rho"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "rho_mean", "std": "rho_sd", "count": "n_valid_bootstraps"})
    )

    stab["stability_score"] = stab["rho_mean"].abs() / (stab["rho_sd"].fillna(0) + 1e-6)
    stab = stab.sort_values(["stability_score", "rho_mean"], ascending=[False, False])

    out.to_csv(outdir / "bootstrap_all_correlations.csv", index=False)
    stab.to_csv(outdir / "bootstrap_stability.csv", index=False)

    print("Saved:", outdir / "bootstrap_stability.csv")


# ============================================================
# LAYER 17 — REGULATORY NETWORK
# ============================================================

def layer_17_network():
    print("\n===== LAYER 17: Regulatory network =====")
    outdir = Path("results/step_17_network")
    mkdir(outdir)

    mir = safe_read("results/step_6_mirna/mirna_bridge_correlations.csv")
    path = safe_read("results/step_6_pathways/pathway_enrichment_results.csv")

    made_any = False

    if mir is not None and not mir.empty:
        mir2 = mir.copy()

        if "FDR" in mir2.columns and "Spearman_r" in mir2.columns:
            mir2 = mir2[
                (pd.to_numeric(mir2["FDR"], errors="coerce") < 0.05)
                & (pd.to_numeric(mir2["Spearman_r"], errors="coerce") < -0.3)
            ]

        mir2.to_csv(outdir / "mirna_gene_edges.csv", index=False)
        print("Saved:", outdir / "mirna_gene_edges.csv")
        made_any = True

    if path is not None and not path.empty:
        path.head(20).to_csv(outdir / "top_pathways_network_context.csv", index=False)
        print("Saved:", outdir / "top_pathways_network_context.csv")
        made_any = True

    if not made_any:
        write_skip(outdir, "No miRNA or pathway files available for network layer.")


# ============================================================
# LAYER 18 — FINAL INTEGRATED RANKING
# ============================================================

def layer_18_ranking():
    print("\n===== LAYER 18: Final bridge gene ranking =====")
    outdir = Path("results/step_18_ranking")
    mkdir(outdir)

    bridge = safe_read("results/step_5_bridge_genes/bridge_genes_filtered_strict.csv")
    cnv = safe_read("results/step_9_cnv/significant_cnv_drivers.csv")
    ranking11 = safe_read("results/step_11_multiomics/multiomics_gene_ranking.csv")

    if bridge is None or bridge.empty:
        write_skip(outdir, "Strict bridge gene file missing or empty.")
        return

    gene_col = find_gene_col(bridge)
    bridge["Gene"] = bridge[gene_col].map(clean_gene)
    bridge = bridge.dropna(subset=["Gene"]).drop_duplicates("Gene")

    required = ["Angio_r", "EMT_r"]

    missing = [c for c in required if c not in bridge.columns]

    if len(missing) > 0:
        write_skip(outdir, f"Required correlation columns missing: {missing}")
        return

    bridge["Angio_r"] = pd.to_numeric(bridge["Angio_r"], errors="coerce")
    bridge["EMT_r"] = pd.to_numeric(bridge["EMT_r"], errors="coerce")

    bridge["score_abs_corr"] = (
        bridge["Angio_r"].abs() + bridge["EMT_r"].abs()
    ) / 2

    if cnv is not None and not cnv.empty:
        cnv_col = find_gene_col(cnv)
        cnv["Gene"] = cnv[cnv_col].map(clean_gene)
        cnv = cnv.dropna(subset=["Gene"]).drop_duplicates("Gene")
        cnv["CNV_evidence"] = 1
        bridge = bridge.merge(cnv[["Gene", "CNV_evidence"]], on="Gene", how="left")
    else:
        bridge["CNV_evidence"] = 0

    bridge["CNV_evidence"] = bridge["CNV_evidence"].fillna(0).astype(int)

    if ranking11 is not None and not ranking11.empty and "Gene" in ranking11.columns:
        ranking11["Gene"] = ranking11["Gene"].map(clean_gene)
        keep_cols = ["Gene"]
        if "Multiomics_score" in ranking11.columns:
            keep_cols.append("Multiomics_score")
        bridge = bridge.merge(ranking11[keep_cols], on="Gene", how="left")
    else:
        bridge["Multiomics_score"] = np.nan

    bridge["Multiomics_score"] = bridge["Multiomics_score"].fillna(1)

    bridge["Integrated_score"] = (
        2.0 * bridge["score_abs_corr"]
        + 1.0 * bridge["CNV_evidence"]
        + 0.5 * bridge["Multiomics_score"]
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

    if clinical is None or clinical.empty:
        write_skip(outdir, "Clinical file missing or empty.")
        return

    if scores is None or scores.empty:
        write_skip(outdir, "Program scores missing or empty.")
        return

    scores = scores.copy()
    scores.index = scores.index.map(normalize_tcga_id)

    id_col = None
    stage_col = None

    for c in clinical.columns:
        cl = str(c).lower()

        if id_col is None and ("barcode" in cl or "submitter" in cl or "sample" in cl):
            id_col = c

        if stage_col is None and "stage" in cl:
            stage_col = c

    if id_col is None or stage_col is None:
        write_skip(outdir, "Clinical sample ID or stage column missing.")
        return

    if "Interface_score" not in scores.columns:
        write_skip(outdir, "Interface_score missing from program_scores.csv.")
        return

    clinical = clinical[[id_col, stage_col]].copy()
    clinical.columns = ["Sample", "Stage"]
    clinical["Sample"] = clinical["Sample"].map(normalize_tcga_id)
    clinical = clinical.drop_duplicates("Sample").set_index("Sample")

    common = scores.index.intersection(clinical.index)

    if len(common) == 0:
        write_skip(outdir, "No common samples between clinical and program scores.")
        return

    df = scores.loc[common].join(clinical.loc[common])
    df["Stage_str"] = df["Stage"].astype(str).str.lower()

    early = df[df["Stage_str"].str.contains("stage i|stage ii", na=False)]["Interface_score"]
    late = df[df["Stage_str"].str.contains("stage iii|stage iv", na=False)]["Interface_score"]

    early = pd.to_numeric(early, errors="coerce").dropna()
    late = pd.to_numeric(late, errors="coerce").dropna()

    if len(early) > 3 and len(late) > 3:
        stat, p = mannwhitneyu(early, late, alternative="two-sided")
    else:
        stat, p = np.nan, np.nan

    out = pd.DataFrame({
        "n_early": [len(early)],
        "n_late": [len(late)],
        "mannwhitney_stat": [stat],
        "pvalue": [p],
        "early_median": [early.median() if len(early) else np.nan],
        "late_median": [late.median() if len(late) else np.nan],
        "late_minus_early_median": [
            (late.median() - early.median()) if len(early) and len(late) else np.nan
        ]
    })

    df.to_csv(outdir / "clinical_program_score_table.csv")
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
        write_skip(outdir, "No files found in data_raw/other_cancers/*.csv")
        return

    angio = ["VEGFA", "KDR", "PECAM1", "VWF", "FLT1"]
    emt = ["VIM", "FN1", "CDH2", "SNAI1", "ZEB1"]

    rows = []

    for fp in files:
        cancer = Path(fp).stem

        df = safe_read(fp, index_col=0)

        if df is None or df.empty:
            continue

        df = orient_gene_by_sample(df)

        ang = signature_score_z(df, angio)
        emt_score = signature_score_z(df, emt)

        rho, p = safe_spearman(ang, emt_score)

        rows.append([
            cancer,
            rho,
            p,
            df.shape[1],
            ",".join([g for g in angio if g in df.index]),
            ",".join([g for g in emt if g in df.index])
        ])

    if len(rows) == 0:
        write_skip(outdir, "No valid cross-cancer datasets could be analyzed.")
        return

    out = pd.DataFrame(rows, columns=[
        "Cancer",
        "Angio_EMT_rho",
        "pvalue",
        "n_samples",
        "angio_genes_found",
        "emt_genes_found"
    ])

    out = out.sort_values("Angio_EMT_rho", ascending=False)
    out.to_csv(outdir / "cross_cancer_validation_summary.csv", index=False)

    print("Saved:", outdir / "cross_cancer_validation_summary.csv")


# ============================================================
# MASTER RUN
# ============================================================

def main():
    mkdir("logs")
    mkdir("results")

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
    print("Generated result files:")

    for f in sorted(Path("results").glob("step_*/*")):
        if f.is_file():
            print(f)


if __name__ == "__main__":
    main()
