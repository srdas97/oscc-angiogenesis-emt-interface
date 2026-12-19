#!/usr/bin/env python3

"""
MASTER PIPELINE: Layers 21–30 CLEAN VERSION

Layer 21: WSI inventory
Layer 22: Patch metadata scaffold
Layer 23: Image feature scaffold / optional handcrafted image features
Layer 24: Image–transcriptome alignment
Layer 25: Multimodal patient feature table
Layer 26: Risk clustering with QC
Layer 27: Target prioritization
Layer 28: Structure retrieval plan
Layer 29: fpocket preparation
Layer 30: Pocket summary

Run:
    cd /blue/rcstudents/sr.das/oscc_project
    python master_layer_21_30_clean.py
"""

import os
import glob
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import ConstantInputWarning
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore", category=ConstantInputWarning)

PROJECT = Path("/blue/rcstudents/sr.das/oscc_project")
os.chdir(PROJECT)


# ============================================================
# Utilities
# ============================================================

def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def write_skip(outdir, reason):
    mkdir(outdir)
    pd.DataFrame({"status": ["skipped"], "reason": [reason]}).to_csv(
        Path(outdir) / "SKIPPED_REASON.csv", index=False
    )
    print(f"[SKIPPED] {reason}")


def safe_read_csv(path, **kwargs):
    path = Path(path)

    if not path.exists():
        print(f"[MISSING] {path}")
        return None

    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError:
        print(f"[EMPTY CSV] {path}")
        return pd.DataFrame()
    except Exception as e:
        print(f"[READ ERROR] {path}: {e}")
        return None


def clean_gene(x):
    if pd.isna(x):
        return None
    x = str(x).upper().strip()
    if x in ["", "NA", "NAN", "---", "NONE"]:
        return None
    return x.split(";")[0].split(",")[0].strip()


def find_gene_col(df):
    for c in df.columns:
        if str(c).lower() in ["gene", "genes", "symbol", "gene_symbol", "gene_name"]:
            return c
    return df.columns[0]


def normalize_patient12(x):
    return str(x).upper().replace(".", "-")[:12]


def normalize_sample16(x):
    return str(x).upper().replace(".", "-")[:16]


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


# ============================================================
# Layer 21 — Histopathology slide inventory
# ============================================================

def layer_21_wsi_inventory():
    print("\n===== LAYER 21: WSI inventory =====")

    outdir = Path("results/step_21_wsi_inventory")
    mkdir(outdir)

    wsi_dir = Path("wsi")
    mkdir(wsi_dir)

    extensions = [
        "*.svs", "*.tif", "*.tiff", "*.ndpi", "*.mrxs",
        "*.png", "*.jpg", "*.jpeg"
    ]

    files = []
    for ext in extensions:
        files.extend(glob.glob(str(wsi_dir / "**" / ext), recursive=True))

    rows = []

    for f in files:
        p = Path(f)
        rows.append({
            "file_path": str(p),
            "file_name": p.name,
            "sample_guess": normalize_sample16(p.stem),
            "patient_guess": normalize_patient12(p.stem),
            "extension": p.suffix.lower(),
            "size_MB": round(p.stat().st_size / 1024 / 1024, 2)
        })

    columns = [
        "file_path",
        "file_name",
        "sample_guess",
        "patient_guess",
        "extension",
        "size_MB"
    ]

    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(outdir / "wsi_inventory.csv", index=False)

    summary = pd.DataFrame({
        "n_wsi_files": [len(df)],
        "wsi_folder": [str(wsi_dir.resolve())],
        "note": [
            "If n_wsi_files is 0, pathology layers 22–24 will be scaffold only."
        ]
    })

    summary.to_csv(outdir / "wsi_inventory_summary.csv", index=False)

    print("WSI files found:", len(df))
    print("Saved:", outdir / "wsi_inventory.csv")


# ============================================================
# Layer 22 — Patch metadata preparation
# ============================================================

def layer_22_patch_metadata():
    print("\n===== LAYER 22: Patch metadata =====")

    outdir = Path("results/step_22_patch_metadata")
    mkdir(outdir)

    inv = safe_read_csv("results/step_21_wsi_inventory/wsi_inventory.csv")

    columns = [
        "patient_id", "slide_id", "patch_id", "patch_path",
        "x", "y", "patch_size", "status"
    ]

    if inv is None or inv.empty:
        empty = pd.DataFrame(columns=columns)
        empty.to_csv(outdir / "patch_metadata.csv", index=False)
        write_skip(outdir, "No WSI files found in wsi/. Patch metadata scaffold saved.")
        return

    rows = []

    for _, row in inv.iterrows():
        patient = normalize_patient12(row["patient_guess"])
        slide = row["file_name"]
        slide_stem = Path(slide).stem

        for i in range(20):
            rows.append({
                "patient_id": patient,
                "slide_id": slide,
                "patch_id": f"{slide_stem}_patch_{i:04d}",
                "patch_path": f"wsi_patches/{slide_stem}_patch_{i:04d}.png",
                "x": i * 512,
                "y": i * 512,
                "patch_size": 512,
                "status": "placeholder_metadata_not_real_patch"
            })

    meta = pd.DataFrame(rows, columns=columns)
    meta.to_csv(outdir / "patch_metadata.csv", index=False)

    print("Saved:", outdir / "patch_metadata.csv")


# ============================================================
# Layer 23 — Image feature scaffold
# ============================================================

def layer_23_image_features():
    print("\n===== LAYER 23: Image feature scaffold =====")

    outdir = Path("results/step_23_image_features")
    mkdir(outdir)

    meta = safe_read_csv("results/step_22_patch_metadata/patch_metadata.csv")

    if meta is None or meta.empty:
        pd.DataFrame(columns=["patient_id"]).to_csv(
            outdir / "image_patient_features.csv", index=False
        )
        write_skip(outdir, "No real patch metadata available. Image feature layer skipped.")
        return

    # IMPORTANT:
    # This creates explicitly marked scaffold features only.
    # Do NOT use this as real CNN evidence for publication.
    rng = np.random.default_rng(42)

    feature_rows = []

    for _, row in meta.iterrows():
        d = {
            "patient_id": normalize_patient12(row["patient_id"]),
            "slide_id": row["slide_id"],
            "patch_id": row["patch_id"],
            "feature_status": "synthetic_placeholder_do_not_publish"
        }

        for i, val in enumerate(rng.normal(size=16)):
            d[f"image_placeholder_feat_{i:02d}"] = val

        feature_rows.append(d)

    patch_feat = pd.DataFrame(feature_rows)
    patch_feat.to_csv(outdir / "image_patch_features_PLACEHOLDER.csv", index=False)

    patient_feat = (
        patch_feat
        .groupby("patient_id")
        .mean(numeric_only=True)
        .reset_index()
    )

    patient_feat["feature_status"] = "synthetic_placeholder_do_not_publish"
    patient_feat.to_csv(outdir / "image_patient_features.csv", index=False)

    print("Saved:", outdir / "image_patch_features_PLACEHOLDER.csv")
    print("Saved:", outdir / "image_patient_features.csv")
    print("NOTE: These are placeholder features, not real CNN embeddings.")


# ============================================================
# Layer 24 — Image–transcriptome alignment
# ============================================================

def layer_24_image_transcriptome_alignment():
    print("\n===== LAYER 24: Image–transcriptome alignment =====")

    outdir = Path("results/step_24_image_transcriptome_alignment")
    mkdir(outdir)

    img = safe_read_csv("results/step_23_image_features/image_patient_features.csv")
    scores = safe_read_csv("results/step_3_program_scores/program_scores.csv", index_col=0)

    if img is None or img.empty:
        write_skip(outdir, "No image features available.")
        return

    if scores is None or scores.empty:
        write_skip(outdir, "Program scores missing.")
        return

    img = img.copy()
    scores = scores.copy()

    img["patient12"] = img["patient_id"].map(normalize_patient12)
    scores["patient12"] = scores.index.map(normalize_patient12)

    merged = img.merge(scores, on="patient12", how="inner")
    merged.to_csv(outdir / "image_transcriptome_aligned.csv", index=False)

    if merged.empty:
        write_skip(outdir, "No overlapping patients between image features and transcriptomic scores.")
        return

    image_cols = [
        c for c in merged.columns
        if c.startswith("image_placeholder_feat_")
    ]

    target_cols = [
        c for c in ["Angiogenesis_score", "EMT_score", "Interface_score"]
        if c in merged.columns
    ]

    rows = []

    for c in image_cols:
        for target in target_cols:
            rho, p = safe_spearman(merged[c], merged[target])
            if pd.isna(rho):
                continue
            rows.append([c, target, rho, p, merged.shape[0]])

    corr = pd.DataFrame(
        rows,
        columns=["Image_feature", "Program", "rho", "pvalue", "n_samples"]
    )

    corr.to_csv(outdir / "image_program_correlations.csv", index=False)

    note = pd.DataFrame({
        "warning": [
            "Image features are placeholders unless real WSI patches/CNN embeddings are added."
        ]
    })
    note.to_csv(outdir / "IMAGE_LAYER_WARNING.csv", index=False)

    print("Aligned samples:", merged.shape[0])
    print("Saved:", outdir / "image_transcriptome_aligned.csv")
    print("Saved:", outdir / "image_program_correlations.csv")


# ============================================================
# Layer 25 — Multimodal patient feature table
# ============================================================

def layer_25_multimodal_patient_table():
    print("\n===== LAYER 25: Multimodal patient feature table =====")

    outdir = Path("results/step_25_multimodal_features")
    mkdir(outdir)

    scores = safe_read_csv("results/step_3_program_scores/program_scores.csv", index_col=0)
    micro = safe_read_csv("results/step_12_microenvironment/microenvironment_scores.csv", index_col=0)
    img = safe_read_csv("results/step_23_image_features/image_patient_features.csv")

    if scores is None or scores.empty:
        write_skip(outdir, "Program scores missing.")
        return

    base = scores.copy()
    base["patient12"] = base.index.map(normalize_patient12)

    if micro is not None and not micro.empty:
        micro = micro.copy()
        micro["patient12"] = micro.index.map(normalize_patient12)
        base = base.merge(micro, on="patient12", how="left")

    if img is not None and not img.empty:
        img = img.copy()
        img["patient12"] = img["patient_id"].map(normalize_patient12)

        # keep image features but mark as placeholder
        base = base.merge(img, on="patient12", how="left")

    base.to_csv(outdir / "multimodal_patient_features.csv", index=False)

    print("Saved:", outdir / "multimodal_patient_features.csv")


# ============================================================
# Layer 26 — Risk clustering with QC
# ============================================================

def layer_26_risk_clustering():
    print("\n===== LAYER 26: Risk clustering =====")

    outdir = Path("results/step_26_risk_clustering")
    mkdir(outdir)

    df = safe_read_csv("results/step_25_multimodal_features/multimodal_patient_features.csv")

    if df is None or df.empty:
        write_skip(outdir, "Multimodal table missing or empty.")
        return

    candidate_features = [
        "Angiogenesis_score",
        "EMT_score",
        "Interface_score",
        "Endothelial_score",
        "CAF_score",
        "Immune_score",
        "ECM_score",
        "Hypoxia_score"
    ]

    features = [c for c in candidate_features if c in df.columns]

    if len(features) < 2:
        write_skip(outdir, "Not enough biologically meaningful numeric features for clustering.")
        return

    numeric = df[features].copy()
    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.fillna(numeric.median())

    if numeric.shape[0] < 10:
        write_skip(outdir, "Too few patients for clustering.")
        return

    X = StandardScaler().fit_transform(numeric)

    qc_rows = []

    for k in [2, 3, 4, 5]:
        if numeric.shape[0] <= k:
            continue

        model = KMeans(n_clusters=k, random_state=42, n_init=50)
        labels = model.fit_predict(X)

        try:
            sil = silhouette_score(X, labels)
        except Exception:
            sil = np.nan

        qc_rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": sil
        })

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(outdir / "clustering_qc.csv", index=False)

    # Use k=3 for biological Low/Intermediate/High grouping
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=50)
    labels = kmeans.fit_predict(X)

    out = df.copy()
    out["Risk_cluster"] = labels

    if "Interface_score" in out.columns:
        cluster_order = (
            out.groupby("Risk_cluster")["Interface_score"]
            .mean()
            .sort_values()
            .index
            .tolist()
        )

        if len(cluster_order) == 3:
            mapping = {
                cluster_order[0]: "Low",
                cluster_order[1]: "Intermediate",
                cluster_order[2]: "High"
            }
            out["Risk_group"] = out["Risk_cluster"].map(mapping)

    cluster_summary = (
        out.groupby("Risk_cluster")[features]
        .mean()
        .reset_index()
    )

    out.to_csv(outdir / "patient_risk_clusters.csv", index=False)
    cluster_summary.to_csv(outdir / "risk_cluster_summary.csv", index=False)

    print("Saved:", outdir / "patient_risk_clusters.csv")
    print("Saved:", outdir / "clustering_qc.csv")
    print("Saved:", outdir / "risk_cluster_summary.csv")


# ============================================================
# Layer 27 — Target prioritization
# ============================================================

def layer_27_target_prioritization():
    print("\n===== LAYER 27: Target prioritization =====")

    outdir = Path("results/step_27_target_prioritization")
    mkdir(outdir)

    ranking = safe_read_csv("results/step_18_ranking/integrated_bridge_gene_ranking.csv")
    bridge = safe_read_csv("results/step_5_bridge_genes/top_300_bridge_genes.csv")

    if ranking is None or ranking.empty:
        ranking = bridge

    if ranking is None or ranking.empty:
        write_skip(outdir, "No ranking or bridge gene file found.")
        return

    gene_col = find_gene_col(ranking)
    ranking["Gene"] = ranking[gene_col].map(clean_gene)
    ranking = ranking.dropna(subset=["Gene"]).drop_duplicates("Gene")

    known_druggable = {
        "EGFR", "MET", "AXL", "PDGFRB", "DDR2", "KDR", "FLT1", "VEGFA",
        "MTOR", "CDK4", "PARP1", "EZH2", "BRAF", "MMP2", "MMP9",
        "ITGA1", "ITGB1", "FGFR1", "FGFR2", "PDGFRA", "SRC"
    }

    extracellular_matrix_priority = {
        "COL1A1", "COL1A2", "COL3A1", "COL5A2", "COL6A3", "VCAN",
        "LAMA4", "NID2", "FBN1", "ADAMTS2", "ADAMTS12", "AEBP1"
    }

    ranking["Known_druggable_priority"] = ranking["Gene"].isin(known_druggable).astype(int)
    ranking["ECM_stromal_priority"] = ranking["Gene"].isin(extracellular_matrix_priority).astype(int)

    if "Integrated_score" in ranking.columns:
        base_score = pd.to_numeric(ranking["Integrated_score"], errors="coerce").fillna(0)
    elif "Multiomics_score" in ranking.columns:
        base_score = pd.to_numeric(ranking["Multiomics_score"], errors="coerce").fillna(0)
    elif "Mean_abs_r" in ranking.columns:
        base_score = pd.to_numeric(ranking["Mean_abs_r"], errors="coerce").fillna(0)
    else:
        base_score = pd.Series(0, index=ranking.index)

    ranking["Target_priority_score"] = (
        base_score
        + 1.0 * ranking["Known_druggable_priority"]
        + 0.5 * ranking["ECM_stromal_priority"]
    )

    ranking = ranking.sort_values("Target_priority_score", ascending=False)

    top = ranking.head(75).copy()
    top.to_csv(outdir / "prioritized_targets_top75.csv", index=False)
    top[["Gene"]].drop_duplicates().to_csv(
        outdir / "prioritized_target_genes.txt",
        index=False,
        header=False
    )

    print("Saved:", outdir / "prioritized_targets_top75.csv")
    print("Saved:", outdir / "prioritized_target_genes.txt")
    print(top[["Gene", "Target_priority_score"]].head(20))


# ============================================================
# Layer 28 — Structure retrieval plan
# ============================================================

def layer_28_structure_retrieval():
    print("\n===== LAYER 28: Structure retrieval plan =====")

    outdir = Path("results/step_28_structures")
    mkdir(outdir)
    mkdir("structures")

    targets = safe_read_csv("results/step_27_target_prioritization/prioritized_targets_top75.csv")

    if targets is None or targets.empty:
        write_skip(outdir, "No prioritized targets found.")
        return

    genes = targets["Gene"].dropna().astype(str).str.upper().unique().tolist()

    rows = []

    for g in genes:
        rows.append({
            "Gene": g,
            "AlphaFold_search": f"https://alphafold.ebi.ac.uk/search/text/{g}",
            "RCSB_search": f"https://www.rcsb.org/search?query={g}",
            "recommended_local_structure_path": f"structures/{g}.pdb",
            "status": "pending_manual_download_or_existing_structure"
        })

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "structure_retrieval_plan.csv", index=False)

    print("Saved:", outdir / "structure_retrieval_plan.csv")
    print("Place downloaded PDB files into: structures/")


# ============================================================
# Layer 29 — fpocket input preparation
# ============================================================

def layer_29_fpocket_prepare():
    print("\n===== LAYER 29: fpocket input preparation =====")

    outdir = Path("results/step_29_fpocket")
    mkdir(outdir)

    structure_files = sorted(glob.glob("structures/*.pdb"))

    rows = []

    for pdb in structure_files:
        p = Path(pdb)
        gene = p.stem.upper()

        rows.append({
            "Gene": gene,
            "PDB_file": str(p),
            "fpocket_command": f"fpocket -f {p}",
            "expected_output_dir": f"structures/{p.stem}_out"
        })

    df = pd.DataFrame(
        rows,
        columns=["Gene", "PDB_file", "fpocket_command", "expected_output_dir"]
    )

    df.to_csv(outdir / "fpocket_job_table.csv", index=False)

    sh = outdir / "run_fpocket_all.sh"

    with open(sh, "w") as f:
        f.write("#!/bin/bash\n")
        f.write("set -e\n\n")
        f.write("module load fpocket 2>/dev/null || true\n\n")
        f.write("echo 'Checking fpocket...'\n")
        f.write("which fpocket || { echo 'fpocket not found. Install/load fpocket first.'; exit 1; }\n\n")

        for _, row in df.iterrows():
            f.write(f"echo 'Running fpocket for {row['Gene']}'\n")
            f.write(row["fpocket_command"] + "\n\n")

    os.chmod(sh, 0o755)

    if df.empty:
        write_skip(outdir, "No PDB files found in structures/. fpocket script created but empty.")
    else:
        print("Structures found:", len(df))

    print("Saved:", outdir / "fpocket_job_table.csv")
    print("Saved:", sh)


# ============================================================
# Layer 30 — Pocket summary
# ============================================================

def layer_30_pocket_summary():
    print("\n===== LAYER 30: Pocket summary =====")

    outdir = Path("results/step_30_pocket_summary")
    mkdir(outdir)

    pocket_files = (
        glob.glob("structures/*_out/*_info.txt")
        + glob.glob("structures/*_out/pockets/*_info.txt")
    )

    rows = []

    for f in pocket_files:
        p = Path(f)

        gene = "UNKNOWN"
        for part in p.parts:
            if part.endswith("_out"):
                gene = part.replace("_out", "").upper()
                break

        pocket_id = p.stem

        d = {
            "Gene": gene,
            "Pocket_file": str(p),
            "Pocket_ID": pocket_id
        }

        try:
            text = p.read_text(errors="ignore")
            for line in text.splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    key = key.strip().replace(" ", "_")
                    val = val.strip()
                    d[key] = val
        except Exception:
            pass

        rows.append(d)

    df = pd.DataFrame(rows)

    if df.empty:
        df = pd.DataFrame(columns=["Gene", "Pocket_file", "Pocket_ID"])
        df.to_csv(outdir / "pocket_summary.csv", index=False)
        write_skip(outdir, "No fpocket output files found yet.")
        return

    df.to_csv(outdir / "pocket_summary.csv", index=False)

    print("Pocket info files found:", len(df))
    print("Saved:", outdir / "pocket_summary.csv")


# ============================================================
# Master Run
# ============================================================

def main():
    mkdir("results")

    layer_21_wsi_inventory()
    layer_22_patch_metadata()
    layer_23_image_features()
    layer_24_image_transcriptome_alignment()
    layer_25_multimodal_patient_table()
    layer_26_risk_clustering()
    layer_27_target_prioritization()
    layer_28_structure_retrieval()
    layer_29_fpocket_prepare()
    layer_30_pocket_summary()

    print("\n===== MASTER LAYERS 21–30 COMPLETE =====")
    print("\nGenerated files:")

    files = (
        sorted(Path("results").glob("step_21*/*"))
        + sorted(Path("results").glob("step_22*/*"))
        + sorted(Path("results").glob("step_23*/*"))
        + sorted(Path("results").glob("step_24*/*"))
        + sorted(Path("results").glob("step_25*/*"))
        + sorted(Path("results").glob("step_26*/*"))
        + sorted(Path("results").glob("step_27*/*"))
        + sorted(Path("results").glob("step_28*/*"))
        + sorted(Path("results").glob("step_29*/*"))
        + sorted(Path("results").glob("step_30*/*"))
    )

    for f in files:
        if f.is_file():
            print(f)


if __name__ == "__main__":
    main()
