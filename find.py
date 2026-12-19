#!/usr/bin/env python3

import pandas as pd
from pathlib import Path

OUT = Path("results/data_inventory_layers_13_15_19_20")
OUT.mkdir(parents=True, exist_ok=True)

REPORT = OUT / "MASTER_DATA_INVENTORY_REPORT.txt"
REPORT.write_text("MASTER DATA INVENTORY FOR LAYERS 13, 15, 19, 20\n\n")

def log(x=""):
    print(x)
    with open(REPORT, "a") as f:
        f.write(str(x) + "\n")

def read_preview(path):
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, index_col=0, nrows=5), ""
        else:
            return pd.read_csv(path, sep=None, engine="python", index_col=0, nrows=5), ""
    except Exception as e:
        return None, str(e)

def gene_hit_count(path):
    test_genes = [
        "VEGFA","KDR","FLT1","VIM","FN1","COL1A1","COL1A2","COL3A1",
        "SPARC","PDGFRB","LAMA4","NID2","CD8A","PDCD1","CTLA4","CD274"
    ]
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, index_col=0)
        else:
            df = pd.read_csv(path, sep=None, engine="python", index_col=0)
        idx = set(map(str, df.index))
        hits = [g for g in test_genes if g in idx]
        return str(df.shape), len(hits), ";".join(hits)
    except Exception as e:
        return "", 0, str(e)[:120]

log("=" * 70)
log("1. CLINICAL DATA CHECK")
log("=" * 70)

clinical_files = [
    Path("data_processed_new/tcga_clinical_oscc.csv"),
    Path("data_processed_new/tcga_clinical_all.csv"),
    Path("data_processed/tcga_clinical_oscc.csv"),
    Path("data_processed/tcga_clinical_all.csv")
]

subtype_keys = ["hpv","p16","papilloma","viral","stage","grade","site","subdivision","smok","tobacco","alcohol","gender","sex"]
survival_keys = ["vital","death","survival","follow","days","recurrence","progression","disease_free","overall","pathologic","tumor","node","nodal","metastasis"]

for p in clinical_files:
    if not p.exists():
        continue

    clin = pd.read_csv(p)
    log(f"\nClinical file: {p}")
    log(f"Shape: {clin.shape}")

    subtype_rows = []
    survival_rows = []

    for c in clin.columns:
        lc = c.lower()
        vals = clin[c].dropna().astype(str)

        rec = {
            "column": c,
            "non_null": int(clin[c].notna().sum()),
            "unique_count": int(vals.nunique()),
            "top_values": " | ".join([f"{i}:{v}" for i, v in vals.value_counts().head(6).items()])
        }

        if any(k in lc for k in subtype_keys):
            subtype_rows.append(rec)

        if any(k in lc for k in survival_keys):
            survival_rows.append(rec)

    subtype_df = pd.DataFrame(subtype_rows)
    survival_df = pd.DataFrame(survival_rows)

    subtype_df.to_csv(OUT / f"{p.stem}_layer13_subtype_columns.csv", index=False)
    survival_df.to_csv(OUT / f"{p.stem}_layer19_survival_columns.csv", index=False)

    log(f"Layer 13 candidate columns: {len(subtype_df)}")
    if len(subtype_df):
        log(subtype_df.head(25).to_string(index=False))

    log(f"\nLayer 19 survival/outcome columns: {len(survival_df)}")
    if len(survival_df):
        log(survival_df.head(30).to_string(index=False))

log("\n" + "=" * 70)
log("2. GEO / GSE FILE CHECK")
log("=" * 70)

geo_keys = ["geo","gse","30784","gpl","expression","expr","matrix","probe"]
geo_rows = []

for p in Path(".").rglob("*"):
    if not p.is_file() or p.suffix.lower() not in [".csv",".tsv",".txt"]:
        continue
    if not any(k in str(p).lower() for k in geo_keys):
        continue

    prev, err = read_preview(p)
    shape, nhits, hits = ("", 0, "")
    if err == "" and p.stat().st_size < 400 * 1024 * 1024:
        shape, nhits, hits = gene_hit_count(p)

    geo_rows.append({
        "file": str(p),
        "size_MB": round(p.stat().st_size / 1024 / 1024, 3),
        "readable": err == "",
        "shape": shape,
        "gene_hits_count": nhits,
        "gene_hits": hits,
        "first_rows": "" if prev is None else ";".join(map(str, prev.index[:5])),
        "first_cols": "" if prev is None else ";".join(map(str, prev.columns[:5])),
        "error": err
    })

geo_df = pd.DataFrame(geo_rows)
geo_df.to_csv(OUT / "layer15_geo_candidate_files.csv", index=False)

log(f"GEO candidate files: {len(geo_df)}")
if len(geo_df):
    log(geo_df.sort_values("gene_hits_count", ascending=False).head(20).to_string(index=False))

log("\n" + "=" * 70)
log("3. CROSS-CANCER RNA FILE CHECK")
log("=" * 70)

cross_keys = ["rna","expression","expr","matrix","lusc","coad","read","gbm","brca","stad","paad","luad","hnsc","tcga"]
cross_rows = []

for d in ["data_processed_new","data_processed","data_raw","processed","results"]:
    root = Path(d)
    if not root.exists():
        continue

    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in [".csv",".tsv",".txt"]:
            continue
        if not any(k in str(p).lower() for k in cross_keys):
            continue

        prev, err = read_preview(p)
        shape, nhits, hits = ("", 0, "")
        if err == "" and p.stat().st_size < 400 * 1024 * 1024:
            shape, nhits, hits = gene_hit_count(p)

        cross_rows.append({
            "file": str(p),
            "size_MB": round(p.stat().st_size / 1024 / 1024, 3),
            "readable": err == "",
            "shape": shape,
            "gene_hits_count": nhits,
            "gene_hits": hits,
            "first_rows": "" if prev is None else ";".join(map(str, prev.index[:5])),
            "first_cols": "" if prev is None else ";".join(map(str, prev.columns[:5])),
            "error": err
        })

cross_df = pd.DataFrame(cross_rows)
cross_df.to_csv(OUT / "layer20_cross_cancer_candidate_files.csv", index=False)

log(f"Cross-cancer/RNA candidate files: {len(cross_df)}")
if len(cross_df):
    log(cross_df.sort_values("gene_hits_count", ascending=False).head(30).to_string(index=False))

log("\n" + "=" * 70)
log("4. CORE OSCC FILE CHECK")
log("=" * 70)

core_files = [
    "data_processed_new/tcga_rna_oscc.csv",
    "data_processed_new/tcga_mirna_oscc.csv",
    "data_processed_new/tcga_clinical_oscc.csv",
    "results/step_3_program_scores/program_scores.csv",
    "results/step_5_bridge_genes/top_300_bridge_genes.csv",
    "results/step_5_bridge_genes/bridge_genes_filtered_strict.csv",
    "results/step_6_pathways/pathway_enrichment_results.csv",
    "results/step_8_mirna/mirna_bridge_correlations_FDR_fixed.csv",
    "results/step_8_mirna/mirna_bridge_correlations_FDR_fixed_named.csv",
    "results/step_9_cnv/cnv_expression_associations.csv",
    "results/step_9_cnv/cnv_relaxed_drivers.csv",
    "results/final_figures/layer_10_better/Fig_10_discovery_pass_methylation_features.csv"
]

core = []
for fp in core_files:
    p = Path(fp)
    core.append({
        "file": fp,
        "exists": p.exists(),
        "size_MB": round(p.stat().st_size / 1024 / 1024, 3) if p.exists() else None
    })

core_df = pd.DataFrame(core)
core_df.to_csv(OUT / "core_oscc_file_check.csv", index=False)
log(core_df.to_string(index=False))

log("\nDONE")
log(f"Report saved to: {REPORT}")
PY
