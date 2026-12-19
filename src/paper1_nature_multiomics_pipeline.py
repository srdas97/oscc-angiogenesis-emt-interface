#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper 1: Integrated multiomics reveals an angiogenesis–EMT interface program
in aggressive oral squamous cell carcinoma

Robust HiPerGator-ready master pipeline.

Run:
    cd /blue/rcstudents/sr.das/oscc_project
    module load python/3.12
    python src/paper1_nature_multiomics_pipeline.py

Outputs:
    A new timestamped run is created every time.
    Existing Paper 1 results are never overwritten.

    results/paper1_nature_runs/<RUN_ID>/
    analysis/paper1_nature_runs/<RUN_ID>/figures/
    analysis/paper1_nature_runs/<RUN_ID>/tables/
    analysis/paper1_nature_runs/<RUN_ID>/logs/
"""

from pathlib import Path
from datetime import datetime
import sys
import logging
import warnings
import traceback
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
DATA_PROC = PROJECT_ROOT / "data_processed_new"
DATA_RAW = PROJECT_ROOT / "data_raw"

# -----------------------------------------------------------------------------
# SAFE OUTPUT MODE
# -----------------------------------------------------------------------------
# This script NEVER writes directly into old folders such as:
#   results/paper1_nature/
#   figures/paper1_nature/
#   tables/paper1_nature/
#   logs/paper1_nature/
#
# Instead, every run gets a fresh timestamped folder. This protects all existing
# results and makes each analysis reproducible.
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_ID = f"paper1_nature_run_{TIMESTAMP}"

OUT_RESULTS = PROJECT_ROOT / "results" / "paper1_nature_runs" / RUN_ID
OUT_ANALYSIS = PROJECT_ROOT / "analysis" / "paper1_nature_runs" / RUN_ID
OUT_FIGURES = OUT_ANALYSIS / "figures"
OUT_TABLES = OUT_ANALYSIS / "tables"
OUT_LOGS = OUT_ANALYSIS / "logs"

for d in [OUT_RESULTS, OUT_ANALYSIS, OUT_FIGURES, OUT_TABLES, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# LOGGING
# =============================================================================
LOG_FILE = OUT_LOGS / f"paper1_pipeline_{TIMESTAMP}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("paper1_nature")
logging.getLogger("fontTools").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

# =============================================================================
# SIGNATURES
# =============================================================================
ANGIO_GENES = [
    "VEGFA", "VEGFB", "VEGFC", "FLT1", "KDR", "NRP1", "NRP2",
    "ANGPT1", "ANGPT2", "TEK", "PECAM1", "CDH5", "ENG", "THBS1",
    "FGF2", "FGFR1", "PDGFRA", "PDGFRB", "COL4A1", "COL4A2",
    "MMP2", "MMP9", "CXCL8", "HIF1A", "EPAS1", "TGFB1", "TGFBR1", "TGFBR2",
]

EMT_GENES = [
    "VIM", "CDH2", "FN1", "SNAI1", "SNAI2", "TWIST1", "TWIST2",
    "ZEB1", "ZEB2", "CDH1", "OCLN", "TJP1", "CLDN4", "CLDN7",
    "KRT14", "KRT5", "KRT18", "MMP1", "MMP3", "MMP14", "TGFB1",
    "TGFB2", "ACTA2", "S100A4", "HMGA2", "FOXC2",
]

# =============================================================================
# PLOT STYLE REQUESTED BY USER
# =============================================================================
def apply_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.size": 12,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


apply_plot_style()

# =============================================================================
# MANIFEST
# =============================================================================
MANIFEST = []


def register_file(path, description=""):
    p = Path(path)
    MANIFEST.append({
        "path": str(p),
        "description": description,
        "size_bytes": p.stat().st_size if p.exists() else 0,
        "status": "OK" if p.exists() else "MISSING",
    })


def save_table(df, filename, description="", also_tables=True):
    """Save to results and optionally mirror to tables."""
    out = OUT_RESULTS / filename
    df.to_csv(out, index=False)
    register_file(out, description)
    if also_tables:
        out2 = OUT_TABLES / filename
        df.to_csv(out2, index=False)
        register_file(out2, description + " [tables copy]")
    return out


def write_warning(filename, reason, action=""):
    df = pd.DataFrame([{"status": "MISSING_OR_SKIPPED", "reason": reason, "action": action}])
    return save_table(df, filename, f"Warning/placeholder: {reason}")

# =============================================================================
# ROBUST HELPERS
# =============================================================================
def shorten_tcga(x, n=12):
    s = str(x).strip()
    return s[:n] if s.startswith("TCGA") else s


def is_tcga_like(x):
    return str(x).strip().startswith("TCGA")


def tcga_fraction(values, max_check=1000):
    vals = list(values)[:max_check]
    if not vals:
        return 0.0
    return sum(is_tcga_like(v) for v in vals) / len(vals)


def gene_symbol_fraction(values, max_check=2000):
    """Heuristic only. Detect likely HGNC gene symbols."""
    vals = [str(v).strip() for v in list(values)[:max_check]]
    if not vals:
        return 0.0
    good = 0
    for v in vals:
        if v.startswith("ENSG"):
            good += 1
        elif 2 <= len(v) <= 20 and any(c.isalpha() for c in v) and not v.startswith("TCGA"):
            good += 1
    return good / len(vals)


def cpg_fraction(values, max_check=1000):
    vals = list(values)[:max_check]
    if not vals:
        return 0.0
    return sum(str(v).strip().lower().startswith(("cg", "ch")) for v in vals) / len(vals)


def make_unique_index(df):
    if df.index.is_unique:
        return df
    log.warning("Duplicate feature IDs detected; collapsing duplicates by mean.")
    return df.groupby(df.index).mean(numeric_only=True)


def auto_orient_expression(df, label):
    """
    Return feature x sample matrix.
    Safer than shape-only orientation.
    """
    idx_tcga = tcga_fraction(df.index)
    col_tcga = tcga_fraction(df.columns)
    idx_gene = gene_symbol_fraction(df.index)
    col_gene = gene_symbol_fraction(df.columns)

    log.info(f"  [{label}] orientation signals: idx_TCGA={idx_tcga:.2f}, col_TCGA={col_tcga:.2f}, idx_gene={idx_gene:.2f}, col_gene={col_gene:.2f}")

    if col_tcga >= 0.30 and idx_tcga < 0.10:
        log.info(f"  [{label}] Using feature x sample orientation.")
        return df
    if idx_tcga >= 0.30 and col_tcga < 0.10:
        log.info(f"  [{label}] Transposing sample x feature to feature x sample.")
        return df.T

    if idx_gene >= 0.50 and col_gene < 0.50:
        log.info(f"  [{label}] Index looks feature-like; keeping orientation.")
        return df
    if col_gene >= 0.50 and idx_gene < 0.50:
        log.info(f"  [{label}] Columns look feature-like; transposing.")
        return df.T

    # Conservative fallback: for omics matrices, features usually exceed samples.
    # Only transpose if rows are clearly fewer than columns AND columns look more feature-like.
    if df.shape[0] < df.shape[1] and col_gene > idx_gene:
        log.warning(f"  [{label}] Ambiguous but columns look more feature-like; transposing.")
        return df.T

    log.warning(f"  [{label}] Ambiguous orientation; keeping as loaded to avoid unsafe transpose.")
    return df


def auto_orient_methylation(df):
    idx_cpg = cpg_fraction(df.index)
    col_cpg = cpg_fraction(df.columns)
    idx_tcga = tcga_fraction(df.index)
    col_tcga = tcga_fraction(df.columns)
    log.info(f"  [Methylation] orientation signals: idx_CpG={idx_cpg:.2f}, col_CpG={col_cpg:.2f}, idx_TCGA={idx_tcga:.2f}, col_TCGA={col_tcga:.2f}")
    if idx_cpg >= 0.30:
        return df
    if col_cpg >= 0.30:
        log.info("  [Methylation] Transposing to CpG x sample.")
        return df.T
    if idx_tcga >= 0.30 and col_tcga < 0.10:
        log.info("  [Methylation] Index looks sample-like; transposing.")
        return df.T
    log.warning("  [Methylation] Could not confidently detect CpG orientation; keeping as loaded.")
    return df


def bh_fdr(pvalues):
    """Benjamini-Hochberg FDR without statsmodels dependency."""
    p = np.asarray(pd.Series(pvalues).fillna(1.0), dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def zscore_rows(df):
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.subtract(mu, axis=0).divide(sd, axis=0)


def align_by_short_tcga(left_cols, right_cols):
    """Return sorted matched original labels for deterministic sample alignment."""
    left_map = {shorten_tcga(x): x for x in left_cols}
    right_map = {shorten_tcga(x): x for x in right_cols}
    common = sorted(set(left_map).intersection(right_map))
    return common, [left_map[k] for k in common], [right_map[k] for k in common]


def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 5 or np.nanstd(x[ok]) < 1e-12 or np.nanstd(y[ok]) < 1e-12:
        return np.nan, 1.0
    r, p = spearmanr(x[ok], y[ok])
    if np.isnan(r):
        return np.nan, 1.0
    return float(r), float(p) if not np.isnan(p) else 1.0



def detect_delimiter(path):
    """Detect comma vs tab delimiter from the first line.

    Important: some files are named .csv but are actually tab-delimited,
    e.g. methylation.csv from TCGA/Xena-style exports.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        first = handle.readline()
    if first.count("\t") > first.count(","):
        return "\t"
    if path.suffix.lower() == ".tsv":
        return "\t"
    return ","

# =============================================================================
# LOADERS
# =============================================================================
def load_required_matrix(path, label):
    if not path.exists():
        raise FileNotFoundError(f"[REQUIRED] Missing {label}: {path}")
    log.info(f"Loading {label}: {path}")
    sep = detect_delimiter(path)
    df = pd.read_csv(path, sep=sep, index_col=0, low_memory=False)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = auto_orient_expression(df, label)
    df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
    df = make_unique_index(df)
    log.info(f"  {label} final shape: {df.shape[0]} features x {df.shape[1]} samples")
    return df


def load_optional_matrix(path, label, methylation=False):
    if not path.exists():
        log.warning(f"[OPTIONAL] Missing {label}: {path}")
        return None
    try:
        log.info(f"Loading {label}: {path}")
        sep = detect_delimiter(path)
        df = pd.read_csv(path, sep=sep, index_col=0, low_memory=False)
        df = df.apply(pd.to_numeric, errors="coerce")
        df = auto_orient_methylation(df) if methylation else auto_orient_expression(df, label)
        df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
        df = make_unique_index(df)
        log.info(f"  {label} final shape: {df.shape[0]} features x {df.shape[1]} samples")
        return df
    except Exception as exc:
        log.error(f"Could not load optional {label}: {exc}")
        write_warning(f"{label.lower()}_load_error.csv", str(exc))
        return None


def load_clinical():
    path = DATA_PROC / "tcga_clinical_oscc.csv"
    if not path.exists():
        log.warning(f"[OPTIONAL] Missing clinical file: {path}")
        return None
    log.info(f"Loading clinical: {path}")
    df = pd.read_csv(path, index_col=0)
    log.info(f"  Clinical shape: {df.shape}")
    return df

# =============================================================================
# ANALYSIS STEPS
# =============================================================================
def compute_program_scores(rna):
    log.info("Computing RNA z-scores and program scores.")
    z = zscore_rows(rna)

    angio_found = [g for g in ANGIO_GENES if g in z.index]
    emt_found = [g for g in EMT_GENES if g in z.index]
    log.info(f"  Angiogenesis genes found: {len(angio_found)}/{len(ANGIO_GENES)}")
    log.info(f"  EMT genes found: {len(emt_found)}/{len(EMT_GENES)}")

    if len(angio_found) < 3:
        raise ValueError("Too few angiogenesis genes found in RNA matrix. Check gene symbols.")
    if len(emt_found) < 3:
        raise ValueError("Too few EMT genes found in RNA matrix. Check gene symbols.")

    scores = pd.DataFrame(index=rna.columns)
    scores["Angiogenesis_score"] = z.loc[angio_found].mean(axis=0)
    scores["EMT_score"] = z.loc[emt_found].mean(axis=0)
    scores["Interface_score"] = scores[["Angiogenesis_score", "EMT_score"]].mean(axis=1)

    save_table(scores.reset_index().rename(columns={"index": "sample_id"}), "program_scores.csv", "Program scores")
    return scores, z


def figure1(scores):
    x = scores["Angiogenesis_score"]
    y = scores["EMT_score"]
    rho, p = safe_spearman(x.values, y.values)
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x, y, s=22, alpha=0.65, edgecolors="none", rasterized=True)
    if len(x) >= 2:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, m * xs + b, lw=1.8)
    ax.set_xlabel("Angiogenesis score")
    ax.set_ylabel("EMT score")
    ax.set_title(f"Angiogenesis–EMT interface\nSpearman rho={rho:.3f}, p={p:.2e}, n={len(scores)}")
    out = OUT_FIGURES / "figure1_angio_emt_scatter.pdf"
    save_figure(out)
    register_file(out, "Figure 1: Angiogenesis vs EMT scatter")
    return rho, p


def gene_program_correlations(rna, scores):
    common = rna.columns.intersection(scores.index)
    if len(common) < 10:
        raise ValueError(f"Only {len(common)} common RNA-score samples. Check sample IDs.")
    rna_sub = rna[common]
    s = scores.loc[common]
    rows = []
    log.info(f"Computing gene-program correlations for {rna_sub.shape[0]} genes across {len(common)} samples.")
    for i, gene in enumerate(rna_sub.index):
        if i % 2000 == 0:
            log.info(f"  processed {i}/{rna_sub.shape[0]} genes")
        expr = rna_sub.loc[gene].values
        ra, pa = safe_spearman(expr, s["Angiogenesis_score"].values)
        re, pe = safe_spearman(expr, s["EMT_score"].values)
        ri, pi = safe_spearman(expr, s["Interface_score"].values)
        rows.append({
            "gene": gene,
            "rho_angio": ra, "pval_angio": pa,
            "rho_emt": re, "pval_emt": pe,
            "rho_interface": ri, "pval_interface": pi,
        })
    corr = pd.DataFrame(rows)
    corr["fdr_angio"] = bh_fdr(corr["pval_angio"])
    corr["fdr_emt"] = bh_fdr(corr["pval_emt"])
    corr["fdr_interface"] = bh_fdr(corr["pval_interface"])
    save_table(corr, "gene_program_correlations_full.csv", "All gene-program correlations")
    return corr


def identify_bridge_genes(corr, fdr_thresh=0.05, rho_thresh=0.25):
    corr = corr.copy()
    corr["mean_abs_rho_angio_emt"] = corr[["rho_angio", "rho_emt"]].abs().mean(axis=1)
    corr["mean_rho_angio_emt"] = corr[["rho_angio", "rho_emt"]].mean(axis=1)
    mask = (
        (corr["rho_angio"] > rho_thresh) &
        (corr["rho_emt"] > rho_thresh) &
        (corr["fdr_angio"] < fdr_thresh) &
        (corr["fdr_emt"] < fdr_thresh) &
        (corr["mean_abs_rho_angio_emt"] >= rho_thresh)
    )
    bridge = corr.loc[mask].sort_values("mean_rho_angio_emt", ascending=False).reset_index(drop=True)
    save_table(bridge, "bridge_genes_strict.csv", "Strict bridge genes")
    save_table(bridge.head(300), "top_300_bridge_genes.csv", "Top 300 bridge genes")
    log.info(f"Bridge genes found: {len(bridge)}")
    return bridge


def figure2(corr, bridge):
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    is_bridge = corr["gene"].isin(set(bridge["gene"])) if len(bridge) else pd.Series(False, index=corr.index)
    ax.scatter(corr.loc[~is_bridge, "rho_angio"], corr.loc[~is_bridge, "rho_emt"], s=5, alpha=0.25, rasterized=True, label="Other genes")
    if len(bridge):
        ax.scatter(bridge["rho_angio"], bridge["rho_emt"], s=16, alpha=0.85, rasterized=True, label=f"Bridge genes n={len(bridge)}")
        for _, row in bridge.head(12).iterrows():
            ax.annotate(row["gene"], (row["rho_angio"], row["rho_emt"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, lw=0.6, ls="--")
    ax.axvline(0, lw=0.6, ls="--")
    ax.set_xlabel("Spearman rho with angiogenesis")
    ax.set_ylabel("Spearman rho with EMT")
    ax.set_title("Gene-program correlation landscape")
    ax.legend(frameon=False)
    out = OUT_FIGURES / "figure2_correlation_landscape.pdf"
    save_figure(out)
    register_file(out, "Figure 2: correlation landscape")


def figure3(bridge):
    if len(bridge) == 0:
        write_warning("figure3_no_bridge_genes.csv", "No bridge genes passed strict threshold; Figure 3 not generated.")
        return
    top = bridge.head(20).copy()
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["gene"][::-1], top["mean_rho_angio_emt"][::-1])
    ax.set_xlabel("Mean rho: angiogenesis and EMT")
    ax.set_title("Top 20 bridge genes")
    out = OUT_FIGURES / "figure3_top20_bridge_genes.pdf"
    save_figure(out)
    register_file(out, "Figure 3: top bridge genes")


def pathway_step():
    legacy = PROJECT_ROOT / "results" / "step_6_pathways" / "pathway_enrichment_results.csv"
    out = OUT_RESULTS / "pathway_enrichment_results.csv"
    if not legacy.exists():
        df = pd.DataFrame([{
            "status": "MISSING",
            "reason": "No existing pathway enrichment file found.",
            "expected_file": str(legacy),
            "note": "No fake pathway enrichment was generated. Run enrichment separately and place result at expected_file."
        }])
        df.to_csv(out, index=False)
        register_file(out, "Pathway placeholder")
        return None
    pw = pd.read_csv(legacy)
    pw.to_csv(out, index=False)
    register_file(out, "Copied existing pathway enrichment results")
    return pw


def figure4_pathway(pw):
    if pw is None or len(pw) == 0 or "status" in pw.columns:
        out = OUT_FIGURES / "figure4_pathway_missing.txt"
        out.write_text("Pathway enrichment plot not generated because no valid pathway enrichment file was available.\n")
        register_file(out, "Figure 4 placeholder")
        return

    term_col = next((c for c in pw.columns if c.lower() in ["term", "pathway", "description", "name"]), None)
    p_col = next((c for c in pw.columns if any(k in c.lower() for k in ["adj", "fdr", "padj", "p.adjust"])), None)
    if p_col is None:
        p_col = next((c for c in pw.columns if "p" in c.lower()), None)
    if term_col is None or p_col is None:
        write_warning("pathway_column_detection_failed.csv", f"Could not detect term/p-value columns in pathway file. Columns={list(pw.columns)}")
        return
    sub = pw[[term_col, p_col]].copy()
    sub[p_col] = pd.to_numeric(sub[p_col], errors="coerce")
    sub = sub.dropna().sort_values(p_col).head(20)
    if len(sub) == 0:
        return
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(9, max(4, len(sub) * 0.4)))
    ax.barh(sub[term_col][::-1], -np.log10(sub[p_col].clip(lower=1e-300))[::-1])
    ax.set_xlabel("-log10(p/FDR)")
    ax.set_title("Bridge gene pathway enrichment")
    out = OUT_FIGURES / "figure4_pathway_enrichment.pdf"
    save_figure(out)
    register_file(out, "Figure 4: pathway enrichment")


def mirna_integration(mirna, scores, bridge, rna):
    if mirna is None:
        write_warning("mirna_program_correlations.csv", "miRNA input file missing.")
        return None
    common = mirna.columns.intersection(scores.index)
    if len(common) < 10:
        write_warning("mirna_program_correlations.csv", f"Too few miRNA-score matched samples: {len(common)}")
        return None
    top_bridge = [g for g in bridge["gene"].head(50).tolist() if g in rna.index]
    module = None
    if top_bridge:
        rna_common = rna.columns.intersection(common)
        module = zscore_rows(rna.loc[top_bridge, rna_common]).mean(axis=0)
    rows = []
    for mir in mirna.index:
        expr = mirna.loc[mir, common].values
        ri, pi = safe_spearman(expr, scores.loc[common, "Interface_score"].values)
        row = {"miRNA": mir, "rho_interface": ri, "pval_interface": pi}
        if module is not None:
            matched = [s for s in common if s in module.index]
            rb, pb = safe_spearman(mirna.loc[mir, matched].values, module.loc[matched].values)
            row.update({"rho_bridge_module": rb, "pval_bridge_module": pb})
        rows.append(row)
    df = pd.DataFrame(rows)
    df["fdr_interface"] = bh_fdr(df["pval_interface"])
    df = df.sort_values("pval_interface")
    save_table(df, "miRNA_program_correlations.csv", "miRNA-program correlations")

    apply_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    sig = df["fdr_interface"] < 0.05
    ax.scatter(df.loc[~sig, "rho_interface"], -np.log10(df.loc[~sig, "pval_interface"].clip(lower=1e-300)), s=8, alpha=0.3, rasterized=True)
    ax.scatter(df.loc[sig, "rho_interface"], -np.log10(df.loc[sig, "pval_interface"].clip(lower=1e-300)), s=16, alpha=0.8, rasterized=True)
    ax.axhline(-np.log10(0.05), lw=1, ls="--")
    ax.axvline(0, lw=0.6, ls="--")
    ax.set_xlabel("Spearman rho with Interface score")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title("miRNA-interface association")
    out = OUT_FIGURES / "figure_mirna_volcano.pdf"
    save_figure(out)
    register_file(out, "miRNA volcano-style plot")
    return df


def cnv_driver_scan(cnv, rna, bridge):
    if cnv is None:
        write_warning("cnv_expression_associations.csv", "CNV input file missing.")
        write_warning("cnv_relaxed_drivers.csv", "CNV input file missing.")
        write_warning("cnv_high_confidence_drivers.csv", "CNV input file missing.")
        return None, None
    common_short, cnv_cols, rna_cols = align_by_short_tcga(cnv.columns, rna.columns)
    log.info(f"CNV-RNA matched samples: {len(common_short)}")
    if len(common_short) < 10:
        write_warning("cnv_expression_associations.csv", f"Too few CNV-RNA matched samples: {len(common_short)}")
        return None, None
    genes = [g for g in bridge["gene"].tolist() if g in cnv.index and g in rna.index]
    rows = []
    for gene in genes:
        rho, p = safe_spearman(cnv.loc[gene, cnv_cols].values, rna.loc[gene, rna_cols].values)
        vals = pd.to_numeric(cnv.loc[gene, cnv_cols], errors="coerce")
        rows.append({
            "gene": gene,
            "rho_cnv_expr": rho,
            "pval_cnv_expr": p,
            "amp_fraction": float((vals >= 1).mean()),
            "del_fraction": float((vals <= -1).mean()),
            "n_samples": len(common_short),
        })
    df = pd.DataFrame(rows)
    if len(df) == 0:
        write_warning("cnv_expression_associations.csv", "No bridge genes were present in both CNV and RNA matrices.")
        return None, None
    df["fdr_cnv_expr"] = bh_fdr(df["pval_cnv_expr"])
    df = df.sort_values("pval_cnv_expr")
    save_table(df, "cnv_expression_associations.csv", "CNV-expression associations")
    relaxed = df[(df["pval_cnv_expr"] < 0.05) & (df["rho_cnv_expr"].abs() > 0.20)].copy()
    hc = df[(df["fdr_cnv_expr"] < 0.05) & (df["rho_cnv_expr"].abs() > 0.30)].copy()
    save_table(relaxed, "cnv_relaxed_drivers.csv", "Relaxed CNV drivers")
    save_table(hc, "cnv_high_confidence_drivers.csv", "High-confidence CNV drivers")

    top = df.sort_values("rho_cnv_expr", key=lambda s: s.abs(), ascending=False).head(20)
    if len(top):
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(top["gene"][::-1], top["rho_cnv_expr"][::-1])
        ax.axvline(0, lw=0.8)
        ax.set_xlabel("Spearman rho: CNV vs expression")
        ax.set_title("CNV-expression evidence in bridge genes")
        out = OUT_FIGURES / "figure_cnv_drivers.pdf"
        save_figure(out)
        register_file(out, "CNV driver barplot")
    return df, hc


def methylation_analysis(meth, scores):
    if meth is None:
        write_warning("methylation_interface_associations.csv", "Methylation input file missing.")
        write_warning("significant_methylation_features.csv", "Methylation input file missing.")
        return None, None
    common_short, meth_cols, score_ids = align_by_short_tcga(meth.columns, scores.index)
    log.info(f"Methylation-score matched samples: {len(common_short)}")
    if len(common_short) < 10:
        write_warning("methylation_interface_associations.csv", f"Too few methylation-score matched samples: {len(common_short)}")
        return None, None
    interface = scores.loc[score_ids, "Interface_score"].values
    rows = []
    n_cpg = meth.shape[0]
    for i, cpg in enumerate(meth.index):
        if i % 50000 == 0:
            log.info(f"  methylation CpG {i}/{n_cpg}")
        vals = meth.loc[cpg, meth_cols].values
        rho, p = safe_spearman(vals, interface)
        if not np.isnan(rho):
            rows.append({"cpg": cpg, "rho_interface": rho, "pval_interface": p})
    df = pd.DataFrame(rows)
    if len(df) == 0:
        write_warning("methylation_interface_associations.csv", "No valid CpG correlations computed.")
        return None, None
    df = df.sort_values("pval_interface")
    sig = df[(df["pval_interface"] < 1e-4) & (df["rho_interface"].abs() > 0.20)].copy()
    save_table(df, "methylation_interface_associations.csv", "CpG-interface methylation associations")
    save_table(sig, "significant_methylation_features.csv", "Significant CpG-interface methylation features")

    apply_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["rho_interface"], -np.log10(df["pval_interface"].clip(lower=1e-300)), s=3, alpha=0.15, rasterized=True)
    if len(sig):
        ax.scatter(sig["rho_interface"], -np.log10(sig["pval_interface"].clip(lower=1e-300)), s=5, alpha=0.8, rasterized=True)
    ax.axhline(-np.log10(1e-4), lw=1, ls="--")
    ax.axvline(0.20, lw=0.7, ls=":")
    ax.axvline(-0.20, lw=0.7, ls=":")
    ax.axvline(0, lw=0.6, ls="--")
    ax.set_xlabel("Spearman rho with Interface score")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title("Methylation-interface CpG associations")
    out = OUT_FIGURES / "figure_methylation_volcano.pdf"
    save_figure(out)
    register_file(out, "Methylation volcano-like plot")
    return df, sig


def detect_annotation_columns(ann):
    """Robustly detect CpG/probe and gene-symbol columns in Illumina 450K annotation."""
    cols = list(ann.columns)
    lower = {c: str(c).lower().strip() for c in cols}

    cpg_priority = [
        "name", "cpg", "cpg_id", "cpgid", "probe_id", "probeid", "ilmnid", "id",
        "unnamed: 0", "x"
    ]
    cpg_col = None
    for target in cpg_priority:
        for c in cols:
            if lower[c] == target:
                cpg_col = c
                break
        if cpg_col is not None:
            break

    if cpg_col is None:
        for c in cols:
            vals = ann[c].astype(str).head(200)
            if vals.str.match(r"^cg\d+", na=False).mean() > 0.5:
                cpg_col = c
                break

    if cpg_col is None:
        cpg_col = cols[0]

    gene_priority_exact = [
        "ucsc_refgene_name", "ucsc_refgene_name.", "refgene_name", "gene",
        "gene_symbol", "genesymbol", "symbol", "hgnc_symbol"
    ]
    gene_col = None
    for target in gene_priority_exact:
        for c in cols:
            if lower[c] == target:
                gene_col = c
                break
        if gene_col is not None:
            break

    if gene_col is None:
        gene_candidates = [
            c for c in cols
            if ("gene" in lower[c] or "symbol" in lower[c])
            and "group" not in lower[c]
            and "relation" not in lower[c]
            and "acc" not in lower[c]
        ]
        if gene_candidates:
            gene_col = gene_candidates[0]

    return cpg_col, gene_col


def write_rda_conversion_helper():
    """If the Bioconductor .rda annotation package exists, write an R helper script for conversion."""
    rda_path = DATA_RAW / "xena" / "IlluminaHumanMethylation450kanno.ilmn12.hg19" / "data" / "IlluminaHumanMethylation450kanno.ilmn12.hg19.rda"
    helper = OUT_RESULTS / "convert_450k_annotation_helper.R"
    if rda_path.exists():
        r_code = f"""# Auto-generated helper to convert Illumina 450K annotation RDA to CSV
# Run from project root:
#   module load R
#   Rscript {helper}

load("{rda_path}")
print(ls())
obj <- get(ls()[1])
anno_df <- as.data.frame(obj)
dir.create("{DATA_RAW / 'annotation'}", recursive=TRUE, showWarnings=FALSE)
write.csv(anno_df, "{DATA_RAW / 'annotation' / '450k_annotation.csv'}", row.names=TRUE)
cat("Saved annotation CSV to: {DATA_RAW / 'annotation' / '450k_annotation.csv'}\n")
cat("Rows:", nrow(anno_df), "\n")
cat("Cols:", ncol(anno_df), "\n")
"""
        helper.write_text(r_code)
        register_file(helper, "Helper R script to convert 450K annotation RDA to CSV")
        return helper
    return None


def methylation_gene_mapping(sig):
    if sig is None or len(sig) == 0:
        write_warning("methylation_gene_summary.csv", "No significant methylation CpGs to map.")
        return None

    ann_path = DATA_RAW / "annotation" / "450k_annotation.csv"
    if not ann_path.exists():
        out = OUT_RESULTS / "methylation_cpg_only_no_annotation.csv"
        sig.to_csv(out, index=False)
        register_file(out, "CpG-only methylation results because annotation is missing")
        helper = write_rda_conversion_helper()
        msg = f"Annotation file missing: {ann_path}. No fake CpG-to-gene mapping performed."
        if helper is not None:
            msg += f" RDA package was found; conversion helper written to: {helper}"
        write_warning("methylation_gene_summary.csv", msg)
        log.warning(msg)
        return None

    log.info(f"Loading methylation annotation: {ann_path}")
    try:
        ann = pd.read_csv(ann_path, low_memory=False)
    except Exception as exc:
        write_warning("methylation_gene_summary.csv", f"Could not read annotation CSV: {ann_path}. Error: {exc}")
        return None

    if ann.shape[1] < 2:
        write_warning("methylation_gene_summary.csv", f"Annotation file has too few columns: shape={ann.shape}")
        return None

    cpg_col, gene_col = detect_annotation_columns(ann)
    detect_out = OUT_RESULTS / "methylation_annotation_column_detection.csv"
    pd.DataFrame([{
        "annotation_file": str(ann_path),
        "n_rows": ann.shape[0],
        "n_cols": ann.shape[1],
        "detected_cpg_col": cpg_col,
        "detected_gene_col": gene_col,
        "all_columns_preview": ";".join(map(str, ann.columns[:50]))
    }]).to_csv(detect_out, index=False)
    register_file(detect_out, "Methylation annotation column detection")

    if gene_col is None:
        write_warning("methylation_gene_summary.csv", f"Could not detect gene column in annotation. Columns={list(ann.columns)}")
        return None

    amap = ann[[cpg_col, gene_col]].copy()
    amap.columns = ["cpg", "gene"]
    amap["cpg"] = amap["cpg"].astype(str).str.strip()
    amap["gene"] = amap["gene"].astype(str).str.strip()
    amap = amap[(amap["cpg"].str.match(r"^cg\d+", na=False)) & (amap["gene"] != "") & (amap["gene"].str.lower() != "nan")]

    if len(amap) == 0:
        write_warning("methylation_gene_summary.csv", "Annotation loaded but no valid cg IDs with gene symbols were detected.")
        return None

    merged = sig.merge(amap, on="cpg", how="left").dropna(subset=["gene"])
    if len(merged) == 0:
        write_warning("methylation_gene_summary.csv", "Significant CpGs did not overlap annotation CpG IDs.")
        return None

    expanded_rows = []
    for _, row in merged.iterrows():
        raw_genes = str(row["gene"]).replace(",", ";").replace("|", ";").split(";")
        for g in raw_genes:
            g = g.strip()
            if g and g.lower() != "nan" and not g.startswith("---"):
                expanded_rows.append({
                    "cpg": row["cpg"],
                    "gene": g,
                    "rho_interface": row["rho_interface"],
                    "pval_interface": row["pval_interface"],
                })

    if not expanded_rows:
        write_warning("methylation_gene_summary.csv", "Annotation overlap found, but no gene symbols remained after splitting/cleaning.")
        return None

    exp = pd.DataFrame(expanded_rows)
    mapped_cpg_out = OUT_RESULTS / "methylation_significant_cpg_gene_mapped_long.csv"
    exp.to_csv(mapped_cpg_out, index=False)
    register_file(mapped_cpg_out, "Long table of significant CpGs mapped to genes")

    summary = exp.groupby("gene").agg(
        n_cpgs=("cpg", "count"),
        mean_rho=("rho_interface", "mean"),
        median_rho=("rho_interface", "median"),
        min_pval=("pval_interface", "min"),
        max_abs_rho=("rho_interface", lambda x: float(np.nanmax(np.abs(x)))),
        n_hypermethylated_like=("rho_interface", lambda x: int((x > 0).sum())),
        n_hypomethylated_like=("rho_interface", lambda x: int((x < 0).sum())),
    ).reset_index()

    summary["methylation_evidence_score"] = summary["n_cpgs"].clip(upper=10) / 10 + summary["max_abs_rho"].fillna(0)
    summary = summary.sort_values(["methylation_evidence_score", "min_pval"], ascending=[False, True])
    save_table(summary, "methylation_gene_summary.csv", "Mapped methylation gene summary")
    log.info(f"Mapped significant methylation CpGs to {len(summary)} genes using {len(exp)} CpG-gene links.")
    return summary

def multiomics_integration(bridge, cnv_hc, meth_sig, meth_gene):
    if len(bridge) == 0:
        write_warning("multiomics_gene_ranking.csv", "No bridge genes available for multiomics ranking.")
        return pd.DataFrame()
    rank = bridge[["gene", "rho_angio", "rho_emt", "rho_interface", "mean_rho_angio_emt"]].copy()
    rank["bridge_evidence"] = 1
    rank["cnv_evidence"] = rank["gene"].isin(set(cnv_hc["gene"]) if cnv_hc is not None and len(cnv_hc) else set()).astype(int)
    if meth_gene is not None and len(meth_gene):
        rank["methylation_gene_evidence"] = rank["gene"].isin(set(meth_gene["gene"])).astype(int)
        rank["methylation_cpg_only_evidence"] = 0
    else:
        rank["methylation_gene_evidence"] = 0
        rank["methylation_cpg_only_evidence"] = int(meth_sig is not None and len(meth_sig) > 0)
    rank["multiomics_score"] = (
        rank["mean_rho_angio_emt"] +
        0.30 * rank["cnv_evidence"] +
        0.20 * rank["methylation_gene_evidence"]
    )
    rank = rank.sort_values("multiomics_score", ascending=False)
    save_table(rank, "multiomics_gene_ranking.csv", "Integrated multiomics gene ranking")
    return rank


def figure5(rank):
    if rank is None or len(rank) == 0:
        return
    top = rank.head(30).copy()
    cols = ["bridge_evidence", "cnv_evidence", "methylation_gene_evidence"]
    mat = top.set_index("gene")[cols]
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(5.8, max(5, len(mat) * 0.35)))
    im = ax.imshow(mat.values, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("_", " ").title() for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.index, fontsize=8)
    ax.set_title("Multiomics evidence: top bridge genes")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    out = OUT_FIGURES / "figure5_multiomics_heatmap.pdf"
    save_figure(out)
    register_file(out, "Figure 5: multiomics evidence heatmap")


def detect_clinical_columns(clin):
    rows = []
    for col in clin.columns:
        cl = col.lower()
        dtype = "unknown"
        if any(k in cl for k in ["stage", "ajcc", "pathologic_stage", "clinical_stage"]):
            dtype = "stage"
        elif any(k in cl for k in ["vital", "death", "dead", "status", "event"]):
            dtype = "vital_status"
        elif any(k in cl for k in ["days_to", "survival", "os_time", "follow", "time"]):
            dtype = "survival_time"
        elif "age" in cl:
            dtype = "age"
        elif any(k in cl for k in ["patient", "barcode", "sample", "submitter"]):
            dtype = "patient_id"
        rows.append({"column": col, "detected_type": dtype})
    det = pd.DataFrame(rows)
    save_table(det, "clinical_column_detection.csv", "Clinical column detection")
    return det


def classify_stage(x):
    s = str(x).upper().replace("STAGE", "").replace("PATHOLOGIC", "").replace("CLINICAL", "").strip()
    if s in ["I", "IA", "IB", "II", "IIA", "IIB"]:
        return "early"
    if s in ["III", "IIIA", "IIIB", "IIIC", "IV", "IVA", "IVB", "IVC"]:
        return "late"
    if "IV" in s or "III" in s:
        return "late"
    if s.startswith("I") or s.startswith("II"):
        return "early"
    return np.nan


def clinical_analysis(clin, scores):
    if clin is None:
        write_warning("clinical_column_detection.csv", "Clinical file missing.")
        write_warning("clinical_interface_association.csv", "Clinical file missing.")
        return None
    det = detect_clinical_columns(clin)
    common_short, clin_ids, score_ids = align_by_short_tcga(clin.index, scores.index)
    if len(common_short) < 5:
        write_warning("clinical_interface_association.csv", f"Too few clinical-score matched samples: {len(common_short)}")
        return {"det": det, "matched": None}
    csub = clin.loc[clin_ids].copy()
    csub.index = common_short
    score = scores.loc[score_ids, "Interface_score"].copy()
    score.index = common_short
    rows = []
    stage_cols = det.loc[det["detected_type"] == "stage", "column"].tolist()
    for col in stage_cols:
        grp = csub[col].map(classify_stage)
        early = score.loc[grp == "early"].dropna()
        late = score.loc[grp == "late"].dropna()
        if len(early) >= 3 and len(late) >= 3:
            stat, p = mannwhitneyu(early, late, alternative="two-sided")
            rows.append({
                "stage_column": col,
                "n_early": len(early), "n_late": len(late),
                "median_early": early.median(), "median_late": late.median(),
                "mannwhitney_U": stat, "pval": p,
            })
    if rows:
        save_table(pd.DataFrame(rows), "clinical_interface_association.csv", "Clinical association with Interface score")
    else:
        write_warning("clinical_interface_association.csv", "No usable stage column or insufficient early/late groups.")
    return {"det": det, "matched_clin": csub, "matched_score": score}


def survival_prep(clin, scores, clinical_result):
    if clin is None or clinical_result is None:
        write_warning("survival_ready_table.csv", "Clinical data missing; survival table not prepared.")
        return
    det = clinical_result["det"]
    vital = det.loc[det["detected_type"] == "vital_status", "column"].tolist()
    time = det.loc[det["detected_type"] == "survival_time", "column"].tolist()
    common_short, clin_ids, score_ids = align_by_short_tcga(clin.index, scores.index)
    if not vital or not time or len(common_short) < 5:
        write_warning("survival_ready_table.csv", f"Survival columns not detected or too few samples. vital={vital}, time={time}, n={len(common_short)}")
        return
    surv = clin.loc[clin_ids, vital + time].copy()
    surv.insert(0, "sample_short_id", common_short)
    surv["Interface_score"] = scores.loc[score_ids, "Interface_score"].values
    save_table(surv, "survival_ready_table.csv", "Survival-ready clinical table")


def geo_validation():
    geo_dir = DATA_RAW / "geo"
    if not geo_dir.exists():
        write_warning("geo_validation_summary.csv", "data_raw/geo directory missing.")
        return
    files = sorted(list(geo_dir.glob("*.csv")) + list(geo_dir.glob("*.tsv")))
    if not files:
        write_warning("geo_validation_summary.csv", "No .csv or .tsv GEO files found in data_raw/geo.")
        return
    rows = []
    for f in files:
        try:
            sep = "\t" if f.suffix.lower() == ".tsv" else ","
            g = pd.read_csv(f, sep=sep, index_col=0).apply(pd.to_numeric, errors="coerce")
            g = auto_orient_expression(g, f"GEO {f.name}")
            z = zscore_rows(g)
            ag = [x for x in ANGIO_GENES if x in z.index]
            eg = [x for x in EMT_GENES if x in z.index]
            if len(ag) < 3 or len(eg) < 3:
                rows.append({"file": f.name, "status": "INSUFFICIENT_SIGNATURE_GENES", "angio_genes": len(ag), "emt_genes": len(eg)})
                continue
            a = z.loc[ag].mean(axis=0)
            e = z.loc[eg].mean(axis=0)
            rho, p = safe_spearman(a.values, e.values)
            rows.append({"file": f.name, "status": "OK", "n_samples": g.shape[1], "angio_genes": len(ag), "emt_genes": len(eg), "spearman_rho": rho, "pval": p})
        except Exception as exc:
            rows.append({"file": f.name, "status": "ERROR", "error": str(exc)})
    save_table(pd.DataFrame(rows), "geo_validation_summary.csv", "GEO validation summary")


def bootstrap(scores, n_boot=200):
    x = scores["Angiogenesis_score"].values
    y = scores["EMT_score"].values
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    rng = np.random.default_rng(42)
    rhos = []
    for _ in range(n_boot):
        idx = rng.choice(len(x), size=len(x), replace=True)
        rho, _ = safe_spearman(x[idx], y[idx])
        rhos.append(rho)
    df = pd.DataFrame({"bootstrap_rho": rhos})
    save_table(df, "bootstrap_rhos.csv", "Bootstrap Angio-EMT correlations")
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(rhos, bins=30)
    ax.axvline(np.nanmedian(rhos), lw=2)
    ax.set_xlabel("Bootstrap Spearman rho")
    ax.set_ylabel("Frequency")
    ax.set_title("Bootstrap robustness of Angio-EMT correlation")
    out = OUT_FIGURES / "figure_bootstrap_histogram.pdf"
    save_figure(out)
    register_file(out, "Bootstrap histogram")


def figure6_schematic():
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.set_title("Integrated multiomics model of the OSCC Angio–EMT interface", fontweight="bold")
    boxes = [
        (1.0, 2.5, "OSCC"),
        (3.2, 2.5, "Angio–EMT\ninterface"),
        (5.5, 3.5, "ECM / stroma\nremodeling"),
        (5.5, 1.5, "Invasion /\naggression"),
        (8.0, 2.5, "CNV + methylation\nregulation"),
        (10.7, 2.5, "Target\nprioritization"),
    ]
    for x, y, text in boxes:
        rect = mpatches.FancyBboxPatch((x - 0.8, y - 0.45), 1.6, 0.9, boxstyle="round,pad=0.05", edgecolor="black", facecolor="lightgray")
        ax.add_patch(rect)
        ax.text(x, y, text, ha="center", va="center", fontsize=10, fontweight="bold")
    arrows = [(1.8,2.5,2.4,2.5), (4.0,2.7,4.7,3.3), (4.0,2.3,4.7,1.7), (6.3,2.5,7.2,2.5), (8.8,2.5,9.9,2.5)]
    for x1,y1,x2,y2 in arrows:
        ax.annotate("", xy=(x2,y2), xytext=(x1,y1), arrowprops=dict(arrowstyle="->", lw=1.5))
    out = OUT_FIGURES / "figure6_summary_schematic.pdf"
    save_figure(out)
    register_file(out, "Figure 6 summary schematic")


def write_manifest():
    for e in MANIFEST:
        p = Path(e["path"])
        e["size_bytes"] = p.stat().st_size if p.exists() else 0
        e["status"] = "OK" if p.exists() else "MISSING"
    df = pd.DataFrame(MANIFEST)
    out = OUT_RESULTS / "final_results_manifest.csv"
    df.to_csv(out, index=False)
    return df

# =============================================================================
# MAIN
# =============================================================================
def main():
    log.info("=" * 80)
    log.info("Paper 1 Nature-level multiomics pipeline started")
    log.info("=" * 80)

    try:
        rna = load_required_matrix(DATA_PROC / "tcga_rna_oscc.csv", "RNA")
        mirna = load_optional_matrix(DATA_PROC / "tcga_mirna_oscc.csv", "miRNA")
        clinical = load_clinical()
        cnv = load_optional_matrix(DATA_RAW / "xena" / "TCGA_HNSC_GISTIC2.tsv", "CNV")
        meth = load_optional_matrix(DATA_RAW / "methylation" / "methylation.csv", "Methylation", methylation=True)

        scores, z = compute_program_scores(rna)
        main_rho, main_p = figure1(scores)

        corr = gene_program_correlations(rna, scores)
        bridge = identify_bridge_genes(corr)
        figure2(corr, bridge)
        figure3(bridge)

        pw = pathway_step()
        figure4_pathway(pw)

        mirna_df = mirna_integration(mirna, scores, bridge, rna)
        cnv_assoc, cnv_hc = cnv_driver_scan(cnv, rna, bridge)

        meth_corr, meth_sig = methylation_analysis(meth, scores)
        meth_gene = methylation_gene_mapping(meth_sig)

        rank = multiomics_integration(bridge, cnv_hc, meth_sig, meth_gene)
        figure5(rank)

        clinical_result = clinical_analysis(clinical, scores)
        survival_prep(clinical, scores, clinical_result)
        geo_validation()
        bootstrap(scores, 200)
        figure6_schematic()

        manifest = write_manifest()

        fig_paths = [e["path"] for e in MANIFEST if Path(e["path"]).suffix.lower() in [".pdf", ".png"] and "figure" in Path(e["path"]).name.lower()]
        print("\n" + "=" * 80)
        print("PAPER 1 PIPELINE COMPLETED")
        print("=" * 80)
        print(f"OSCC samples: {rna.shape[1]}")
        print(f"Bridge genes: {len(bridge)}")
        print(f"CNV high-confidence drivers: {0 if cnv_hc is None else len(cnv_hc)}")
        print(f"Significant methylation CpGs: {0 if meth_sig is None else len(meth_sig)}")
        print(f"Mapped methylation genes: {0 if meth_gene is None else len(meth_gene)}")
        print(f"Angio-EMT Spearman rho: {main_rho:.3f}, p={main_p:.2e}")
        print(f"Run ID:  {RUN_ID}")
        print(f"Results: {OUT_RESULTS}")
        print(f"Analysis:{OUT_ANALYSIS}")
        print(f"Figures: {OUT_FIGURES}")
        print(f"Tables:  {OUT_TABLES}")
        print(f"Logs:    {OUT_LOGS}")
        print("Figure paths:")
        for p in fig_paths:
            print(f"  {p}")
        print(f"Manifest: {OUT_RESULTS / 'final_results_manifest.csv'}")
        print(f"Log file: {LOG_FILE}")
        print("=" * 80)
        log.info("Pipeline completed successfully.")

    except Exception as exc:
        err = OUT_LOGS / f"pipeline_error_{TIMESTAMP}.txt"
        err.write_text(traceback.format_exc())
        log.error(f"Pipeline failed: {exc}")
        log.error(f"Full traceback saved to: {err}")
        raise


if __name__ == "__main__":
    main()

