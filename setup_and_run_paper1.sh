#!/bin/bash
#SBATCH --job-name=OSCC_P1_GPU
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --output=logs/paper1_master_%j.out
#SBATCH --error=logs/paper1_master_%j.err

set -euo pipefail

# ============================================================
# PAPER 1
# Integrated multiomics analysis of the Angiogenesis–EMT
# interface in oral squamous cell carcinoma
# ============================================================

PROJECT="/blue/rcstudents/sr.das/oscc_project"
cd "$PROJECT"

echo "============================================"
echo "OSCC PAPER 1 MASTER PIPELINE"
echo "Project: $PROJECT"
echo "============================================"

# ============================================================
# 1. PROJECT STRUCTURE
# ============================================================

mkdir -p \
    src/paper1 \
    config/paper1 \
    data_paper1 \
    results/paper1_nature \
    tables/paper1_nature \
    figures/paper1_nature \
    logs/paper1_nature \
    data_raw/annotation \
    data_raw/geo

# ============================================================
# 2. LOAD PYTHON
# ============================================================

module purge
module load python/3.12

echo
echo "Python:"
python --version

# ============================================================
# 3. REQUIRED INPUT FILES
# ============================================================

RNA="data_processed_new/tcga_rna_oscc.csv"
MIRNA="data_processed_new/tcga_mirna_oscc.csv"
CLINICAL="data_processed_new/tcga_clinical_oscc.csv"
CNV="data_raw/xena/TCGA_HNSC_GISTIC2.tsv"
METH="data_raw/methylation/methylation.csv"
ANNOT="data_raw/annotation/450k_annotation.csv"

echo
echo "========== INPUT CHECK =========="

for f in "$RNA" "$MIRNA" "$CLINICAL" "$CNV" "$METH"
do
    if [[ -f "$f" ]]; then
        echo "FOUND: $f"
    else
        echo "MISSING: $f"
    fi
done

if [[ ! -f "$RNA" ]]; then
    echo
    echo "ERROR: RNA dataset is required."
    exit 1
fi

# ============================================================
# 4. INSTALL/VERIFY PACKAGES
# ============================================================

python - <<'PY'
packages = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "sklearn",
    "matplotlib"
]

import importlib

missing = []

for p in packages:
    try:
        importlib.import_module(p)
        print("OK:", p)
    except Exception:
        missing.append(p)

if missing:
    print("Missing packages:", missing)
PY

# Optional packages
python -m pip install --user lifelines adjustText 2>/dev/null || true

# ============================================================
# 5. CREATE MAIN PAPER 1 PIPELINE
# ============================================================

cat > src/paper1/paper1_master.py <<'PY'

#!/usr/bin/env python3

from pathlib import Path
import json
import hashlib
import logging
import datetime
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import (
    spearmanr,
    fisher_exact,
    rankdata,
)

from scipy.stats import t as t_dist

from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

RNA_FILE = ROOT / "data_processed_new/tcga_rna_oscc.csv"
MIRNA_FILE = ROOT / "data_processed_new/tcga_mirna_oscc.csv"
CLIN_FILE = ROOT / "data_processed_new/tcga_clinical_oscc.csv"
CNV_FILE = ROOT / "data_raw/xena/TCGA_HNSC_GISTIC2.tsv"
METH_FILE = ROOT / "data_raw/methylation/methylation.csv"

ANNOT_FILE = ROOT / "data_raw/annotation/450k_annotation.csv"
GEO_DIR = ROOT / "data_raw/geo"

RESULTS = ROOT / "results/paper1_nature"
TABLES = ROOT / "tables/paper1_nature"
FIGURES = ROOT / "figures/paper1_nature"
LOGS = ROOT / "logs/paper1_nature"

for d in [RESULTS, TABLES, FIGURES, LOGS]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# ANALYSIS SETTINGS
# ============================================================

FDR = 0.05
RHO_THRESHOLD = 0.30
BOOTSTRAPS = 1000
SEED = 42

np.random.seed(SEED)

ANGIO_GENES = [
    "VEGFA","VEGFB","VEGFC",
    "KDR","FLT1","FLT4",
    "PDGFB","PDGFRB",
    "ANGPT1","ANGPT2","TEK",
    "PECAM1","CDH5","ENG",
    "NRP1","NRP2",
    "CXCL12","CXCR4",
    "HIF1A","EPAS1"
]

EMT_GENES = [
    "VIM","FN1","CDH2",
    "SNAI1","SNAI2",
    "TWIST1","TWIST2",
    "ZEB1","ZEB2",
    "MMP2","MMP9","MMP14",
    "CDH1","OCLN","CLDN1","TJP1",
    "TGFB1","TGFB2","TGFBR1","TGFBR2"
]

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS / "paper1_pipeline.log"),
        logging.StreamHandler()
    ]
)

log = logging.getLogger("paper1")

# ============================================================
# PUBLICATION FIGURE STYLE
# ============================================================

def publication_style():

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none"
    })


def savefig(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


publication_style()

# ============================================================
# UTILITIES
# ============================================================

def tcga_patient(x):
    return str(x)[:12]


def bh(p):

    p = np.asarray(p, dtype=float)

    p[np.isnan(p)] = 1.0

    return multipletests(
        p,
        method="fdr_bh"
    )[1]


def clean_gene(x):

    if pd.isna(x):
        return None

    x = str(x).upper().strip()

    if "|" in x:
        x = x.split("|")[0]

    if ";" in x:
        x = x.split(";")[0]

    return x


def safe_read(path, **kwargs):

    if not Path(path).exists():
        log.warning("Missing optional file: %s", path)
        return None

    df = pd.read_csv(
        path,
        low_memory=False,
        **kwargs
    )

    log.info(
        "Loaded %s shape=%s",
        Path(path).name,
        df.shape
    )

    return df


# ============================================================
# STAGE 0 — INPUT INVENTORY
# ============================================================

def input_inventory():

    files = {
        "RNA": RNA_FILE,
        "miRNA": MIRNA_FILE,
        "Clinical": CLIN_FILE,
        "CNV": CNV_FILE,
        "Methylation": METH_FILE,
        "450K_annotation": ANNOT_FILE
    }

    rows = []

    for name, f in files.items():

        rows.append({
            "Data_type": name,
            "Path": str(f),
            "Exists": f.exists(),
            "Size_MB":
                round(f.stat().st_size / 1e6, 3)
                if f.exists()
                else np.nan
        })

    pd.DataFrame(rows).to_csv(
        TABLES / "input_inventory.csv",
        index=False
    )


# ============================================================
# STAGE 1 — RNA QC
# ============================================================

def load_rna():

    rna = pd.read_csv(
        RNA_FILE,
        index_col=0,
        low_memory=False
    )

    rna.index = [
        clean_gene(x)
        for x in rna.index
    ]

    rna = rna.apply(
        pd.to_numeric,
        errors="coerce"
    )

    rna = rna.dropna(
        axis=1,
        how="all"
    )

    rna = rna.dropna(
        axis=0,
        how="all"
    )

    if rna.isna().any().any():

        med = rna.median(axis=1)

        rna = rna.T.fillna(
            med
        ).T

    if np.nanmax(rna.values) > 100:

        rna = np.log2(
            rna.clip(lower=0) + 1
        )

    variance = rna.var(axis=1)

    rna = rna.loc[
        variance > 0
    ]

    log.info(
        "RNA final: %s genes × %s samples",
        rna.shape[0],
        rna.shape[1]
    )

    return rna


# ============================================================
# STAGE 2 — SAMPLE MANIFEST
# ============================================================

def sample_manifest(rna):

    manifest = pd.DataFrame({
        "RNA_sample": rna.columns
    })

    manifest["Patient"] = (
        manifest["RNA_sample"]
        .astype(str)
        .str[:12]
    )

    if MIRNA_FILE.exists():

        mir = pd.read_csv(
            MIRNA_FILE,
            index_col=0,
            nrows=5
        )

        mir_patients = {
            tcga_patient(x)
            for x in mir.columns
        }

        manifest["miRNA_available"] = (
            manifest["Patient"]
            .isin(mir_patients)
        )

    else:

        manifest["miRNA_available"] = False

    manifest.to_csv(
        TABLES / "sample_manifest.csv",
        index=False
    )


# ============================================================
# STAGE 3 — PROGRAM SCORES
# ============================================================

def rank_score(rna, genes):

    present = [
        g for g in genes
        if g in rna.index
    ]

    if len(present) < 3:

        raise RuntimeError(
            "Too few signature genes found."
        )

    scores = []

    for sample in rna.columns:

        ranks = (
            rna[sample]
            .rank(pct=True)
        )

        score = (
            ranks.loc[present].mean()
            - ranks.drop(
                present,
                errors="ignore"
            ).mean()
        )

        scores.append(score)

    return pd.Series(
        scores,
        index=rna.columns
    )


def program_scores(rna):

    out = pd.DataFrame(
        index=rna.columns
    )

    out["Angiogenesis_score"] = (
        rank_score(
            rna,
            ANGIO_GENES
        )
    )

    out["EMT_score"] = (
        rank_score(
            rna,
            EMT_GENES
        )
    )

    # Critical:
    # Interface represents coupled high Angio + high EMT.
    # It is NOT an independent third signature.
    out["Interface_score"] = (
        out["Angiogenesis_score"]
        +
        out["EMT_score"]
    ) / 2

    for c in out.columns:

        sd = out[c].std()

        if sd > 0:

            out[c] = (
                out[c] - out[c].mean()
            ) / sd

    out.to_csv(
        TABLES / "program_scores.csv"
    )

    rho, p = spearmanr(
        out["Angiogenesis_score"],
        out["EMT_score"]
    )

    pd.DataFrame([{
        "N": len(out),
        "Spearman_rho": rho,
        "pvalue": p
    }]).to_csv(
        TABLES / "angio_emt_coupling.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(5, 4)
    )

    ax.scatter(
        out["Angiogenesis_score"],
        out["EMT_score"],
        s=20,
        alpha=.65
    )

    ax.set_xlabel(
        "Angiogenesis score"
    )

    ax.set_ylabel(
        "EMT score"
    )

    ax.set_title(
        f"Angio–EMT coupling\n"
        f"ρ={rho:.3f}, p={p:.2e}"
    )

    savefig(
        fig,
        "Figure_1_Angio_EMT_coupling"
    )

    return out


# ============================================================
# STAGE 4 — BRIDGE GENES
# ============================================================

def bridge_analysis(rna, scores):

    sample_patients = {
        tcga_patient(c): c
        for c in rna.columns
    }

    score_patients = {
        tcga_patient(i): i
        for i in scores.index
    }

    common = sorted(
        set(sample_patients)
        &
        set(score_patients)
    )

    rna_cols = [
        sample_patients[x]
        for x in common
    ]

    score_rows = [
        score_patients[x]
        for x in common
    ]

    A = scores.loc[
        score_rows,
        "Angiogenesis_score"
    ].values

    E = scores.loc[
        score_rows,
        "EMT_score"
    ].values

    I = scores.loc[
        score_rows,
        "Interface_score"
    ].values

    rows = []

    for gene in rna.index:

        expr = (
            rna.loc[
                gene,
                rna_cols
            ]
            .values
            .astype(float)
        )

        ra, pa = spearmanr(
            expr,
            A,
            nan_policy="omit"
        )

        re, pe = spearmanr(
            expr,
            E,
            nan_policy="omit"
        )

        ri, pi = spearmanr(
            expr,
            I,
            nan_policy="omit"
        )

        rows.append({
            "Gene": gene,
            "Angio_rho": ra,
            "Angio_p": pa,
            "EMT_rho": re,
            "EMT_p": pe,
            "Interface_rho": ri,
            "Interface_p": pi
        })

    df = pd.DataFrame(rows)

    df["Angio_FDR"] = bh(
        df["Angio_p"]
    )

    df["EMT_FDR"] = bh(
        df["EMT_p"]
    )

    df["Interface_FDR"] = bh(
        df["Interface_p"]
    )

    # Same positive biological direction required.
    df["Bridge"] = (
        (df["Angio_FDR"] < FDR)
        &
        (df["EMT_FDR"] < FDR)
        &
        (df["Angio_rho"] >= RHO_THRESHOLD)
        &
        (df["EMT_rho"] >= RHO_THRESHOLD)
    )

    df["Bridge_score"] = (
        df["Angio_rho"].abs()
        +
        df["EMT_rho"].abs()
    ) / 2

    df = df.sort_values(
        "Bridge_score",
        ascending=False
    )

    df.to_csv(
        TABLES /
        "gene_program_correlations.csv",
        index=False
    )

    bridges = df[
        df["Bridge"]
    ].copy()

    bridges.to_csv(
        TABLES /
        "bridge_genes_strict.csv",
        index=False
    )

    bridges.head(300).to_csv(
        TABLES /
        "top_300_bridge_genes.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(5, 5)
    )

    ax.scatter(
        df["Angio_rho"],
        df["EMT_rho"],
        s=8,
        alpha=.25
    )

    b = df["Bridge"]

    ax.scatter(
        df.loc[b, "Angio_rho"],
        df.loc[b, "EMT_rho"],
        s=14,
        alpha=.8
    )

    ax.axhline(
        RHO_THRESHOLD,
        ls="--",
        lw=.7
    )

    ax.axvline(
        RHO_THRESHOLD,
        ls="--",
        lw=.7
    )

    ax.set_xlabel(
        "Gene–Angiogenesis ρ"
    )

    ax.set_ylabel(
        "Gene–EMT ρ"
    )

    ax.set_title(
        f"Bridge-gene landscape\n"
        f"n={len(bridges)}"
    )

    savefig(
        fig,
        "Figure_2_Bridge_gene_landscape"
    )

    return df, bridges


# ============================================================
# STAGE 5 — PATHWAYS
# ============================================================

PATHWAYS = {

    "Angiogenesis":
        ANGIO_GENES,

    "EMT":
        EMT_GENES,

    "Hypoxia":
        [
            "HIF1A","EPAS1",
            "CA9","SLC2A1",
            "LDHA","BNIP3"
        ],

    "ECM_remodeling":
        [
            "FN1","COL1A1",
            "COL1A2","COL3A1",
            "COL5A2","MMP2",
            "MMP9","MMP14",
            "VCAN","LAMA4"
        ],

    "TGFbeta":
        [
            "TGFB1","TGFB2",
            "TGFBR1","TGFBR2",
            "SMAD2","SMAD3",
            "SMAD4","SNAI1",
            "ZEB1"
        ]
}


def pathway_analysis(
    bridges,
    rna
):

    universe = set(
        rna.index
    )

    bg = set(
        bridges["Gene"]
    )

    rows = []

    for pathway, genes in PATHWAYS.items():

        genes = set(genes) & universe

        a = len(
            bg & genes
        )

        b = len(bg) - a

        c = len(genes) - a

        d = (
            len(universe)
            - a - b - c
        )

        odds, p = fisher_exact(
            [[a,b],[c,d]],
            alternative="greater"
        )

        rows.append({
            "Pathway": pathway,
            "Bridge_genes": a,
            "Pathway_genes": len(genes),
            "Odds_ratio": odds,
            "pvalue": p
        })

    out = pd.DataFrame(rows)

    out["FDR"] = bh(
        out["pvalue"]
    )

    out = out.sort_values(
        "FDR"
    )

    out.to_csv(
        TABLES /
        "pathway_enrichment.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(6,4)
    )

    plot = out.copy()

    plot["minus_log10_FDR"] = (
        -np.log10(
            plot["FDR"]
            .clip(lower=1e-300)
        )
    )

    ax.barh(
        plot["Pathway"][::-1],
        plot["minus_log10_FDR"][::-1]
    )

    ax.set_xlabel(
        "-log10(FDR)"
    )

    ax.set_title(
        "Bridge-gene pathway enrichment"
    )

    savefig(
        fig,
        "Figure_3_Pathways"
    )

    return out


# ============================================================
# STAGE 6 — miRNA
# ============================================================

def mirna_analysis(
    scores
):

    if not MIRNA_FILE.exists():
        return None

    mir = pd.read_csv(
        MIRNA_FILE,
        index_col=0,
        low_memory=False
    )

    # Identify orientation by TCGA barcodes.
    index_tcga = np.mean([
        str(x).startswith("TCGA")
        for x in mir.index
    ])

    col_tcga = np.mean([
        str(x).startswith("TCGA")
        for x in mir.columns
    ])

    if index_tcga > col_tcga:
        mir = mir.T

    mir = mir.apply(
        pd.to_numeric,
        errors="coerce"
    )

    mir_patient = {
        tcga_patient(c): c
        for c in mir.columns
    }

    score_patient = {
        tcga_patient(i): i
        for i in scores.index
    }

    common = sorted(
        set(mir_patient)
        &
        set(score_patient)
    )

    if len(common) < 20:
        log.warning(
            "Too few matched miRNA samples"
        )
        return None

    mcols = [
        mir_patient[x]
        for x in common
    ]

    srows = [
        score_patient[x]
        for x in common
    ]

    interface = scores.loc[
        srows,
        "Interface_score"
    ].values

    rows = []

    for mi in mir.index:

        x = (
            mir.loc[
                mi,
                mcols
            ]
            .values
            .astype(float)
        )

        rho, p = spearmanr(
            x,
            interface,
            nan_policy="omit"
        )

        rows.append({
            "miRNA": mi,
            "Interface_rho": rho,
            "pvalue": p
        })

    out = pd.DataFrame(rows)

    out["FDR"] = bh(
        out["pvalue"]
    )

    out["Significant"] = (
        (out["FDR"] < FDR)
        &
        (out["Interface_rho"].abs()
         >= RHO_THRESHOLD)
    )

    out = out.sort_values(
        "FDR"
    )

    out.to_csv(
        TABLES /
        "mirna_interface_correlations.csv",
        index=False
    )

    return out


# ============================================================
# STAGE 7 — CNV ↔ EXPRESSION
# ============================================================

def cnv_analysis(
    bridges,
    rna
):

    if not CNV_FILE.exists():
        return None

    cnv = pd.read_csv(
        CNV_FILE,
        sep="\t",
        index_col=0,
        low_memory=False
    )

    cnv.index = [
        clean_gene(x)
        for x in cnv.index
    ]

    # Detect orientation using RNA genes.
    row_overlap = len(
        set(cnv.index)
        &
        set(rna.index)
    )

    col_overlap = len(
        set(cnv.columns)
        &
        set(rna.index)
    )

    if col_overlap > row_overlap:
        cnv = cnv.T
        cnv.index = [
            clean_gene(x)
            for x in cnv.index
        ]

    cnv = cnv.apply(
        pd.to_numeric,
        errors="coerce"
    )

    cpatient = {
        tcga_patient(c): c
        for c in cnv.columns
    }

    rpatient = {
        tcga_patient(c): c
        for c in rna.columns
    }

    common = sorted(
        set(cpatient)
        &
        set(rpatient)
    )

    rows = []

    for gene in bridges["Gene"]:

        if (
            gene not in cnv.index
            or
            gene not in rna.index
        ):
            continue

        cv = cnv.loc[
            gene,
            [cpatient[x]
             for x in common]
        ].values.astype(float)

        ex = rna.loc[
            gene,
            [rpatient[x]
             for x in common]
        ].values.astype(float)

        rho, p = spearmanr(
            cv,
            ex,
            nan_policy="omit"
        )

        finite = cv[
            np.isfinite(cv)
        ]

        rows.append({
            "Gene": gene,
            "CNV_expression_rho": rho,
            "pvalue": p,
            "Amplification_fraction":
                np.mean(
                    finite >= 2
                )
                if len(finite)
                else np.nan,
            "Deletion_fraction":
                np.mean(
                    finite <= -1
                )
                if len(finite)
                else np.nan
        })

    out = pd.DataFrame(rows)

    if len(out):

        out["FDR"] = bh(
            out["pvalue"]
        )

        out["CNV_support"] = (
            (out["FDR"] < FDR)
            &
            (out[
                "CNV_expression_rho"
            ] > 0.20)
        )

        out = out.sort_values(
            "FDR"
        )

        out.to_csv(
            TABLES /
            "cnv_expression_associations.csv",
            index=False
        )

    return out


# ============================================================
# STAGE 8 — METHYLATION
# ============================================================

def methylation_analysis(
    scores
):

    if not METH_FILE.exists():
        return None

    log.info(
        "Loading methylation..."
    )

    meth = pd.read_csv(
        METH_FILE,
        index_col=0,
        low_memory=False
    )

    # Detect CpG axis.
    index_cpg = np.mean([
        str(x).lower().startswith("cg")
        for x in meth.index
    ])

    col_cpg = np.mean([
        str(x).lower().startswith("cg")
        for x in meth.columns
    ])

    if col_cpg > index_cpg:
        meth = meth.T

    meth = meth.apply(
        pd.to_numeric,
        errors="coerce"
    )

    mpatient = {
        tcga_patient(c): c
        for c in meth.columns
    }

    spatient = {
        tcga_patient(i): i
        for i in scores.index
    }

    common = sorted(
        set(mpatient)
        &
        set(spatient)
    )

    if len(common) < 20:

        log.warning(
            "Too few methylation samples."
        )

        return None

    M = meth[
        [mpatient[x]
         for x in common]
    ]

    y = scores.loc[
        [spatient[x]
         for x in common],
        "Interface_score"
    ].values

    # --------------------------------------------------------
    # Genome-wide vectorized Spearman
    # --------------------------------------------------------

    beta = M.to_numpy(
        dtype=float
    )

    med = np.nanmedian(
        beta,
        axis=1,
        keepdims=True
    )

    badrows = np.isnan(
        med[:,0]
    )

    nan_idx = np.where(
        np.isnan(beta)
    )

    beta[nan_idx] = med[
        nan_idx[0], 0
    ]

    variable = (
        np.nanstd(
            beta,
            axis=1
        ) > 0
    ) & (~badrows)

    beta = beta[
        variable
    ]

    cpgs = M.index[
        variable
    ]

    ranks = np.apply_along_axis(
        rankdata,
        1,
        beta
    )

    yrank = rankdata(y)

    R = (
        ranks
        -
        ranks.mean(
            axis=1,
            keepdims=True
        )
    )

    Y = (
        yrank
        -
        yrank.mean()
    )

    numerator = (
        R @ Y
    )

    denominator = np.sqrt(
        (R**2).sum(axis=1)
        *
        (Y**2).sum()
    )

    rho = (
        numerator /
        denominator
    )

    rho_safe = np.clip(
        rho,
        -0.999999,
        0.999999
    )

    n = len(y)

    tval = (
        rho_safe
        *
        np.sqrt(
            (n-2)
            /
            (1-rho_safe**2)
        )
    )

    p = (
        2
        *
        t_dist.sf(
            np.abs(tval),
            df=n-2
        )
    )

    out = pd.DataFrame({
        "CpG": cpgs,
        "Methylation_Interface_rho":
            rho,
        "pvalue": p
    })

    out["FDR"] = bh(
        out["pvalue"]
    )

    out["Discovery_hit"] = (
        (out["pvalue"] < 1e-4)
        &
        (
            out[
                "Methylation_Interface_rho"
            ].abs()
            >= 0.20
        )
    )

    out = out.sort_values(
        "pvalue"
    )

    out.to_csv(
        TABLES /
        "methylation_cpg_correlations.csv",
        index=False
    )

    hits = out[
        out["Discovery_hit"]
    ].copy()

    hits.to_csv(
        TABLES /
        "significant_methylation_features.csv",
        index=False
    )

    # --------------------------------------------------------
    # CpG → gene annotation
    # --------------------------------------------------------

    if ANNOT_FILE.exists():

        ann = pd.read_csv(
            ANNOT_FILE,
            index_col=0,
            low_memory=False
        )

        possible = [
            "UCSC_RefGene_Name",
            "gene_symbol",
            "Gene",
            "gene",
            "Gene_Symbol"
        ]

        gene_col = next(
            (
                x for x in possible
                if x in ann.columns
            ),
            None
        )

        if gene_col:

            map_df = ann[
                [gene_col]
            ].copy()

            map_df["CpG"] = (
                map_df.index.astype(str)
            )

            merged = hits.merge(
                map_df,
                on="CpG",
                how="left"
            )

            merged.to_csv(
                TABLES /
                "methylation_hits_annotated.csv",
                index=False
            )

    return out


# ============================================================
# STAGE 9 — MULTIOMICS RANKING
# ============================================================

def integrate_multiomics(
    bridges,
    mirna,
    cnv,
    methylation
):

    master = bridges[
        [
            "Gene",
            "Bridge_score",
            "Angio_FDR",
            "EMT_FDR"
        ]
    ].copy()

    master["RNA_evidence"] = 1

    if cnv is not None:

        cset = set(
            cnv.loc[
                cnv["CNV_support"],
                "Gene"
            ]
        )

        master["CNV_evidence"] = (
            master["Gene"]
            .isin(cset)
            .astype(int)
        )

    else:

        master["CNV_evidence"] = 0

    # miRNA/CpG remain program-level unless
    # explicit experimentally supported
    # gene mappings are available.
    master["miRNA_layer_available"] = (
        int(mirna is not None)
    )

    master[
        "Methylation_layer_available"
    ] = int(
        methylation is not None
    )

    master["Multiomics_score"] = (
        master["RNA_evidence"]
        +
        master["CNV_evidence"]
    )

    master = master.sort_values(
        [
            "Multiomics_score",
            "Bridge_score"
        ],
        ascending=False
    )

    master.to_csv(
        TABLES /
        "multiomics_gene_ranking.csv",
        index=False
    )

    return master


# ============================================================
# STAGE 10 — BOOTSTRAP
# ============================================================

def bootstrap(
    rna,
    scores,
    bridges
):

    genes = list(
        bridges.head(50)[
            "Gene"
        ]
    )

    patient_rna = {
        tcga_patient(x): x
        for x in rna.columns
    }

    patient_scores = {
        tcga_patient(x): x
        for x in scores.index
    }

    common = sorted(
        set(patient_rna)
        &
        set(patient_scores)
    )

    R = rna.loc[
        genes,
        [
            patient_rna[x]
            for x in common
        ]
    ]

    S = scores.loc[
        [
            patient_scores[x]
            for x in common
        ]
    ]

    n = len(common)

    counts = {
        g:0
        for g in genes
    }

    rng = np.random.default_rng(
        SEED
    )

    for _ in range(
        BOOTSTRAPS
    ):

        idx = rng.choice(
            n,
            size=n,
            replace=True
        )

        A = S.iloc[
            idx
        ][
            "Angiogenesis_score"
        ].values

        E = S.iloc[
            idx
        ][
            "EMT_score"
        ].values

        for gene in genes:

            X = R.loc[
                gene
            ].values[idx]

            ra, pa = spearmanr(
                X,
                A
            )

            re, pe = spearmanr(
                X,
                E
            )

            if (
                pa < .05
                and
                pe < .05
                and
                ra >= RHO_THRESHOLD
                and
                re >= RHO_THRESHOLD
            ):

                counts[gene] += 1

    out = pd.DataFrame({
        "Gene":
            list(counts.keys()),

        "Bootstrap_stability":
            [
                x /
                BOOTSTRAPS
                for x
                in counts.values()
            ]
    })

    out = out.sort_values(
        "Bootstrap_stability",
        ascending=False
    )

    out.to_csv(
        TABLES /
        "bootstrap_stability.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(6,7)
    )

    top = out.head(25)

    ax.barh(
        top["Gene"][::-1],
        top[
            "Bootstrap_stability"
        ][::-1]
    )

    ax.axvline(
        .70,
        ls="--",
        lw=.8
    )

    ax.set_xlabel(
        "Bootstrap stability"
    )

    savefig(
        fig,
        "Figure_4_Bootstrap_stability"
    )

    return out


# ============================================================
# STAGE 11 — GEO VALIDATION
# ============================================================

def geo_validation():

    rows = []

    for file in list(
        GEO_DIR.glob("*.csv")
    ) + list(
        GEO_DIR.glob("*.tsv")
    ):

        sep = (
            "\t"
            if file.suffix == ".tsv"
            else ","
        )

        try:

            geo = pd.read_csv(
                file,
                sep=sep,
                index_col=0,
                low_memory=False
            )

            geo = geo.apply(
                pd.to_numeric,
                errors="coerce"
            )

            # Detect signature genes.
            row_overlap = len(
                set(geo.index)
                &
                set(
                    ANGIO_GENES
                    +
                    EMT_GENES
                )
            )

            col_overlap = len(
                set(geo.columns)
                &
                set(
                    ANGIO_GENES
                    +
                    EMT_GENES
                )
            )

            if col_overlap > row_overlap:

                geo = geo.T

            if row_overlap == 0 and col_overlap == 0:
                continue

            A = rank_score(
                geo,
                ANGIO_GENES
            )

            E = rank_score(
                geo,
                EMT_GENES
            )

            rho, p = spearmanr(
                A,
                E,
                nan_policy="omit"
            )

            rows.append({
                "Dataset":
                    file.stem,

                "N":
                    len(A),

                "Angio_EMT_rho":
                    rho,

                "pvalue":
                    p
            })

        except Exception as e:

            log.warning(
                "GEO failure %s: %s",
                file,
                e
            )

    out = pd.DataFrame(rows)

    out.to_csv(
        TABLES /
        "geo_validation_summary.csv",
        index=False
    )

    return out


# ============================================================
# STAGE 12 — FINAL FIGURE
# ============================================================

def integrated_figure(
    multiomics
):

    top = (
        multiomics
        .head(20)
        .copy()
    )

    fig, ax = plt.subplots(
        figsize=(7,6)
    )

    ax.barh(
        top["Gene"][::-1],
        top[
            "Bridge_score"
        ][::-1]
    )

    ax.set_xlabel(
        "Integrated bridge strength"
    )

    ax.set_title(
        "Prioritized Angio–EMT bridge genes"
    )

    savefig(
        fig,
        "Figure_5_Final_multiomics_targets"
    )


# ============================================================
# FINAL MANIFEST
# ============================================================

def manifest():

    rows = []

    for folder in [
        TABLES,
        FIGURES,
        RESULTS,
        LOGS
    ]:

        for f in folder.rglob("*"):

            if not f.is_file():
                continue

            rows.append({
                "File":
                    str(
                        f.relative_to(ROOT)
                    ),

                "Size_KB":
                    round(
                        f.stat().st_size /
                        1024,
                        2
                    ),

                "MD5":
                    hashlib.md5(
                        f.read_bytes()
                    ).hexdigest()
            })

    pd.DataFrame(rows).to_csv(
        RESULTS /
        "output_manifest.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    log.info(
        "Starting Paper 1 pipeline"
    )

    input_inventory()

    rna = load_rna()

    sample_manifest(rna)

    scores = program_scores(
        rna
    )

    gene_corr, bridges = (
        bridge_analysis(
            rna,
            scores
        )
    )

    pathways = (
        pathway_analysis(
            bridges,
            rna
        )
    )

    mirna = (
        mirna_analysis(
            scores
        )
    )

    cnv = (
        cnv_analysis(
            bridges,
            rna
        )
    )

    methylation = (
        methylation_analysis(
            scores
        )
    )

    multiomics = (
        integrate_multiomics(
            bridges,
            mirna,
            cnv,
            methylation
        )
    )

    boot = bootstrap(
        rna,
        scores,
        bridges
    )

    geo = geo_validation()

    integrated_figure(
        multiomics
    )

    summary = {

        "timestamp":
            datetime.datetime.now().isoformat(),

        "RNA_samples":
            int(rna.shape[1]),

        "Genes":
            int(rna.shape[0]),

        "Bridge_genes":
            int(len(bridges)),

        "Significant_pathways":
            int(
                (
                    pathways["FDR"]
                    <
                    FDR
                ).sum()
            ),

        "CNV_supported_genes":
            (
                int(
                    cnv[
                        "CNV_support"
                    ].sum()
                )
                if cnv is not None
                and "CNV_support"
                in cnv.columns
                else 0
            ),

        "Methylation_tested":
            (
                int(
                    len(
                        methylation
                    )
                )
                if methylation
                is not None
                else 0
            ),

        "GEO_datasets":
            int(len(geo))
    }

    with open(
        RESULTS /
        "pipeline_summary.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    manifest()

    log.info(
        "================================"
    )

    log.info(
        "PAPER 1 COMPLETE"
    )

    for k,v in summary.items():
        log.info(
            "%s = %s",
            k,
            v
        )

    log.info(
        "================================"
    )


if __name__ == "__main__":
    main()

PY

# ============================================================
# 6. SYNTAX CHECK
# ============================================================

echo
echo "========== PYTHON SYNTAX CHECK =========="

python -m py_compile \
    src/paper1/paper1_master.py

echo "Syntax OK"

# ============================================================
# 7. RUN PIPELINE
# ============================================================

echo
echo "========== RUNNING PAPER 1 =========="

python \
    src/paper1/paper1_master.py

# ============================================================
# 8. FINAL OUTPUT CHECK
# ============================================================

echo
echo "============================================"
echo "PAPER 1 FINISHED"
echo "============================================"

echo
echo "SUMMARY:"
cat results/paper1_nature/pipeline_summary.json

echo
echo "TABLES:"
ls -lh tables/paper1_nature/

echo
echo "FIGURES:"
ls -lh figures/paper1_nature/

echo
echo "MANIFEST:"
head results/paper1_nature/output_manifest.csv

echo
echo "DONE"
