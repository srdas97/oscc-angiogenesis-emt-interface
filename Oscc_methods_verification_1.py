#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
oscc_methods_verification.py
============================

Read-only checks that find the facts needed for the bracketed placeholders in
the Methods and the items in the Author checklist.

The script only READS the project. Everything it writes goes to one new folder
(default: <project>/results/methods_verification_<YYYYMMDD_HHMM>/):

    methods_verification_report.md    one section per item, with key findings
    methods_verification_summary.csv  one row per section (status + finding)
    <section>_<name>.csv              evidence tables
    run_log.txt                       progress log

Sections
    A  Software versions (Python env, conda history, R packages, logs, SLURM)
    B  Data sources and units (TCGA miRNA and methylation, CPTAC)
    C  Signature and pEMT provenance; gene-set overlaps (Fig. 2C, Fig. 3A)
    D  miRBase release used for the MIMAT-to-name mapping
    E  KEGG panels: which rule reproduces the pathways shown (Fig. 13B/13C)
    F  Random-signature null: P-value formula
    G  Fig. 9D: legacy scoring and sample selection vs the frozen scorer
    H  Focused candidates: facts that separate OSMR/MICAL2/LHFPL2 from the 10
    I  Sensitivity: base of tongue, HPV p16, EMT sign, Interface weighting
    J  The six GSE30784-unmapped candidates: symbol harmonization
    K  Reference metadata (internet; only with --references)
    L  Code availability: repository URL and archive DOI
    M  Fig. 4D: semi-partial correlation (as run) vs full partial

Setup
    Copy this file and run_methods_verification.sbatch to src/paper1/verification/,
    edit ENV_NAME and R_MODULE in the .sbatch file, then from the project root:
        sbatch src/paper1/verification/run_methods_verification.sbatch
    Needs only numpy, pandas and scipy (plus git, Rscript and sacct if available).

Examples
    python oscc_methods_verification.py
    python oscc_methods_verification.py --sections G,I,J
    python oscc_methods_verification.py --sections K --references          (login node: needs internet)
    python oscc_methods_verification.py --hgnc data_raw/annotation/hgnc_complete_set.txt
    python oscc_methods_verification.py --puram-pemt-reference puram_pemt_program.txt
    python oscc_methods_verification.py --quick                            (skip the slow parts)

The scorer is re-implemented here (same formula as paper1_master.rank_score) so
that no project module is imported; paper1_master.py creates folders and log
files when it is imported.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import gzip
import hashlib
import importlib.metadata as im
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
import warnings
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

VERSION = "1.0 (2026-11-01)"
DEFAULT_PROJECT = "/blue/rcstudents/sr.das/oscc_project"
SELF_NAME = Path(__file__).name

# Numbers as reported in the manuscript; used only to flag MATCH / DIFFERS.
EXPECTED = {
    "tcga_n": 342,
    "tcga_tested_genes": 20213,
    "coupling_rho": 0.809,
    "bridge_n": 2396,
    "final_n": 146,
    "kegg_bridge_tested": 297,
    "kegg_bridge_sig": 107,
    "kegg_final_tested": 150,
    "kegg_final_sig": 6,
    "null_n": 1000,
    "null_mean": 0.013,
    "null_max": 0.573,
    "cptac_tumor_n": 110,
    "cptac_rho": 0.655,
    "legacy_tcga_rho": 0.747,
    "legacy_gse_n": 229,
    "legacy_gse_rho": 0.556,
    "gse_oscc_n": 167,
    "gse_rho": 0.648,
    "semi_partial_retained": 101,
    "bot_n": 27,
    "bot_p16pos": 10,
    "pre_external": 308,
    "gse_mapped": 302,
}

DEFAULTS = {
    "tcga_rna": "data_processed_new/tcga_rna_oscc.csv",
    "tcga_clinical": "data_processed_new/tcga_clinical_oscc.csv",
    "tcga_mirna": "data_processed_new/tcga_mirna_oscc.csv",
    "xena_hiseq": "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv",
    "xena_gistic": "data_raw/xena/TCGA_HNSC_GISTIC2.tsv",
    "xena_meth": "data_raw/xena/TCGA_HNSC_methylation_450K.tsv",
    "meth": "data_raw/methylation/methylation.csv",
    "meth_annot": "data_raw/annotation/450k_annotation.csv",
    "mimat_v22": "data_raw/mirna_targets/mimat_to_name_v22.csv",
    "mirbase_fa": "data_raw/mirna_targets/mirbase_release23_mature.fa",
    "mirtarbase": "data_raw/mirna_targets/miRTarBase_v10_hsa_MTI.csv",
    "mimat_used": "tables/paper1_nature/mirna_mimat_to_mature_name.csv",
    "hc_named": "tables/paper1_nature/mirna_high_confidence_with_names.csv",
    "gse30784_matrix": "data_raw/geo/GSE30784/GSE30784_series_matrix.txt.gz",
    "gpl570": "data_raw/geo/GSE30784/GPL570.annot.gz",
    "gse30784_meta": "tables/paper1_nature/GSE30784_sample_metadata.csv",
    "gse30784_summary": "tables/paper1_nature/GSE30784_stringent_validation_summary.csv",
    "gse30784_validation": "tables/paper1_nature/GSE30784_stringent_candidate_validation.csv",
    "candidates_308": "tables/paper1_nature/multiomics_TME_robust_candidates.csv",
    "hallmark": "data_raw/genesets/h.all.v2023.1.Hs.symbols.gmt",
    "angio": "config/paper1/angiogenesis_20_genes.txt",
    "emt": "config/paper1/emt_20_genes.txt",
    "pemt": "config/paper1/puram_pemt_15_genes.txt",
    "program_scores": "tables/paper1_nature/program_scores.csv",
    "bridge": "tables/paper1_nature/bridge_genes_strict.csv",
    "gene_prog_corr": "tables/paper1_nature/gene_program_correlations.csv",
    "frozen146": "results/paper1_frozen/final_candidates/paper1_final_candidate_freeze_146.csv",
    "focused10": "config/paper1/focused_10_genes.txt",
    "estimate": "results/01_estimate_input/tcga_oscc_estimate_scores.csv",
    "fractions": "results/03_deconvolution_input/tcga_oscc_instaprism_fractions.csv",
    "frac_retention": "results/03_deconvolution/fraction_adjusted_candidate_retention.csv",
    "pemt_score": "results/03_deconvolution_input/tcga_puram_pemt_score.csv",
    "random_null": "results/05_signature_robustness/random_signature_null.csv",
    "coupling_hallmark": "results/05_signature_robustness/custom_vs_hallmark_coupling.csv",
    "kegg_dir": "results/07_kegg_enrichment",
    "kegg_bridge": "results/07_kegg_enrichment/KEGG_bridge_enrichment.csv",
    "kegg_curated_summary": "github_release/individual_panels_FROM_SCRATCH/KEGG_curated/KEGG_curated_panel_summary.csv",
    "legacy_9d": "results/step_20_REAL_cross_cancer/cross_cancer_cross_cohort_angio_emt.csv",
    "legacy_9d_script": "src/master_layers_11_20_REAL_STRONG.py",
    "cptac_rna": "data_processed_new/cptac_hnscc/cptac_hnscc_rna_gene_tpm.csv",
    "cptac_prot": "data_processed_new/cptac_hnscc/cptac_hnscc_proteomics.csv",
    "cptac_clin": "data_processed_new/cptac_hnscc/cptac_hnscc_clinical.csv",
    "fig10_table": "figures/paper1_individual_panels_v2/Figure10/Figure10_selected_candidates_refined_regulatory.csv",
    "fig4b_focus": "results/reviewer_resolution_master/01_Fig4B_focused_compartment_expression_CORRECTED.csv",
    "perm_dir": "results/frozen/step6_tcga_bridge_discovery_n1000_seed42_20260929_002421",
    "paper1_master": "src/paper1/paper1_master.py",
    "tme_script": "src/paper1/tme_purity_analysis_v2.py",
    "puram_meta": "data_processed_new/puram_GSE103322/puram_metadata.csv",
}

# Fallbacks, used only when the project files cannot be found (printed in the report).
FALLBACK_ANGIO = ["VEGFA", "VEGFB", "VEGFC", "KDR", "FLT1", "FLT4", "PDGFB", "PDGFRB", "ANGPT1", "ANGPT2",
                  "TEK", "PECAM1", "CDH5", "ENG", "NRP1", "NRP2", "CXCL12", "CXCR4", "HIF1A", "EPAS1"]
FALLBACK_EMT = ["VIM", "FN1", "CDH2", "SNAI1", "SNAI2", "TWIST1", "TWIST2", "ZEB1", "ZEB2", "MMP2", "MMP9",
                "MMP14", "CDH1", "OCLN", "CLDN1", "TJP1", "TGFB1", "TGFB2", "TGFBR1", "TGFBR2"]
FALLBACK_PEMT = ["SERPINE1", "TGFBI", "MMP10", "LAMC2", "P4HA2", "PDPN", "ITGA5", "LAMA3", "CDH13", "TNC",
                 "MMP2", "EMP3", "INHBA", "LAMB3", "VIM"]
FALLBACK_FOCUSED = ["APBB2", "LHFPL2", "GNA12", "MICAL2", "CHSY1", "OSMR", "KLF7", "PTPRK", "IRS1", "MSN"]
FALLBACK_UNMAPPED = ["PCNX", "FAM115A", "ADRBK2", "C20ORF112", "C9ORF129", "KIAA0247"]
EPITHELIAL_EMT = ["CDH1", "OCLN", "CLDN1", "TJP1"]
TRIO = ["OSMR", "MICAL2", "LHFPL2"]

PY_INTEREST = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "lifelines", "gseapy",
               "matplotlib", "seaborn", "anndata", "scanpy", "openpyxl", "pyarrow", "requests",
               "cptac", "Pillow"]
CONDA_INTEREST = ["python", "numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "lifelines",
                  "gseapy", "matplotlib", "matplotlib-base", "seaborn", "r-base", "anndata", "scanpy"]
R_FIXED = ["estimate", "InstaPrism", "BayesPrism", "miRBaseConverter", "data.table", "Biobase"]

CODE_EXTS = {".py", ".r", ".rmd", ".qmd", ".sh", ".sbatch", ".slurm", ".bash", ".job", ".pbs", ".ipynb",
             ".md", ".txt", ".json", ".yaml", ".yml", ".cfg", ".ini", ".toml", ".nf", ".smk", ".wdl", ".pl"}
SKIP_CODE_DIRS = {"data_raw", "data_processed", "data_processed_new", "results", "figures", "tables",
                  "logs", "__pycache__", "node_modules", "envs", "env", "conda", "venv", "pkgs",
                  "miniconda3", "anaconda3", "mambaforge", "site-packages", ".ipynb_checkpoints"}
SCOPE_MAX_BYTES = {"code": 5_000_000, "logs": 20_000_000, "docs": 2_000_000}

GENE_RX = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,24}$")
TCGA_RX = r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}"


# =============================================================================
# Small utilities
# =============================================================================

def now_iso():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt_time(ts):
    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def fnum(x, nd=3):
    try:
        v = float(x)
    except Exception:
        return str(x)
    if not np.isfinite(v):
        return "NA"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:.2e}"
    return f"{v:.{nd}f}"


def match_flag(found, expected, tol=0.0015):
    try:
        f, e = float(found), float(expected)
    except Exception:
        return "?"
    if not (np.isfinite(f) and np.isfinite(e)):
        return "?"
    if float(e).is_integer() and abs(f - e) < 1e-9:
        return "MATCH"
    return "MATCH" if abs(f - e) <= tol else "DIFFERS"


def run_cmd(cmd, timeout=120, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except Exception as e:  # pragma: no cover
        return 1, "", repr(e)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def file_info(path, do_hash=False):
    p = Path(path)
    row = {"Path": str(p), "Exists": p.exists(), "Size_MB": np.nan, "Modified": ""}
    if p.exists():
        st = p.stat()
        row["Size_MB"] = round(st.st_size / 1e6, 3)
        row["Modified"] = fmt_time(st.st_mtime)
        if p.is_symlink():
            row["Symlink_to"] = os.readlink(p)
        if do_hash and p.is_file():
            row["SHA256"] = sha256_file(p)
    return row


def open_text(path):
    p = str(path)
    if p.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return open(p, "rt", encoding="utf-8", errors="replace")


def head_lines(path, n=5, width=300):
    out = []
    with open_text(path) as fh:
        for i, line in enumerate(fh):
            if i >= n:
                break
            out.append(line.rstrip("\n\r")[:width])
    return out


def sniff_sep(path):
    name = str(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith((".tsv", ".tab")):
        return "\t"
    try:
        first = head_lines(path, 1, 200000)[0]
    except Exception:
        return ","
    return "\t" if first.count("\t") > first.count(",") else ","


def read_table(path, index_col=0, **kw):
    return pd.read_csv(path, sep=sniff_sep(path), index_col=index_col, low_memory=False, **kw)


def read_gene_list(path):
    p = Path(path)
    if not p.exists():
        return []
    if p.suffix.lower() in {".csv", ".tsv"}:
        d = pd.read_csv(p, sep=sniff_sep(p))
        col = next((c for c in d.columns if str(c).lower() in {"gene", "gene_symbol", "symbol", "genes"}),
                   d.columns[0])
        vals = d[col].dropna().astype(str).tolist()
    else:
        vals = [x.strip() for x in p.read_text(errors="ignore").splitlines()]
    out = []
    for v in vals:
        v = v.strip().upper()
        if v and not v.startswith("#") and v not in out:
            out.append(v)
    return out


def clean_gene_p1(x):
    """paper1_master.clean_gene"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    x = str(x).upper().strip()
    if "|" in x:
        x = x.split("|")[0]
    if ";" in x:
        x = x.split(";")[0]
    return x


def clean_gene_v3(x):
    """geo_GSE30784_validation_v3.clean_gene"""
    s = str(x).strip()
    if "|" in s:
        s = s.split("|", 1)[0]
    return s.upper().strip()


def md_cell(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else fnum(v, 4)
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    s = str(v)
    if s.lower() == "nan":
        return ""
    return s.replace("|", "\\|").replace("\n", " ")[:220]


def md_table(df, max_rows=40):
    if df is None or len(df) == 0:
        return "_(no rows)_\n"
    d = df.head(max_rows)
    cols = [str(c).replace("|", "/") for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(md_cell(v) for v in row) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_{len(df) - max_rows} more rows in the CSV._")
    return "\n".join(lines) + "\n"


def bh(p, nan_as_one=False):
    """Benjamini-Hochberg, identical to statsmodels multipletests(method='fdr_bh')."""
    p = np.asarray(p, dtype=float).copy()
    if nan_as_one:
        p[np.isnan(p)] = 1.0
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    v = p[ok]
    n = len(v)
    order = np.argsort(v, kind="mergesort")
    ranked = v[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.minimum(q, 1.0)
    res = np.empty(n)
    res[order] = q
    out[ok] = res
    return out


def rho_to_p(rho, n):
    rho = np.asarray(rho, dtype=float)
    rc = np.clip(rho, -1 + 1e-15, 1 - 1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = rc * np.sqrt((n - 2) / np.maximum(1e-30, 1 - rc ** 2))
    return 2.0 * stats.t.sf(np.abs(t), n - 2)


def spear(x, y, min_n=5):
    d = pd.concat([pd.Series(x), pd.Series(y)], axis=1, join="inner").apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < min_n or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return np.nan, np.nan, len(d)
    r = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return float(r[0]), float(r[1]), len(d)


def zscore(s, ddof=0):
    sd = s.std(ddof=ddof)
    return (s - s.mean()) / sd if sd and sd > 0 else s * np.nan


def tcga_code(barcode):
    m = re.match(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-(\d{2})", str(barcode))
    return int(m.group(1)) if m else None


def norm_term(t):
    s = str(t).lower()
    s = re.sub(r"\s*-\s*homo sapiens.*$", "", s)
    s = re.sub(r"^(kegg[_ ]|hsa\d+[:_ ]*)", "", s)
    s = s.replace("_", " ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_hpv(x):
    if x is None:
        return np.nan
    s = str(x).strip().lower()
    if s in {"", "nan", "na", "n/a", "none", "unknown", "not reported", "[not available]", "[not reported]",
             "[unknown]", "[not evaluated]", "indeterminate", "equivocal", "[discrepancy]", "not evaluated"}:
        return np.nan
    if "not detected" in s or "negative" in s or re.search(r"\bneg\b", s):
        return 0
    if "positive" in s or re.search(r"\bpos\b", s) or "detected" in s:
        return 1
    return np.nan


def detect_col(df, exact=(), contains=(), numeric=None):
    low = {str(c).lower(): c for c in df.columns}
    for e in exact:
        if e.lower() in low:
            c = low[e.lower()]
            if numeric is None or pd.api.types.is_numeric_dtype(df[c]) == numeric:
                return c
    for sub in contains:
        for lc, c in low.items():
            if sub.lower() in lc:
                if numeric is None or pd.api.types.is_numeric_dtype(df[c]) == numeric:
                    return c
    return None


# =============================================================================
# Scorer (same formula as paper1_master.rank_score) and fast Spearman
# =============================================================================

class RankCache:
    """Within-sample percentile ranks (pandas rank(pct=True), average ties).

    score = mean rank of signature genes - mean rank of all other genes,
    exactly as paper1_master.rank_score, but computed once for all samples.
    """

    def __init__(self, expr):
        self.index = pd.Index(expr.index)
        self.ranks = expr.rank(axis=0, pct=True)
        self.total_sum = self.ranks.sum(axis=0)
        self.total_n = self.ranks.count(axis=0)

    def present(self, genes):
        return [g for g in dict.fromkeys(genes) if g in self.index]

    def score(self, genes):
        pres = self.present(genes)
        if len(pres) < 3:
            raise ValueError(f"Too few signature genes found ({len(pres)})")
        sub = self.ranks.loc[pres]
        s_sum = sub.sum(axis=0)
        s_n = sub.count(axis=0)
        return s_sum / s_n - (self.total_sum - s_sum) / (self.total_n - s_n)


def rank_score_reference(expr, genes):
    """Literal copy of paper1_master.rank_score (slow loop), used for the equivalence check."""
    present = [g for g in genes if g in expr.index]
    scores = []
    for sample in expr.columns:
        ranks = expr[sample].rank(pct=True)
        scores.append(ranks.loc[present].mean() - ranks.drop(present, errors="ignore").mean())
    return pd.Series(scores, index=expr.columns)


class GeneRankMatrix:
    """Spearman correlation of every gene (row) with a sample score (scipy-equivalent)."""

    def __init__(self, expr):
        self.genes = pd.Index(expr.index).to_numpy()
        self.samples = pd.Index(expr.columns)
        X = expr.to_numpy(dtype=float)
        self.nan_rows = np.isnan(X).any(axis=1)
        R = np.array(pd.DataFrame(X).rank(axis=1, method="average").to_numpy(dtype=float), dtype=float, copy=True)
        R[self.nan_rows] = 0.0
        Rc = R - R.mean(axis=1, keepdims=True)
        self.Rc = Rc
        self.ss = np.einsum("ij,ij->i", Rc, Rc)
        self.X = X if self.nan_rows.any() else None

    def corr(self, score):
        s = pd.to_numeric(pd.Series(score).reindex(self.samples), errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(s).all():
            raise ValueError("score is missing for some samples")
        rs = stats.rankdata(s)
        rs = rs - rs.mean()
        denom = np.sqrt(self.ss * float(rs @ rs))
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = (self.Rc @ rs) / denom
        rho[denom == 0] = np.nan
        n = len(s)
        p = rho_to_p(rho, n)
        p[~np.isfinite(rho)] = np.nan
        nn = np.full(len(rho), n)
        if self.X is not None:
            for i in np.where(self.nan_rows)[0]:
                m = np.isfinite(self.X[i])
                if m.sum() >= 10 and np.nanstd(self.X[i][m]) > 0:
                    r = stats.spearmanr(self.X[i][m], s[m])
                    rho[i], p[i] = r[0], r[1]
                else:
                    rho[i], p[i] = np.nan, np.nan
                nn[i] = int(m.sum())
        return pd.DataFrame({"Gene": self.genes, "rho": rho, "p": p, "n": nn})


def bridge_table(grm, A, E, rho_thr=0.30, fdr_thr=0.05):
    """paper1_master.bridge_analysis rule: both rho >= 0.30 and both BH-FDR < 0.05 (NaN p -> 1)."""
    ra = grm.corr(A)
    re_ = grm.corr(E)
    df = pd.DataFrame({"Gene": ra["Gene"], "Angio_rho": ra["rho"], "Angio_p": ra["p"],
                       "EMT_rho": re_["rho"], "EMT_p": re_["p"]})
    df["Angio_FDR"] = bh(df["Angio_p"], nan_as_one=True)
    df["EMT_FDR"] = bh(df["EMT_p"], nan_as_one=True)
    df["Bridge"] = ((df["Angio_FDR"] < fdr_thr) & (df["EMT_FDR"] < fdr_thr) &
                    (df["Angio_rho"] >= rho_thr) & (df["EMT_rho"] >= rho_thr))
    df["Bridge_score"] = (df["Angio_rho"].abs() + df["EMT_rho"].abs()) / 2
    return df


def rank_residual(values, covars):
    """oscc_upgrade_master.rank_residual (OLS on ranks with intercept)."""
    idx = values.dropna().index.intersection(covars.dropna().index)
    y = stats.rankdata(values.loc[idx].to_numpy(dtype=float))
    X = np.column_stack([stats.rankdata(covars.loc[idx, c].to_numpy(dtype=float)) for c in covars.columns])
    X1 = np.column_stack([np.ones(len(idx)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return pd.Series(y - X1 @ beta, index=idx)


def partial_spearman(x, y, covars):
    """oscc_upgrade_master.partial_spearman: both x and y residualized; df = n - 2 - k."""
    idx = x.dropna().index.intersection(y.dropna().index).intersection(covars.dropna().index)
    k = covars.shape[1]
    if len(idx) < max(10, k + 3):
        return np.nan, np.nan, len(idx)
    rx = rank_residual(x.loc[idx], covars.loc[idx])
    ry = rank_residual(y.loc[idx], covars.loc[idx])
    rho = float(np.corrcoef(rx.to_numpy(), ry.to_numpy())[0, 1])
    df_ = len(idx) - 2 - k
    if df_ <= 0 or not np.isfinite(rho):
        return rho, np.nan, len(idx)
    rc = float(np.clip(rho, -1 + 1e-15, 1 - 1e-15))
    t = rc * math.sqrt(df_ / max(1e-30, 1 - rc ** 2))
    return rho, float(2 * stats.t.sf(abs(t), df_)), len(idx)


# =============================================================================
# Loaders (mirroring the project scripts)
# =============================================================================

def load_tcga_paper1(path):
    """paper1_master.load_rna: clean symbols, median-impute, log2 if max>100, keep variance>0."""
    rna = pd.read_csv(path, index_col=0, low_memory=False)
    rna.index = [clean_gene_p1(x) for x in rna.index]
    rna = rna.apply(pd.to_numeric, errors="coerce")
    rna = rna.dropna(axis=1, how="all").dropna(axis=0, how="all")
    n_raw = rna.shape[0]
    if rna.isna().any().any():
        med = rna.median(axis=1)
        rna = rna.T.fillna(med).T
    if np.nanmax(rna.to_numpy()) > 100:
        rna = np.log2(rna.clip(lower=0) + 1)
    var = rna.var(axis=1)
    rna = rna.loc[var > 0]
    return rna, n_raw


def harmonize_tcga(x):
    s = str(x).strip()
    return s[:12] if s.startswith("TCGA-") and len(s) >= 12 else s


def load_tcga_upgrade(path, sig_genes, na_policy="error"):
    """oscc_upgrade_master.load_expression (orientation check, 12-character patient IDs)."""
    d = pd.read_csv(path, index_col=0)
    idx_t = np.mean([str(v).startswith("TCGA-") and len(str(v)) >= 12 for v in d.index]) if len(d.index) else 0
    col_t = np.mean([str(v).startswith("TCGA-") and len(str(v)) >= 12 for v in d.columns]) if len(d.columns) else 0
    sig = set(sig_genes)
    if idx_t >= 0.5 and col_t < 0.5:
        d = d.T
    elif col_t >= 0.5 and idx_t < 0.5:
        pass
    elif len(sig & set(pd.Index(d.columns.astype(str)).str.upper())) > len(sig & set(pd.Index(d.index.astype(str)).str.upper())):
        d = d.T
    d.index = pd.Index(d.index.astype(str)).str.upper().str.replace(r"\.\d+$", "", regex=True)
    d.columns = [harmonize_tcga(c) for c in d.columns]
    d = d.loc[~d.index.duplicated(keep="first"), ~pd.Index(d.columns).duplicated(keep="first")]
    d = d.apply(pd.to_numeric, errors="coerce")
    if d.isna().any().any():
        if na_policy == "drop_genes":
            d = d.dropna(axis=0, how="any")
        elif na_policy == "drop_samples":
            d = d.dropna(axis=1, how="any")
        else:
            raise ValueError("expression has missing values and na_policy='error' (as in the pipeline)")
    return d


def normalize_gene_index(d):
    """master_reviewer_resolution.normalize_gene_index"""
    x = d.copy()
    x.index = pd.Index(x.index.astype(str)).str.upper().str.replace(r"\.\d+$", "", regex=True).str.strip()
    if x.index.duplicated().any():
        x = x.groupby(level=0).mean(numeric_only=True)
    return x


def load_expression_generic(path, sig_genes):
    d = read_table(path, index_col=0)
    sig = set(sig_genes)
    idx_up = set(pd.Index(d.index.astype(str)).str.upper().str.split("|").str[0])
    col_up = set(pd.Index(d.columns.astype(str)).str.upper().str.split("|").str[0])
    if len(sig & col_up) > len(sig & idx_up):
        d = d.T
    d.index = pd.Index(d.index.astype(str)).str.split("|").str[0].str.upper().str.strip()
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d.loc[~d.index.duplicated(keep="first"), ~pd.Index(d.columns).duplicated(keep="first")]
    d = d.dropna(axis=1, how="all").dropna(axis=0, how="all")
    return d


def read_geo_series_meta(path):
    """!Sample_* lines of a GEO series matrix (repeated keys concatenated)."""
    meta = {}
    with open_text(path) as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            f = line.rstrip("\n").split("\t")
            key = f[0].lstrip("!")
            vals = [v.strip().strip('"') for v in f[1:]]
            meta.setdefault(key, []).append(vals)
    if "Sample_geo_accession" not in meta:
        return pd.DataFrame()
    gsm = meta["Sample_geo_accession"][0]
    out = pd.DataFrame({"GSM": gsm})
    for k, groups in meta.items():
        if k == "Sample_geo_accession":
            continue
        vals = [" | ".join(g[i] for g in groups if i < len(g) and g[i]) for i in range(len(gsm))]
        out[k] = vals
    return out


def classify_gse30784_row(row):
    """geo_GSE30784_validation_v3.classify_sample"""
    text = " | ".join(str(row[c]) for c in row.index if c != "GSM" and str(row[c]).lower() != "nan").lower()
    if re.search(r"status\s*:\s*(oscc|cancer|tumou?r|squamous)", text):
        return "OSCC"
    if re.search(r"status\s*:\s*dysplasia", text):
        return "Dysplasia"
    if re.search(r"status\s*:\s*(normal|control)", text):
        return "Normal"
    if "oral squamous cell carcinoma" in text or "oscc tissue" in text or "oral cancer tissue" in text:
        return "OSCC"
    if "dysplasia" in text:
        return "Dysplasia"
    if "normal oral" in text or "control oral" in text or "normal tissue" in text:
        return "Normal"
    return "Unknown"


def classify_tumor_normal(text):
    t = str(text).lower()
    if re.search(r"\b(normal|non-?tumou?r|non-?cancer|adjacent|control|healthy)\b", t):
        return "Normal"
    if "dysplasia" in t:
        return "Dysplasia"
    if re.search(r"(tumou?r|cancer|carcinoma|oscc|\bscc\b|malignan)", t):
        return "Tumor"
    return "Unknown"


def load_gpl_annotation(path):
    """geo_GSE30784_validation_v3.load_gpl_annotation (probe -> one or more symbols)."""
    header_index = None
    with open_text(path) as fh:
        for i, line in enumerate(fh):
            f = [x.strip().lower() for x in line.rstrip("\n").split("\t")]
            if len(f) >= 2 and f[0] in {"id", "id_ref"} and any("gene symbol" in x or x == "gene_symbol" for x in f):
                header_index = i
                break
    if header_index is None:
        raise ValueError("GPL570 annotation header not found")
    gpl = pd.read_csv(path, sep="\t", skiprows=header_index, dtype=str, low_memory=False)
    gpl = gpl[~gpl[gpl.columns[0]].astype(str).str.startswith("!")]
    id_col = next((c for c in gpl.columns if str(c).lower().strip() in {"id", "id_ref"}), gpl.columns[0])
    gene_col = next((c for c in gpl.columns if "gene symbol" in str(c).lower() or str(c).lower() == "gene_symbol"), None)
    if gene_col is None:
        raise ValueError("Gene symbol column not found in GPL annotation")
    m = gpl[[id_col, gene_col]].dropna().copy()
    m.columns = ["Probe", "Gene_raw"]

    def split_symbols(s):
        s = str(s).strip()
        if not s or s.upper() in {"---", "NA", "NAN"}:
            return []
        parts = re.split(r"\s*///\s*|\s*//\s*|[;,|]", s)
        genes = []
        for p in parts:
            p = clean_gene_v3(p)
            if p and p not in {"---", "NA", "NAN"} and re.match(r"^[A-Z0-9][A-Z0-9._-]*$", p):
                genes.append(p)
        return sorted(set(genes))

    m["Gene"] = m["Gene_raw"].map(split_symbols)
    m = m.explode("Gene").dropna(subset=["Gene"])
    m["Probe"] = m["Probe"].astype(str).str.strip()
    return m[["Probe", "Gene"]].drop_duplicates()


def load_series_matrix_values(path):
    expr = pd.read_csv(path, sep="\t", comment="!", compression="infer", index_col=0, low_memory=False)
    expr.index = [str(x).strip().strip('"') for x in expr.index]
    expr.columns = [str(x).strip().strip('"') for x in expr.columns]
    return expr.apply(pd.to_numeric, errors="coerce")


def collapse_probes(expr, mapping):
    common = mapping[mapping["Probe"].isin(expr.index)]
    x = expr.loc[common["Probe"].unique()]
    x = x.reset_index().rename(columns={x.reset_index().columns[0]: "Probe"})
    temp = common.merge(x, on="Probe", how="inner")
    sample_cols = [c for c in temp.columns if c not in {"Probe", "Gene"}]
    return temp.groupby("Gene")[sample_cols].median(numeric_only=True)


def ast_assignments(path):
    """Top-level list / dict-of-list literals of strings, with simple Name resolution (no execution)."""
    try:
        tree = ast.parse(Path(path).read_text(errors="ignore"))
    except Exception:
        return {}
    env = {}

    def resolve(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = []
            for e in node.elts:
                r = resolve(e)
                if isinstance(r, str):
                    vals.append(r)
                elif isinstance(r, list):
                    vals.extend(r)
                else:
                    return None
            return vals
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.Dict):
            d = {}
            for k, v in zip(node.keys, node.values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    return None
                rv = resolve(v)
                if rv is None:
                    return None
                d[k.value] = rv
            return d
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = resolve(node.left), resolve(node.right)
            if isinstance(a, list) and isinstance(b, list):
                return a + b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and \
                node.func.id in {"list", "set", "sorted", "tuple"} and len(node.args) == 1:
            return resolve(node.args[0])
        return None

    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        r = resolve(value)
        if r is None:
            continue
        for t in targets:
            env[t.id] = r
    return env


def gene_like_sets(env):
    """Flatten AST assignments into {name: genes} for lists that look like gene symbols."""
    out = {}

    def ok(lst):
        return isinstance(lst, list) and len(lst) >= 3 and \
            np.mean([bool(GENE_RX.match(str(g))) for g in lst]) >= 0.8

    for name, val in env.items():
        if ok(val):
            out[name] = [str(g).upper() for g in val]
        elif isinstance(val, dict):
            for k, v in val.items():
                if ok(v):
                    out[f"{name}[{k}]"] = [str(g).upper() for g in v]
    return out


# =============================================================================
# Context, sections and report
# =============================================================================

class Git:
    def __init__(self, project):
        self.root = None
        if shutil.which("git"):
            rc, out, _ = run_cmd(["git", "-C", str(project), "rev-parse", "--show-toplevel"], 30)
            if rc == 0 and out.strip():
                self.root = Path(out.strip())

    def log_file(self, path, n=15):
        if not self.root:
            return []
        try:
            rel = os.path.relpath(Path(path).resolve(), self.root.resolve())
        except Exception:
            return []
        rc, out, _ = run_cmd(["git", "-C", str(self.root), "log", "--follow", "--date=iso",
                              "--format=%h|%ad|%an|%s", "-n", str(n), "--", rel], 60)
        return [l.split("|", 3) for l in out.splitlines() if l.count("|") >= 3] if rc == 0 else []

    def first_commit_with(self, string, pathspec=None):
        if not self.root:
            return None
        args = ["git", "-C", str(self.root), "log", "--reverse", "--date=iso", "--format=%h|%ad|%s", "-S", string, "--"]
        args += [pathspec] if pathspec else ["*.py", "*.R", "*.r", "*.sh", "*.sbatch", "*.txt", "*.json", "*.md"]
        rc, out, _ = run_cmd(args, 240)
        lines = [l for l in out.splitlines() if l.strip()]
        return lines[0].split("|", 2) if (rc == 0 and lines) else None


class Ctx:
    def __init__(self, args):
        self.args = args
        self.project = Path(args.project).expanduser()
        if not self.project.exists():
            raise SystemExit(f"Project folder not found: {self.project}")
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
        self.out = Path(args.out).expanduser() if args.out else \
            self.project / "results" / f"methods_verification_{stamp}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = now_iso()
        self._logf = open(self.out / "run_log.txt", "a", encoding="utf-8")
        self.cfg_path = Path(args.config).expanduser() if args.config else \
            self.project / "config" / "oscc_upgrade_config.json"
        self.cfg = {}
        if self.cfg_path.exists():
            try:
                self.cfg = json.loads(self.cfg_path.read_text())
            except Exception as e:
                self.log(f"Could not parse config {self.cfg_path}: {e}")
        self.cache = {}
        self.sections = []
        self._scope = {}
        self._text = {}
        self.git = Git(self.project)

    # -- logging and paths -------------------------------------------------
    def log(self, msg):
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        self._logf.write(line + "\n")
        self._logf.flush()

    def remap(self, raw):
        s = str(raw)
        p = Path(s).expanduser()
        if not p.is_absolute():
            return self.project / p
        if p.exists():
            return p
        for root in (self.cfg.get("project_root"), DEFAULT_PROJECT):
            if root:
                r = str(root).rstrip("/")
                if s.startswith(r + "/"):
                    return self.project / s[len(r) + 1:]
        return p

    def path(self, key, cfg_key=None):
        if cfg_key and self.cfg.get(cfg_key):
            return self.remap(self.cfg[cfg_key])
        return self.project / DEFAULTS.get(key, key)

    def rel(self, p):
        try:
            return str(Path(p).resolve().relative_to(self.project.resolve()))
        except Exception:
            return str(p)

    # -- file scopes for text search --------------------------------------
    def scope_files(self, scope):
        if scope in self._scope:
            return self._scope[scope]
        files = []
        if scope == "code":
            files = walk_files(self.project, CODE_EXTS, SKIP_CODE_DIRS, max_files=30000)
        elif scope == "logs":
            for sub in ("logs", "slurm_logs", "log"):
                files += walk_files(self.project / sub, {".out", ".err", ".log", ".txt"}, set(), max_files=20000)
        elif scope == "docs":
            for sub in ("results", "tables", "github_release", "docs", "notes"):
                files += walk_files(self.project / sub, {".md", ".txt", ".json", ".yaml", ".yml", ".log"},
                                    {"__pycache__"}, max_files=20000)
        files = [f for f in files if f.name != SELF_NAME and not str(f).startswith(str(self.out))]
        self._scope[scope] = files
        return files

    def text(self, f, scope="code"):
        key = str(f)
        if key in self._text:
            return self._text[key]
        cap = SCOPE_MAX_BYTES.get(scope, 5_000_000)
        try:
            with open(f, "rt", errors="ignore") as fh:
                t = fh.read(cap)
        except Exception:
            t = ""
        if scope == "code":  # logs and result notes are read on demand, not kept in memory
            self._text[key] = t
        return t

    def search(self, patterns, scope="code", max_hits=3000, flags=re.I):
        rx = [(p, re.compile(p, flags)) for p in patterns]
        hits = []
        for f in self.scope_files(scope):
            t = self.text(f, scope)
            if not t or not any(r.search(t) for _, r in rx):
                continue
            mt = fmt_time(f.stat().st_mtime)
            for i, line in enumerate(t.splitlines(), 1):
                for pat, r in rx:
                    if r.search(line):
                        hits.append({"File": self.rel(f), "Line": i, "Pattern": pat,
                                     "Text": line.strip()[:300], "Modified": mt})
                        break
                if len(hits) >= max_hits:
                    break
            if len(hits) >= max_hits:
                break
        return pd.DataFrame(hits, columns=["File", "Line", "Pattern", "Text", "Modified"])

    def excerpt(self, relfile, lines, context=3, max_out=80):
        f = self.project / relfile if not Path(relfile).is_absolute() else Path(relfile)
        txt = self.text(f).splitlines()
        keep = set()
        for ln in lines:
            for j in range(max(1, ln - context), min(len(txt), ln + context) + 1):
                keep.add(j)
        out, prev = [], None
        for j in sorted(keep):
            if prev is not None and j != prev + 1:
                out.append("   ...")
            out.append(f"{j:5d}  {txt[j - 1][:200]}")
            prev = j
            if len(out) >= max_out:
                out.append("   ... (truncated)")
                break
        return "\n".join(out)


def walk_files(root, exts=None, skip_names=(), max_depth=None, max_files=50000):
    root = Path(root)
    if not root.exists():
        return []
    out = []
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        dirnames[:] = sorted(x for x in dirnames if x not in skip_names and not x.startswith(".")
                             and not x.startswith("methods_verification") and "site-packages" not in x)
        if max_depth is not None and len(d.parts) - base >= max_depth:
            dirnames[:] = []
        for fn in sorted(filenames):
            if exts is not None:
                low = fn.lower()
                suf = Path(low[:-3]).suffix + ".gz" if low.endswith(".gz") else Path(low).suffix
                if suf not in exts and Path(low).suffix not in exts:
                    continue
            out.append(d / fn)
            if len(out) >= max_files:
                return out
    return out


class Sec:
    def __init__(self, ctx, code, title, checklist):
        self.ctx, self.code, self.title, self.checklist = ctx, code, title, checklist
        self.status = "NOT_RUN"
        self.findings, self.body, self.files = [], [], []
        self.elapsed = 0.0

    def h(self, text):
        self.body.append(f"\n#### {text}\n")

    def p(self, text=""):
        self.body.append(str(text) + "\n")

    def li(self, text):
        self.body.append(f"- {text}")

    def kv(self, d):
        for k, v in d.items():
            self.body.append(f"- **{k}:** {v}")
        self.body.append("")

    def table(self, df, max_rows=40):
        self.body.append(md_table(df, max_rows))

    def code_block(self, text, lang="text"):
        self.body.append(f"```{lang}\n{str(text).rstrip()}\n```\n")

    def find(self, text):
        self.findings.append(text)
        self.ctx.log(f"   [{self.code}] {text}")

    def save(self, df, name, index=False):
        fn = f"{self.code}_{name}.csv"
        df.to_csv(self.ctx.out / fn, index=index)
        self.files.append(fn)
        return self.ctx.out / fn

    def save_text(self, text, name):
        fn = f"{self.code}_{name}"
        (self.ctx.out / fn).write_text(str(text), encoding="utf-8")
        self.files.append(fn)


SECTIONS = OrderedDict()


def section(code, title, checklist):
    def deco(fn):
        SECTIONS[code] = (title, checklist, fn)
        return fn
    return deco


def write_report(ctx):
    L = ["# OSCC Methods verification report\n",
         f"- Run started: {ctx.started}\n- Project: `{ctx.project}`\n- Output folder: `{ctx.out}`\n"
         f"- Config: `{ctx.cfg_path}` ({'read' if ctx.cfg else 'not found'})\n- Script: {VERSION}\n",
         "The script only read project files; everything it wrote is in the output folder above.\n",
         "Status: FOUND = answered from project files; PARTIAL = evidence found, needs your confirmation; "
         "NOT_FOUND = inputs missing; SKIPPED = not requested; ERROR = traceback in that section.\n",
         "## Summary\n"]
    rows = [{"Section": f"{s.code}. {s.title}", "Status": s.status,
             "Key finding": s.findings[0] if s.findings else ""} for s in ctx.sections]
    L.append(md_table(pd.DataFrame(rows), 60))
    L.append("\nNot checkable by code: the ethics/IRB determination, and the wording that GSE30784 "
             "was used to select the 146 candidates (so it is not an independent validation of them).\n")
    for s in ctx.sections:
        L.append(f"\n## {s.code}. {s.title}\n")
        L.append(f"**Checklist item:** {s.checklist}  \n**Status:** {s.status}  \n**Run time:** {s.elapsed:.1f} s\n")
        if s.findings:
            L.append("**Key findings**\n")
            L.extend(f"- {f}" for f in s.findings)
            L.append("")
        if s.files:
            L.append("**Files:** " + ", ".join(f"`{f}`" for f in s.files) + "\n")
        if s.body:
            L.append("**Details**\n")
            L.extend(s.body)
    (ctx.out / "methods_verification_report.md").write_text("\n".join(L), encoding="utf-8")
    pd.DataFrame([{"Section": s.code, "Title": s.title, "Checklist_item": s.checklist, "Status": s.status,
                   "Findings": " || ".join(s.findings), "Files": ";".join(s.files)} for s in ctx.sections]
                 ).to_csv(ctx.out / "methods_verification_summary.csv", index=False)


# =============================================================================
# Shared data accessors (cached)
# =============================================================================

def get_signatures(ctx):
    if "sig" in ctx.cache:
        return ctx.cache["sig"]
    out = {}
    for key, cfg_key, fb in (("angio", "angio_signature", FALLBACK_ANGIO),
                             ("emt", "emt_signature", FALLBACK_EMT),
                             ("pemt", None, FALLBACK_PEMT)):
        p = ctx.path(key, cfg_key)
        genes = read_gene_list(p) if p.exists() else []
        out[key + "_src"] = ctx.rel(p) if genes else "built-in fallback (file not found)"
        out[key] = genes or list(fb)
    ctx.cache["sig"] = out
    return out


def get_tcga_p1(ctx):
    if "tcga_p1" not in ctx.cache:
        p = ctx.path("tcga_rna")
        if not p.exists():
            p = ctx.path("tcga_rna", "tcga_expression")
        if not p.exists():
            raise FileNotFoundError(f"TCGA expression not found ({p})")
        ctx.log(f"   loading TCGA expression {ctx.rel(p)}")
        rna, n_raw = load_tcga_paper1(p)
        ctx.cache["tcga_p1"] = (p, rna, n_raw)
    return ctx.cache["tcga_p1"]


def get_frozen146(ctx):
    p = ctx.path("frozen146", "frozen_146")
    if not p.exists():
        return p, None, []
    d = pd.read_csv(p, sep=sniff_sep(p))
    gcol = detect_col(d, exact=("Gene", "gene", "Symbol"))
    d["Gene"] = d[gcol or d.columns[0]].astype(str).str.upper().str.strip()
    return p, d, d["Gene"].tolist()


def get_focused(ctx):
    p = ctx.path("focused10", "focused_10")
    genes = read_gene_list(p) if p.exists() else []
    return (genes, ctx.rel(p)) if genes else (list(FALLBACK_FOCUSED), "built-in list (focused_10 file not found)")


def get_frozen_bridge(ctx):
    p = ctx.path("bridge", "bridge_genes")
    if not p.exists():
        return p, set()
    d = pd.read_csv(p, sep=sniff_sep(p))
    gcol = detect_col(d, exact=("Gene", "gene", "Symbol")) or d.columns[0]
    return p, set(d[gcol].astype(str).str.upper().str.strip())


def get_tcga_clinical(ctx):
    if "clin" in ctx.cache:
        return ctx.cache["clin"]
    p = ctx.path("tcga_clinical", "tcga_clinical")
    if not p.exists():
        ctx.cache["clin"] = (None, p, {})
        return ctx.cache["clin"]
    d = pd.read_csv(p, sep=sniff_sep(p), low_memory=False)
    pid_col = None
    for c in d.columns:
        s = d[c].astype(str)
        if s.str.match(TCGA_RX, na=False).mean() > 0.8:
            pid_col = c
            if str(c).lower() in {"bcr_patient_barcode", "patient_id", "patient", "_patient_id", "submitter_id",
                                  "case_submitter_id"}:
                break
    if pid_col is None and pd.Index(d.index.astype(str)).str.match(TCGA_RX).mean() > 0.8:
        d = d.reset_index()
        pid_col = d.columns[0]
    if pid_col is None:
        raise ValueError("No TCGA barcode column found in the clinical file")
    d["_patient"] = d[pid_col].astype(str).str.strip().str[:12]

    oral_words = ["tongue", "floor of mouth", "buccal", "alveolar", "palate", "lip", "gum", "gingiva",
                  "oral cavity", "mouth", "oropharynx", "tonsil"]
    best, best_score = None, 0.0
    for c in d.columns:
        if c in {"_patient", pid_col}:
            continue
        s = d[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        vals = s.dropna().astype(str).str.lower()
        if vals.empty:
            continue
        score = float(np.mean([any(w in v for w in oral_words) for v in vals]))
        if re.search(r"(?i)anatomic|subdivision|subsite|site", str(c)):
            score += 0.5
        if score > best_score:
            best, best_score = c, score
    site_col = best if best_score >= 0.6 else None

    def hpv_col(prefer):
        cands = [c for c in d.columns if re.search(r"(?i)hpv|p16", str(c))]
        pool = [c for c in cands if re.search(prefer, str(c), re.I)] or ([] if prefer == "ish" else cands)
        best_c, best_n = None, 0
        for c in pool:
            n = int(d[c].map(norm_hpv).notna().sum())
            if n > best_n:
                best_c, best_n = c, n
        return best_c

    cols = {"patient": pid_col, "subsite": site_col, "hpv_p16": hpv_col("p16"), "hpv_ish": hpv_col("ish")}
    ctx.cache["clin"] = (d, p, cols)
    return ctx.cache["clin"]


def sample_clinical_table(ctx, samples):
    d, p, cols = get_tcga_clinical(ctx)
    meta = pd.DataFrame(index=pd.Index(samples, name="Sample"))
    meta["Patient"] = [str(x)[:12] for x in meta.index]
    if d is None:
        return meta, cols
    keep = [c for c in (cols.get("subsite"), cols.get("hpv_p16"), cols.get("hpv_ish")) if c]
    sub = d[["_patient"] + keep].copy()
    if cols.get("subsite"):
        sub = sub.sort_values(cols["subsite"], na_position="last")
    sub = sub.drop_duplicates("_patient").set_index("_patient")
    if cols.get("subsite"):
        meta["Subsite"] = meta["Patient"].map(sub[cols["subsite"]])
        meta["Base_of_tongue"] = meta["Subsite"].astype(str).str.contains(r"base\s*of\s*tongue", case=False,
                                                                         regex=True, na=False)
    if cols.get("hpv_p16"):
        meta["HPV_p16"] = meta["Patient"].map(sub[cols["hpv_p16"]]).map(norm_hpv)
    if cols.get("hpv_ish"):
        meta["HPV_ISH"] = meta["Patient"].map(sub[cols["hpv_ish"]]).map(norm_hpv)
    return meta, cols


def get_gse30784(ctx):
    """Gene x sample GSE30784 matrix built like geo_GSE30784_validation_v3, plus sample classes."""
    if "gse" in ctx.cache:
        return ctx.cache["gse"]
    mpath, gpath = ctx.path("gse30784_matrix"), ctx.path("gpl570")
    if not mpath.exists():
        alt = [f for f in all_data_files(ctx) if "GSE30784" in f.name and "series_matrix" in f.name]
        mpath = alt[0] if alt else mpath
    if not gpath.exists():
        alt = [f for f in all_data_files(ctx) if f.name.startswith("GPL570") and "annot" in f.name]
        gpath = alt[0] if alt else gpath
    expr, note = None, ""
    if mpath.exists() and gpath.exists():
        ctx.log(f"   building GSE30784 gene matrix from {ctx.rel(mpath)} + {ctx.rel(gpath)}")
        probes = load_series_matrix_values(mpath)
        expr = collapse_probes(probes, load_gpl_annotation(gpath))
        note = f"series matrix + GPL570 annotation, median of probes per symbol ({ctx.rel(mpath)})"
    else:
        legacy = [f for f in all_data_files(ctx) if "GSE30784" in f.name and "gene_expression" in f.name]
        if legacy:
            expr = load_expression_generic(legacy[0], FALLBACK_ANGIO + FALLBACK_EMT)
            note = f"legacy processed file {ctx.rel(legacy[0])} (series matrix not found)"
    classes = None
    mp = ctx.path("gse30784_meta")
    if mp.exists():
        md = pd.read_csv(mp)
        if {"GSM", "Class"} <= set(md.columns):
            classes = md.set_index("GSM")["Class"].astype(str)
    if classes is None and mpath.exists():
        md = read_geo_series_meta(mpath)
        if len(md):
            md["Class"] = md.apply(classify_gse30784_row, axis=1)
            classes = md.set_index("GSM")["Class"]
    ctx.cache["gse"] = (expr, classes, note)
    return ctx.cache["gse"]


def all_data_files(ctx):
    if "data_files" not in ctx.cache:
        files = []
        for sub in ("data_raw", "data_processed_new", "data_processed", "data"):
            files += walk_files(ctx.project / sub, None, {"__pycache__"}, max_depth=6, max_files=60000)
        ctx.cache["data_files"] = files
    return ctx.cache["data_files"]


# =============================================================================
# A. Software versions
# =============================================================================

R_TEMPLATE = r'''
pk <- c(%s)
cat("R_VERSION\t", R.version.string, "\n", sep="")
cat("R_HOME\t", R.home(), "\n", sep="")
cat("LIBPATHS\t", paste(.libPaths(), collapse=";"), "\n", sep="")
f <- function(x) { if (is.null(x) || length(x) == 0 || all(is.na(x))) "" else gsub("[\t\r\n]+", " ", paste(x, collapse=" ")) }
for (p in pk) {
  d <- suppressWarnings(tryCatch(utils::packageDescription(p), error = function(e) NA))
  if (!inherits(d, "packageDescription")) { cat("PKG\t", p, "\tNOT_INSTALLED\n", sep=""); next }
  cat("PKG\t", p, "\t", f(d$Version), "\t", f(d$Repository), "\t", f(d$RemoteType), "\t",
      f(d$RemoteUsername), "\t", f(d$RemoteRepo), "\t", f(d$RemoteSha), "\t", f(d$Packaged), "\t",
      f(d$Built), "\t", f(dirname(dirname(attr(d, "file")))), "\n", sep="")
}
'''


def r_query(ctx, packages):
    if "r_out" in ctx.cache:
        return ctx.cache["r_out"]
    expr = R_TEMPLATE % ",".join(f'"{p}"' for p in packages)
    if ctx.args.r_module:
        cmd = ["bash", "-lc", f"module load {ctx.args.r_module} >/dev/null 2>&1; Rscript -e {shlex.quote(expr)}"]
    else:
        rs = ctx.args.rscript or shutil.which("Rscript")
        if not rs:
            ctx.cache["r_out"] = (None, "Rscript not found on PATH. Load your R module first or pass --r-module R/<version>.")
            return ctx.cache["r_out"]
        cmd = [rs, "-e", expr]
    rc, out, err = run_cmd(cmd, timeout=300)
    if "R_VERSION" not in out:
        ctx.cache["r_out"] = (None, (err or out or f"exit code {rc}")[-1500:])
    else:
        ctx.cache["r_out"] = (out, "")
    return ctx.cache["r_out"]


def parse_conda_history(path):
    events, cur, cmd = [], None, ""
    try:
        lines = Path(path).read_text(errors="ignore").splitlines()
    except Exception:
        return events
    for line in lines:
        m = re.match(r"^==> (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) <==", line)
        if m:
            cur = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            cmd = ""
            continue
        if line.startswith("# cmd:"):
            cmd = line[6:].strip()
            continue
        m = re.match(r"^([+-])(\S+)$", line.strip())
        if m and cur is not None:
            spec = m.group(2).split("::")[-1]
            parts = spec.rsplit("-", 2)
            if len(parts) == 3:
                events.append({"When": cur, "Action": m.group(1), "Package": parts[0], "Version": parts[1],
                               "Build": parts[2], "Command": cmd})
    return events


def versions_at(events, when):
    state = {}
    by_time = {}
    for e in events:
        by_time.setdefault(e["When"], []).append(e)
    for t in sorted(by_time):
        if t > when:
            break
        for e in by_time[t]:
            if e["Action"] == "-":
                state.pop(e["Package"], None)
        for e in by_time[t]:
            if e["Action"] == "+":
                state[e["Package"]] = e["Version"]
    return state


@section("A", "Software versions",
         "Software: package versions from the final runs; add the R, estimate and InstaPrism versions")
def sec_A(ctx, s):
    # 1. Interpreter
    s.h("Python interpreter running this check")
    s.kv({"Python": sys.version.split()[0], "Executable": sys.executable, "sys.prefix": sys.prefix,
          "CONDA_PREFIX": os.environ.get("CONDA_PREFIX", ""),
          "CONDA_DEFAULT_ENV": os.environ.get("CONDA_DEFAULT_ENV", ""), "Platform": platform.platform()})

    # 2. Third-party imports used by the project scripts
    std = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    pyfiles = [f for f in ctx.scope_files("code") if f.suffix == ".py"]
    local = {f.stem for f in pyfiles} | {f.parent.name for f in pyfiles} | {"src"}
    counts = Counter()
    for f in pyfiles:
        try:
            tree = ast.parse(ctx.text(f))
        except Exception:
            continue
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
        counts.update(m for m in mods if m not in std and m not in local)
    try:
        pkgdist = im.packages_distributions()
    except Exception:
        pkgdist = {}
    dist_mod = OrderedDict()
    for mod in counts:
        for dname in pkgdist.get(mod, [mod]):
            dist_mod.setdefault(dname.lower(), (dname, mod))
    names = OrderedDict()
    for p in PY_INTEREST:
        dname, mod = dist_mod.pop(p.lower(), (p, None))
        names[dname] = mod
    for dname, mod in dist_mod.values():
        names.setdefault(dname, mod)
    rows = []
    for dname, mod in names.items():
        row = {"Distribution": dname, "Import_name": mod or "", "Scripts_importing": counts.get(mod, 0) if mod else "",
               "Version_now": "", "Installer": "", "Installed_at": "", "Location": ""}
        try:
            d = im.distribution(dname)
            row["Version_now"] = d.version
            row["Installer"] = (d.read_text("INSTALLER") or "").strip()
            path = getattr(d, "_path", None)
            if path and Path(path).exists():
                row["Installed_at"] = fmt_time(Path(path).stat().st_mtime)
                row["Location"] = str(Path(path).parent)
        except Exception:
            pass
        rows.append(row)
    pyv = pd.DataFrame(rows)
    s.save(pyv, "python_packages_current_env")
    s.h("Python packages (current environment)")
    s.table(pyv[pyv["Version_now"] != ""][["Distribution", "Version_now", "Installer", "Installed_at",
                                             "Scripts_importing"]], 40)
    missing = pyv[(pyv["Version_now"] == "") & (pyv["Scripts_importing"].astype(str) != "")]
    if len(missing):
        s.li("Imported by project scripts but not installed in this environment: " +
             ", ".join(missing["Distribution"].astype(str)))

    # 3. Environments named in SLURM / shell scripts
    jobs = []
    act_rx = re.compile(r"^\s*(?:conda|mamba|micromamba|source)\s+activate\s+(\S+)")
    mod_rx = re.compile(r"^\s*module\s+(?:load|add)\s+(.+)$")
    run_rx = re.compile(r"^\s*(?:srun\s+)?(python3?|Rscript)\s+(\S+)")
    for f in ctx.scope_files("code"):
        if f.suffix.lower() not in {".sh", ".sbatch", ".slurm", ".job", ".bash", ".pbs"} and \
                "#SBATCH" not in ctx.text(f)[:5000]:
            continue
        for i, line in enumerate(ctx.text(f).splitlines(), 1):
            for kind, rx in (("activate", act_rx), ("module", mod_rx), ("runs", run_rx)):
                m = rx.search(line)
                if m:
                    val = m.group(1) if kind != "runs" else f"{m.group(1)} {m.group(2)}"
                    jobs.append({"File": ctx.rel(f), "Line": i, "Kind": kind, "Value": val.strip()})
    jobs = pd.DataFrame(jobs, columns=["File", "Line", "Kind", "Value"])
    s.save(jobs, "job_scripts_envs_modules")
    s.h("Environments and modules named in job scripts")
    if len(jobs):
        summ = jobs.groupby(["Kind", "Value"]).size().reset_index(name="N_lines").sort_values(
            ["Kind", "N_lines"], ascending=[True, False])
        s.table(summ, 30)
    else:
        s.p("No job scripts with `conda activate` / `module load` lines were found in the project code.")

    # 4. conda environments and their install history
    prefixes = OrderedDict()
    for pth in [sys.prefix, os.environ.get("CONDA_PREFIX")] + list(ctx.args.conda_prefix or []):
        if pth:
            prefixes[str(Path(pth))] = "given/current"
    exe = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
    named = {}
    if exe:
        rc, out, _ = run_cmd([exe, "env", "list", "--json"], 120)
        if rc == 0:
            try:
                for e in json.loads(out).get("envs", []):
                    named[Path(e).name] = e
            except Exception:
                pass
    for v in jobs.loc[jobs["Kind"] == "activate", "Value"].unique() if len(jobs) else []:
        v = v.strip("'\"")
        if v in named:
            prefixes.setdefault(str(Path(named[v])), f"activated in job scripts ({v})")
        elif "/" in v and Path(v).exists():
            prefixes.setdefault(str(Path(v)), "activated in job scripts")

    result_keys = ["program_scores", "bridge", "frozen146", "estimate", "fractions", "frac_retention",
                   "random_null", "coupling_hallmark", "kegg_bridge", "gse30784_summary", "mimat_used", "legacy_9d"]
    results = [(k, ctx.path(k)) for k in result_keys if ctx.path(k).exists()]
    hist_rows, at_rows, env_rows = [], [], []
    for pref, why in prefixes.items():
        hp = Path(pref) / "conda-meta" / "history"
        cm = Path(pref) / "conda-meta"
        current = {}
        if cm.exists():
            for j in cm.glob("*.json"):
                parts = j.stem.rsplit("-", 2)
                if len(parts) == 3 and parts[0] in CONDA_INTEREST:
                    current[parts[0]] = parts[1]
        events = parse_conda_history(hp) if hp.exists() else []
        env_rows.append({"Prefix": pref, "Why": why, "Has_history": hp.exists(), "History_events": len(events),
                         **{f"now:{k}": v for k, v in sorted(current.items())}})
        for e in events:
            if e["Package"] in CONDA_INTEREST:
                hist_rows.append({"Prefix": pref, **{k: (v.strftime("%Y-%m-%d %H:%M:%S") if k == "When" else v)
                                                     for k, v in e.items()}})
        if events:
            for k, rp in results:
                when = dt.datetime.fromtimestamp(rp.stat().st_mtime)
                state = versions_at(events, when)
                at_rows.append({"Prefix": Path(pref).name, "Result": k, "Result_modified": fmt_time(rp.stat().st_mtime),
                                **{pk: state.get(pk, "") for pk in CONDA_INTEREST if any(pk == e["Package"] for e in events)}})
    if env_rows:
        s.save(pd.DataFrame(env_rows), "conda_envs")
    if hist_rows:
        s.save(pd.DataFrame(hist_rows), "conda_history_events")
    s.h("conda environments checked")
    s.table(pd.DataFrame(env_rows), 10)
    if at_rows:
        at = pd.DataFrame(at_rows)
        s.save(at, "versions_in_effect_at_result_time")
        s.h("Versions in effect when each key result file was last written (from conda history)")
        s.p("Assumes the result was produced in that environment; the job-script table above shows which "
            "environment the runs activated.")
        s.table(at, 40)
        first = at.iloc[0]
        vals = ", ".join(f"{c} {first[c]}" for c in at.columns if c not in {"Prefix", "Result", "Result_modified"} and first[c])
        s.find(f"conda history ({first['Prefix']}) at {first['Result']} ({first['Result_modified']}): {vals}")
    else:
        s.p("No conda history was available for the environments above, so run-time versions cannot be "
            "reconstructed from install logs. Pass --conda-prefix /path/to/env for the environment used for the runs.")

    # Pip packages installed after the last key result (their current version may not be the run version)
    if results:
        last = max(rp.stat().st_mtime for _, rp in results)
        late = pyv[(pyv["Installed_at"] != "") & (pyv["Distribution"].isin(PY_INTEREST))].copy()
        is_late = late["Installed_at"].map(lambda x: dt.datetime.strptime(x, "%Y-%m-%d %H:%M:%S").timestamp() > last)
        late = late[is_late.astype(bool)]
        if len(late):
            s.find("Installed or changed after the last key result was written (version now may differ from run "
                   "version): " + ", ".join(f"{a} {b}" for a, b in zip(late["Distribution"], late["Version_now"])))
        else:
            s.find(f"All interest packages in this environment were installed before the last key result "
                   f"({fmt_time(last)}); current versions: " +
                   ", ".join(f"{a} {b}" for a, b in zip(pyv["Distribution"], pyv["Version_now"])
                             if a in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "lifelines", "gseapy") and b))

    # 5. R and R packages
    rpk = Counter()
    rx_lib = [r"library\(\s*['\"]?([A-Za-z][A-Za-z0-9.]*)", r"require\(\s*['\"]?([A-Za-z][A-Za-z0-9.]*)",
              r"requireNamespace\(\s*['\"]([A-Za-z][A-Za-z0-9.]*)", r"\b([A-Za-z][A-Za-z0-9.]*)::"]
    for f in ctx.scope_files("code"):
        if f.suffix.lower() in {".r", ".rmd", ".qmd"}:
            t = ctx.text(f)
            found = set()
            for r in rx_lib:
                found.update(re.findall(r, t))
            rpk.update(found)
    base_r = {"base", "utils", "stats", "methods", "graphics", "grDevices", "tools", "parallel", "datasets",
              "grid", "splines", "stats4", "tcltk", "compiler"}
    pkgs = list(dict.fromkeys(R_FIXED + sorted(k for k in rpk if k not in base_r)))
    out, err = r_query(ctx, pkgs)
    s.h("R and R packages")
    if out is None:
        s.p(f"R could not be queried: {err}")
        r_status = False
    else:
        r_rows, info = [], {}
        for line in out.splitlines():
            f = line.split("\t")
            if f[0] in {"R_VERSION", "R_HOME", "LIBPATHS"} and len(f) > 1:
                info[f[0]] = f[1]
            elif f[0] == "PKG":
                if len(f) >= 3 and f[2] == "NOT_INSTALLED":
                    r_rows.append({"Package": f[1], "Version": "not installed", "Used_in_R_scripts": rpk.get(f[1], 0)})
                elif len(f) >= 11:
                    r_rows.append({"Package": f[1], "Version": f[2], "Repository": f[3], "RemoteType": f[4],
                                   "Remote": f"{f[5]}/{f[6]}".strip("/"), "RemoteSha": f[7], "Packaged": f[8],
                                   "Built": f[9], "Library": f[10], "Used_in_R_scripts": rpk.get(f[1], 0)})
        s.kv({"R": info.get("R_VERSION", ""), "Libraries": info.get("LIBPATHS", "")})
        rdf = pd.DataFrame(r_rows)
        s.save(rdf, "r_packages")
        s.table(rdf, 40)
        got = {r["Package"]: r["Version"] for r in r_rows}
        s.find(f"{info.get('R_VERSION', 'R ?')}; estimate {got.get('estimate', '?')}; InstaPrism "
               f"{got.get('InstaPrism', '?')}; BayesPrism {got.get('BayesPrism', '?')}")
        r_status = True

    # 6. Version strings in logs (run-time evidence)
    vrx = r"(?i)\b(python|numpy|pandas|scipy|statsmodels|scikit-learn|sklearn|lifelines|gseapy|R version|" \
          r"estimate|InstaPrism|BayesPrism|miRBaseConverter|cptac)\b[^\n]{0,30}?\bv?(\d+\.\d+(?:\.\d+)?)"
    hits = []
    for f in ctx.scope_files("logs") + ctx.scope_files("docs"):
        t = ctx.text(f, "logs")
        if not t:
            continue
        for m in re.finditer(vrx, t):
            hits.append({"File": ctx.rel(f), "Modified": fmt_time(f.stat().st_mtime), "Tool": m.group(1),
                         "Version": m.group(2), "Context": t[max(0, m.start() - 40):m.end() + 20].replace("\n", " ")})
            if len(hits) > 5000:
                break
    vh = pd.DataFrame(hits, columns=["File", "Modified", "Tool", "Version", "Context"])
    s.save(vh, "version_strings_in_logs")
    s.h("Version strings found in logs and result notes")
    if len(vh):
        s.table(vh.groupby(["Tool", "Version"]).agg(N=("File", "size"), Latest_file=("Modified", "max")).reset_index()
                .sort_values("Latest_file", ascending=False), 30)
    else:
        s.p("No version strings were found in logs/ or result notes.")

    # 7. SLURM accounting for jobs whose logs are in logs/
    if not ctx.args.no_sacct and shutil.which("sacct"):
        ids = OrderedDict()
        for f in ctx.scope_files("logs"):
            m = re.search(r"[_\-.](\d{6,10})(?:_\d+)?\.(?:out|err|log)$", f.name)
            if m:
                ids.setdefault(m.group(1), ctx.rel(f))
        rows = []
        idl = list(ids)[:400]
        for i in range(0, len(idl), 50):
            rc, out, _ = run_cmd(["sacct", "-X", "-n", "-P", "-j", ",".join(idl[i:i + 50]),
                                  "--format=JobID,JobName%60,Submit,Start,End,State,Elapsed,NodeList"], 120)
            for line in out.splitlines():
                f = line.split("|")
                if len(f) >= 8:
                    rows.append({"JobID": f[0], "JobName": f[1], "Submit": f[2], "Start": f[3], "End": f[4],
                                 "State": f[5], "Elapsed": f[6], "NodeList": f[7], "Log": ids.get(f[0].split("_")[0], "")})
        if rows:
            sj = pd.DataFrame(rows).sort_values("Start")
            s.save(sj, "slurm_jobs")
            s.h("SLURM jobs with logs in the project (sacct)")
            s.table(sj.tail(30), 30)
    s.status = "FOUND" if (at_rows or len(vh)) and r_status else "PARTIAL"


# =============================================================================
# B. Data sources and units
# =============================================================================

ID_PATTERNS = OrderedDict([
    ("MIMAT accession", r"^MIMAT\d+"),
    ("miRNA name (hsa-)", r"^hsa-(?:mir|let|miR)"),
    ("450K/EPIC probe", r"^(?:cg|ch\.|rs)\d+"),
    ("Ensembl gene", r"^ENSG\d+"),
    ("Ensembl protein", r"^ENSP\d+"),
    ("RefSeq protein", r"^(?:NP|XP)_\d+"),
    ("Symbol-like", r"^[A-Z0-9][A-Za-z0-9.\-]*$"),
])


def id_types(labels, n=5000):
    s = pd.Series(pd.Index(labels).astype(str)[:n])
    return {k: round(float(s.str.contains(v, regex=True).mean()), 3) for k, v in ID_PATTERNS.items()}


def sample_id_summary(cols):
    s = pd.Series(pd.Index(cols).astype(str))
    out = {"n": len(s), "examples": ", ".join(s.head(3))}
    tc = s.str.match(TCGA_RX, na=False)
    if tc.mean() > 0.5:
        out["TCGA_barcode_lengths"] = dict(Counter(s[tc].str.len()))
        codes = s[tc].str.extract(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-(\d{2})")[0].fillna("none")
        out["TCGA_sample_type_codes"] = dict(Counter(codes))
    cp = s.str.match(r"^C3[LN]-\d+", na=False)
    if cp.mean() > 0.3:
        out["CPTAC_IDs"] = round(float(cp.mean()), 3)
        out["ID_suffixes"] = dict(Counter(s.str.extract(r"^C3[LN]-\d+(.*)$")[0].fillna("")).most_common(6))
    return out


def characterize(df):
    X = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    res = {"rows": df.shape[0], "cols": df.shape[1]}
    if X.size == 0:
        return res
    fin = X[np.isfinite(X)]
    res["frac_missing"] = round(float(np.mean(~np.isfinite(X))), 4)
    if fin.size:
        q = np.quantile(fin, [0, .01, .5, .99, 1])
        res.update({"min": q[0], "p01": q[1], "median": q[2], "p99": q[3], "max": q[4],
                    "frac_zero": round(float(np.mean(fin == 0)), 4)})
        samp = fin[::max(1, fin.size // 200000)]
        res["all_integer"] = bool(np.all(np.abs(samp - np.round(samp)) < 1e-9))
        res["column_sum_median"] = float(np.median(np.nansum(np.where(np.isfinite(X), X, 0), axis=0)))
        res["column_median_median"] = float(np.nanmedian(np.nanmedian(X, axis=0)))
    return res


def guess_units(kind, c):
    if "max" not in c:
        return "no numeric values"
    mn, mx, med = c["min"], c["max"], c.get("column_median_median", np.nan)
    if kind == "mirna":
        if c.get("all_integer") and mx > 100:
            return "integer read counts"
        if 0.9e6 <= c.get("column_sum_median", 0) <= 1.1e6:
            return "RPM, linear (columns sum to about 1e6)"
        if mn >= 0 and mx <= 30:
            return "log2 scale (consistent with log2(RPM+1))"
        return "unclear"
    if kind == "methylation":
        if mn >= 0 and mx <= 1:
            return "beta values (0-1)"
        return "not beta values (negative or >1 values present; M-values?)"
    if kind == "rna":
        if mn >= 0 and mx > 1000:
            return "linear scale (TPM/FPKM-like)"
        if mx <= 30:
            return "log2-transformed (e.g. log2(TPM+1))"
        return "unclear"
    if kind == "protein":
        if np.isfinite(med) and abs(med) < 0.25 and mn < 0:
            return "log2 ratios, median-centred per sample (TMT-style relative abundance)"
        if 10 <= c["median"] <= 40:
            return "log2 intensities"
        if mn >= 0 and mx > 1000:
            return "linear intensities"
        return "unclear"
    return ""


def read_rows_subset(path, max_rows=None, wanted=None, max_lines=None):
    with open_text(path) as fh:
        header = fh.readline().rstrip("\n\r")
        sep = "\t" if header.count("\t") >= header.count(",") else ","
        cols = [c.strip().strip('"') for c in header.split(sep)]
        keys, rows = [], []
        for i, line in enumerate(fh):
            if max_lines is not None and i >= max_lines:
                break
            if max_rows is not None and len(rows) >= max_rows:
                break
            k, _, rest = line.partition(sep)
            k = k.strip().strip('"')
            if wanted is not None and k not in wanted:
                continue
            keys.append(k)
            rows.append(rest.rstrip("\n\r").split(sep))
            if wanted is not None and len(keys) >= len(wanted):
                break
    ncol = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (ncol - len(r)) if len(r) < ncol else r[:ncol] for r in rows]
    if len(cols) == ncol + 1:
        names = cols[1:]
    elif len(cols) == ncol:
        names = cols
    else:
        names = [f"col{i}" for i in range(ncol)]
    df = pd.DataFrame(rows, index=keys, columns=[str(c).strip('"') for c in names])
    return df.apply(pd.to_numeric, errors="coerce")


def align_samples(a_cols, b_cols):
    best = (None, 0)
    for L in (None, 16, 15, 12):
        ac = pd.Index([str(c) if L is None else str(c)[:L] for c in a_cols])
        bc = pd.Index([str(c) if L is None else str(c)[:L] for c in b_cols])
        n = len(ac.drop_duplicates().intersection(bc.drop_duplicates()))
        if n > best[1]:
            best = (L, n)
    return best


def compare_values(proc, raw, rng, max_cells=200000):
    L, _ = align_samples(proc.columns, raw.columns)
    def cut(df):
        d = df.copy()
        d.columns = [str(c) if L is None else str(c)[:L] for c in d.columns]
        return d.loc[:, ~pd.Index(d.columns).duplicated()]
    p2, r2 = cut(proc), cut(raw)
    p2.index = pd.Index(p2.index.astype(str))
    r2.index = pd.Index(r2.index.astype(str))
    feats = p2.index.drop_duplicates().intersection(r2.index.drop_duplicates())
    samps = pd.Index(p2.columns).intersection(pd.Index(r2.columns))
    if len(feats) == 0 or len(samps) == 0:
        return {"common_features": len(feats), "common_samples": len(samps), "relation": "no overlap"}
    if len(feats) * len(samps) > max_cells:
        k = max(1, max_cells // len(samps))
        feats = pd.Index(rng.choice(feats.to_numpy(), size=min(k, len(feats)), replace=False))
    a = p2.loc[~p2.index.duplicated()].loc[feats, samps].to_numpy(dtype=float).ravel()
    b = r2.loc[~r2.index.duplicated()].loc[feats, samps].to_numpy(dtype=float).ravel()
    out = {"common_features": len(feats), "common_samples": len(samps), "sample_id_truncation": L or "none"}
    best = ("none", 0.0)
    for name, bb in (("identical", b), ("processed = log2(raw+1)", np.log2(np.clip(b, 0, None) + 1)),
                     ("raw = log2(processed+1)", None)):
        aa = a if bb is not None else np.log2(np.clip(a, 0, None) + 1)
        bb = bb if bb is not None else b
        m = np.isfinite(aa) & np.isfinite(bb)
        if m.sum() == 0:
            continue
        eq = float(np.mean(np.abs(aa[m] - bb[m]) < 1e-6))
        out[f"{name}: frac_equal"] = round(eq, 4)
        if m.sum() > 2 and np.std(aa[m]) > 0 and np.std(bb[m]) > 0:
            out[f"{name}: pearson"] = round(float(np.corrcoef(aa[m], bb[m])[0, 1]), 5)
        if eq > best[1]:
            best = (name, eq)
    out["relation"] = best[0] if best[1] > 0.99 else f"no exact relation (best: {best[0]} {best[1]:.3f})"
    return out


def dedupe_hits(df):
    """One row per distinct text line (backup copies of scripts repeat the same lines)."""
    if df is None or not len(df):
        return df
    d = df.copy()
    d["N_files"] = d.groupby("Text")["File"].transform("nunique")
    return d.drop_duplicates("Text", keep="first")


def writer_lines(ctx, basename):
    hits = ctx.search([re.escape(basename)])
    if not len(hits):
        return hits
    hits["Writes"] = hits["Text"].str.contains(r"to_csv|write|savez|to_parquet|fwrite|write\.csv|write\.table|>\s*\S",
                                               regex=True)
    return hits


@section("B", "Data sources and units",
         "TCGA methylation and miRNA data: source, release, units; CPTAC-HNSCC: source, release, protein units")
def sec_B(ctx, s):
    rng = np.random.default_rng(ctx.args.seed)
    # 1. Inventory
    inv = []
    for f in all_data_files(ctx)[:8000]:
        try:
            st = f.stat()
            inv.append({"Path": ctx.rel(f), "Size_MB": round(st.st_size / 1e6, 3), "Modified": fmt_time(st.st_mtime)})
        except Exception:
            pass
    inv = pd.DataFrame(inv)
    s.save(inv, "data_inventory")
    s.p(f"Data inventory: {len(inv)} files under data_raw/ and data_processed*/ (see CSV).")

    keys = ["tcga_rna", "tcga_clinical", "tcga_mirna", "xena_hiseq", "xena_gistic", "xena_meth", "meth",
            "meth_annot", "cptac_rna", "cptac_prot", "cptac_clin", "mirtarbase", "hallmark"]
    fi = pd.DataFrame([{"Key": k, **file_info(ctx.path(k, {"cptac_rna": "cptac_expression",
                                                             "cptac_prot": "cptac_proteomics",
                                                             "cptac_clin": "cptac_clinical",
                                                             "tcga_clinical": "tcga_clinical"}.get(k)),
                                              ctx.args.hash)} for k in keys])
    fi["Path"] = fi["Path"].map(ctx.rel)
    s.save(fi, "key_files")
    s.h("Key input files")
    s.table(fi, 20)

    # 2. URLs and download commands in code and logs
    url_hits = pd.concat([ctx.search([r"https?://[^\s'\"<>)]+"], "code"),
                          ctx.search([r"https?://[^\s'\"<>)]+"], "logs")], ignore_index=True)
    if len(url_hits):
        url_hits["URL"] = url_hits["Text"].str.extract(r"(https?://[^\s'\"<>)]+)")[0]
        url_hits["Domain"] = url_hits["URL"].map(lambda u: urllib.parse.urlparse(str(u)).netloc)
    s.save(url_hits, "urls_in_code_and_logs")
    dl = ctx.search([r"\bwget\b", r"\bcurl\b", r"urlretrieve", r"requests\.get", r"download_if_missing",
                     r"gdc-client", r"\bimport cptac\b", r"cptac\.(?:Hnscc|download|get_)", r"UCSCXenaTools",
                     r"xenaPython", r"TCGAbiolinks", r"GDCquery", r"GDCdownload", r"getGEO"])
    s.save(dl, "download_calls")
    s.h("Data domains referenced in code and logs")
    if len(url_hits):
        s.table(url_hits.groupby("Domain").agg(N=("File", "size"), Files=("File", lambda x: "; ".join(sorted(set(x))[:4])))
                .reset_index().sort_values("N", ascending=False), 25)
    else:
        s.p("No URLs found in project code or logs.")
    if len(dl):
        s.h("Download calls (first 15; all in the CSV)")
        s.table(dedupe_hits(dl)[["File", "Line", "Text"]], 15)

    if ctx.args.shell_history:
        hist = []
        for hp in (Path.home() / ".bash_history", Path.home() / ".zsh_history"):
            if hp.exists():
                for i, line in enumerate(hp.read_text(errors="ignore").splitlines(), 1):
                    if re.search(r"(?i)\b(wget|curl|gdc-client|aws s3|rsync|scp)\b.*(xena|gdc|cptac|pdc|mirbase|"
                                 r"mirtarbase|geo|ncbi|linkedomics|broad|msigdb)", line):
                        hist.append({"File": str(hp), "Line": i, "Command": line[:400]})
        hd = pd.DataFrame(hist, columns=["File", "Line", "Command"])
        s.save(hd, "shell_history_downloads")
        s.h("Download commands in shell history")
        s.table(hd, 40)

    answered = {}
    # 3. miRNA
    s.h("TCGA miRNA matrix")
    mp = ctx.path("tcga_mirna")
    if mp.exists():
        mi = read_table(mp)
        idt_rows, idt_cols = id_types(mi.index), id_types(mi.columns)
        if idt_cols["MIMAT accession"] + idt_cols["miRNA name (hsa-)"] > idt_rows["MIMAT accession"] + idt_rows["miRNA name (hsa-)"]:
            mi = mi.T
            idt_rows = id_types(mi.index)
        ch = characterize(mi)
        units = guess_units("mirna", ch)
        s.kv({"File": ctx.rel(mp), "Features x samples": f"{ch['rows']} x {ch['cols']}",
              "Feature IDs": json.dumps(idt_rows), "Sample IDs": json.dumps(sample_id_summary(mi.columns)),
              "Value range": f"min {fnum(ch.get('min'))}, median {fnum(ch.get('median'))}, max {fnum(ch.get('max'))}; "
                             f"missing {ch.get('frac_missing')}; zeros {ch.get('frac_zero')}",
              "Units (inferred)": units})
        wl = writer_lines(ctx, mp.name)
        if len(wl):
            s.p("Code lines that mention this file (W = writes):")
            s.table(wl.assign(W=wl["Writes"].map({True: "W", False: ""}))[["File", "Line", "W", "Text"]], 20)
            for _, r in wl[wl["Writes"]].head(3).iterrows():
                s.code_block(ctx.excerpt(r["File"], [int(r["Line"])], context=12, max_out=40), "python")
        raw_c = [f for f in all_data_files(ctx) if re.search(r"(?i)mirna|mirn|isoform", f.name)
                 and "mirna_targets" not in str(f) and f.resolve() != mp.resolve()
                 and f.stat().st_size < 1.5e9 and not f.name.endswith((".fa", ".fa.gz"))][:4]
        comp_rows = []
        for f in raw_c:
            try:
                raw = read_table(f)
                if id_types(raw.columns)["MIMAT accession"] > id_types(raw.index)["MIMAT accession"]:
                    raw = raw.T
                raw = raw.apply(pd.to_numeric, errors="coerce")
                comp_rows.append({"Raw_candidate": ctx.rel(f), **compare_values(mi, raw, rng)})
            except Exception as e:
                comp_rows.append({"Raw_candidate": ctx.rel(f), "relation": f"could not read: {e}"})
        if comp_rows:
            cr = pd.DataFrame(comp_rows)
            s.save(cr, "mirna_processed_vs_raw")
            s.p("Processed miRNA matrix compared with miRNA files in data_raw:")
            s.table(cr, 10)
            exact = cr[cr["relation"].astype(str).str.startswith(("identical", "processed", "raw ="))]
            if len(exact):
                answered["mirna"] = True
                s.find(f"miRNA: {ch['rows']} features x {ch['cols']} samples; {units}; values match "
                       f"{exact.iloc[0]['Raw_candidate']} ({exact.iloc[0]['relation']})")
        if "mirna" not in answered:
            s.find(f"miRNA: {ch['rows']} features x {ch['cols']} samples; IDs "
                   f"{max(idt_rows, key=idt_rows.get)}; {units}; raw source file not identified")
            answered["mirna"] = bool(len(wl) and wl["Writes"].any())
    else:
        s.p(f"Not found: {ctx.rel(mp)}")

    # 4. Methylation
    s.h("TCGA methylation (450K)")
    pm, px = ctx.path("meth"), ctx.path("xena_meth")
    for label, path in (("Processed", pm), ("Xena", px)):
        if path.exists():
            try:
                hd = head_lines(path, 2, 400)
                s.p(f"{label}: `{ctx.rel(path)}`, first line: `{hd[0][:200]}`")
            except Exception as e:
                s.p(f"{label}: cannot read header ({e})")
    if pm.exists():
        sub = read_rows_subset(pm, max_rows=20000)
        if id_types(sub.columns)["450K/EPIC probe"] > 0.5:
            s.p("The processed methylation file has probes in columns (samples in rows); the comparison below "
                "assumes probes in rows and may not apply.")
        ch = characterize(sub)
        s.kv({"Processed file rows read": f"{sub.shape[0]} (first rows only) x {sub.shape[1]} samples",
              "Probe IDs": json.dumps(id_types(sub.index)), "Sample IDs": json.dumps(sample_id_summary(sub.columns)),
              "Value range": f"min {fnum(ch.get('min'))}, median {fnum(ch.get('median'))}, max {fnum(ch.get('max'))}; "
                             f"missing {ch.get('frac_missing')}",
              "Units (inferred)": guess_units("methylation", ch)})
        if px.exists() and not ctx.args.quick:
            pool = sub.index.to_numpy()
            wanted = set(rng.choice(pool, size=min(2000, len(pool)), replace=False)) if len(pool) else set()
            ctx.log(f"   streaming {ctx.rel(px)} for {len(wanted)} probes (can take a few minutes)")
            xs = read_rows_subset(px, wanted=wanted, max_lines=ctx.args.max_meth_lines)
            cmp_ = compare_values(sub.loc[sub.index.intersection(xs.index)], xs, rng)
            s.p("Processed matrix vs Xena 450K matrix (random probes):")
            s.kv(cmp_)
            if str(cmp_.get("relation", "")).startswith("identical"):
                answered["meth"] = True
                s.find(f"Methylation: processed methylation.csv values are identical to the Xena 450K matrix "
                       f"({cmp_['common_features']} probes x {cmp_['common_samples']} samples checked); "
                       f"{guess_units('methylation', ch)}")
            else:
                s.find(f"Methylation: processed file vs Xena 450K: {cmp_.get('relation')}; {guess_units('methylation', ch)}")
        wl = writer_lines(ctx, pm.name)
        if len(wl):
            s.p("Code lines that mention methylation.csv:")
            s.table(wl[["File", "Line", "Text"]], 15)
    an = ctx.path("meth_annot")
    if an.exists():
        s.p(f"450K annotation `{ctx.rel(an)}` header: `{head_lines(an, 1, 400)[0]}`")
        wl = writer_lines(ctx, an.name)
        if len(wl):
            s.table(wl[["File", "Line", "Text"]], 10)

    # 5. CPTAC
    s.h("CPTAC-HNSCC files")
    cdir_files = [f for f in all_data_files(ctx) if re.search(r"(?i)cptac", str(f))]
    if cdir_files:
        s.table(pd.DataFrame([{"Path": ctx.rel(f), "Size_MB": round(f.stat().st_size / 1e6, 3),
                               "Modified": fmt_time(f.stat().st_mtime)} for f in cdir_files[:60]]), 60)
        for f in cdir_files:
            if f.suffix.lower() in {".txt", ".md", ".json", ".yaml", ".yml"} and f.stat().st_size < 200000:
                s.p(f"`{ctx.rel(f)}` (first lines):")
                s.code_block("\n".join(head_lines(f, 25, 200)))
    for key, cfgk, kind in (("cptac_rna", "cptac_expression", "rna"), ("cptac_prot", "cptac_proteomics", "protein")):
        p = ctx.path(key, cfgk)
        if not p.exists():
            s.p(f"Not found: {ctx.rel(p)}")
            continue
        d = read_table(p)
        ch = characterize(d)
        s.kv({f"{key}": ctx.rel(p), "Rows x columns": f"{ch['rows']} x {ch['cols']}",
              "Row IDs": json.dumps(id_types(d.index)), "Column IDs": json.dumps(sample_id_summary(d.columns)),
              "Value range": f"min {fnum(ch.get('min'))}, median {fnum(ch.get('median'))}, max {fnum(ch.get('max'))}; "
                             f"per-sample median (median) {fnum(ch.get('column_median_median'))}; missing {ch.get('frac_missing')}",
              "Units (inferred)": guess_units(kind, ch)})
        s.find(f"CPTAC {kind}: {ch['rows']} x {ch['cols']}; {guess_units(kind, ch)}")
        wl = writer_lines(ctx, p.name)
        if len(wl):
            s.table(wl.assign(W=wl["Writes"].map({True: "W", False: ""}))[["File", "Line", "W", "Text"]], 15)
            for _, r in wl[wl["Writes"]].head(2).iterrows():
                s.code_block(ctx.excerpt(r["File"], [int(r["Line"])], context=15, max_out=45), "python")
                answered["cptac"] = True
    cp = ctx.path("cptac_clin", "cptac_clinical")
    if cp.exists():
        cl = pd.read_csv(cp, low_memory=False)
        s.p(f"CPTAC clinical columns ({cl.shape[1]}): " + ", ".join(map(str, cl.columns[:60])))
        for c in cl.columns:
            if re.search(r"(?i)type_of_analyzed|sample_type|tissue_type|tumor_site|release|version|data_freeze", str(c)):
                vc = cl[c].astype(str).value_counts().head(10)
                s.p(f"`{c}`: " + "; ".join(f"{k} = {v}" for k, v in vc.items()))
    cptac_pkg = ""
    try:
        cptac_pkg = im.version("cptac")
    except Exception:
        pass
    if cptac_pkg:
        s.li(f"Python package `cptac` {cptac_pkg} is installed in this environment.")
    present = [p.exists() for p in (mp, pm, ctx.path("cptac_rna", "cptac_expression"), ctx.path("cptac_prot", "cptac_proteomics"))]
    if not any(present):
        s.find("None of the miRNA, methylation or CPTAC files were found at the expected paths (see Key input files).")
        s.status = "NOT_FOUND"
        return
    s.status = "FOUND" if (answered.get("mirna") and answered.get("meth") and answered.get("cptac")) else "PARTIAL"


# =============================================================================
# C. Signature and pEMT provenance, gene-set overlaps
# =============================================================================

def read_gmt(path):
    sets = {}
    with open_text(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                sets[parts[0]] = [g.upper() for g in parts[2:] if g]
    return sets


@section("C", "Signature and pEMT provenance; gene-set overlaps",
         "Signatures: rationale and references for the 20+20 genes; pEMT: criterion for the 15 genes")
def sec_C(ctx, s):
    sig = get_signatures(ctx)
    rows = []
    for key in ("angio", "emt", "pemt"):
        p = ctx.path(key, {"angio": "angio_signature", "emt": "emt_signature"}.get(key))
        gl = ctx.git.log_file(p) if p.exists() else []
        rows.append({"List": key, "File": sig[key + "_src"], "N_genes": len(sig[key]),
                     "Modified": fmt_time(p.stat().st_mtime) if p.exists() else "",
                     "First_commit": f"{gl[-1][0]} {gl[-1][1]} {gl[-1][3]}" if gl else "",
                     "Genes": ", ".join(sig[key])})
    sd = pd.DataFrame(rows)
    s.save(sd, "signature_files")
    s.h("Signature files")
    s.table(sd, 5)
    if all(sig[k + "_src"].startswith("built-in") for k in ("angio", "emt", "pemt")):
        s.find("Signature files not found at config/paper1/ (or the config paths); built-in lists used for overlaps.")

    # Hard-coded lists in paper1_master.py (parsed, not executed)
    pm = ctx.path("paper1_master")
    env = ast_assignments(pm) if pm.exists() else {}
    for name, key in (("ANGIO_GENES", "angio"), ("EMT_GENES", "emt")):
        if name in env:
            same = set(map(str.upper, env[name])) == set(sig[key])
            s.li(f"`{name}` in {ctx.rel(pm)} ({len(env[name])} genes) is {'identical to' if same else 'DIFFERENT from'} "
                 f"the {key} signature file.")
    if pm.exists():
        txt = ctx.text(pm).splitlines()
        ln = next((i for i, l in enumerate(txt, 1) if l.strip().startswith("ANGIO_GENES")), None)
        if ln:
            s.p("Lines above the signature definitions in paper1_master.py (comments may carry the rationale):")
            s.code_block(ctx.excerpt(ctx.rel(pm), [ln], context=14, max_out=40), "python")
        fc = ctx.git.first_commit_with("ANGIO_GENES", ctx.rel(pm))
        if fc:
            s.li(f"First commit containing `ANGIO_GENES` in paper1_master.py: {fc[0]} {fc[1]} \"{fc[2]}\"")

    # Text that might hold the rationale
    docs = ctx.search([r"(?i)(angiogenesis|emt|p-?emt)[^\n]{0,60}(signature|gene set|genes)[^\n]{0,80}"
                       r"(curated|literature|selected|based on|derived|PMID|doi|reference|adapted)",
                       r"(?i)puram\s+et\s+al|puram\s*\(?2017|p-?emt\s+program"], "code")
    docs = pd.concat([docs, ctx.search([r"(?i)(angiogenesis|emt|p-?emt)[^\n]{0,60}(signature|genes)[^\n]{0,80}"
                                        r"(curated|literature|selected|based on|PMID|doi)"], "docs")], ignore_index=True)
    s.save(docs, "rationale_text_hits")
    s.h("Comments or notes describing how the lists were chosen (unique lines)")
    s.table(dedupe_hits(docs)[["File", "Line", "N_files", "Text"]] if len(docs) else docs, 25)

    # Hallmark and any other GMT in the project
    gmts = [f for f in all_data_files(ctx) if f.name.lower().endswith((".gmt", ".gmt.gz"))]
    hall = ctx.path("hallmark", "msigdb_hallmark_gmt")
    if hall.exists() and hall not in gmts:
        gmts.append(hall)
    best = []
    member = {g: [] for g in sig["angio"] + sig["emt"] + sig["pemt"]}
    for gp in gmts[:30]:
        try:
            sets = read_gmt(gp)
        except Exception:
            continue
        for name, genes in sets.items():
            gs = set(genes)
            for key in ("angio", "emt", "pemt"):
                ov = gs & set(sig[key])
                if len(ov) >= 3:
                    best.append({"GMT": gp.name, "Set": name, "Set_size": len(gs), "List": key, "Overlap": len(ov),
                                 "Of_list": len(sig[key]), "Jaccard": round(len(ov) / len(gs | set(sig[key])), 3),
                                 "Genes": ", ".join(sorted(ov))})
            if name.startswith("HALLMARK_"):
                for g in member:
                    if g in gs:
                        member[g].append(name.replace("HALLMARK_", ""))
    if best:
        bd = pd.DataFrame(best).sort_values(["List", "Overlap", "Jaccard"], ascending=[True, False, False])
        s.save(bd, "geneset_overlap_with_signatures")
        s.h("Gene sets in the project's GMT files that overlap each list most")
        s.table(bd.groupby("List").head(8), 30)
        for key in ("angio", "emt", "pemt"):
            top = bd[bd["List"] == key].head(1)
            if len(top):
                t = top.iloc[0]
                s.find(f"{key}: best-overlapping set {t['Set']} ({t['Overlap']}/{t['Of_list']} genes, Jaccard {t['Jaccard']})")
    hm = pd.DataFrame([{"Gene": g, "In_list": ",".join(k for k in ("angio", "emt", "pemt") if g in sig[k]),
                        "Hallmark_sets": "; ".join(v)} for g, v in member.items()])
    s.save(hm, "signature_genes_hallmark_membership")
    s.h("Hallmark membership of each signature gene")
    s.table(hm, 60)

    # pEMT provenance
    s.h("pEMT list provenance")
    ph = ctx.search([re.escape(Path(sig["pemt_src"]).name) if sig["pemt_src"].endswith(".txt") else r"puram_pemt",
                     r"(?i)SERPINE1[^\n]{0,80}TGFBI|TGFBI[^\n]{0,80}SERPINE1"])
    s.table(ph[["File", "Line", "Text"]] if len(ph) else ph, 20)
    for f in sorted(set(ph["File"]))[:3] if len(ph) else []:
        lines = ph.loc[ph["File"] == f, "Line"].astype(int).tolist()[:2]
        s.code_block(ctx.excerpt(f, lines, context=10, max_out=40), "python")
    ref = ctx.args.puram_pemt_reference
    if ref and Path(ref).exists():
        refg = read_gene_list(ref)
        pos = {g: (refg.index(g) + 1 if g in refg else None) for g in sig["pemt"]}
        first = refg[:len(sig["pemt"])]
        same_top = set(first) == set(sig["pemt"])
        s.p(f"Reference list `{ref}` ({len(refg)} genes). Positions of the 15 genes: " +
            ", ".join(f"{g}:{v}" for g, v in pos.items()))
        s.find(f"pEMT: the 15 genes {'ARE' if same_top else 'are NOT'} the first {len(sig['pemt'])} genes of the "
               f"reference list; positions: " + ", ".join(f"{g} {v}" for g, v in pos.items()))
    else:
        s.p("To test whether the 15 genes are the top of the published Puram et al. (2017) p-EMT program, save that "
            "program's gene list (in the paper's order) as a text file and rerun with --puram-pemt-reference FILE.")

    # Overlaps used in Fig. 2C / Fig. 3A
    s.h("Overlap of signature genes with the gene sets used in Fig. 2C and Fig. 3A")
    ov_rows = []
    for key in ("paper1_master", "tme_script"):
        p = ctx.path(key)
        if not p.exists():
            continue
        for name, genes in gene_like_sets(ast_assignments(p)).items():
            if name in ("ANGIO_GENES", "EMT_GENES") or name.endswith("[Angiogenesis]") or name.endswith("[EMT]"):
                continue
            gs = list(dict.fromkeys(genes))
            ov_rows.append({"Script": p.name, "Set": name, "N": len(gs),
                            "Angio_overlap": ", ".join(g for g in gs if g in sig["angio"]),
                            "EMT_overlap": ", ".join(g for g in gs if g in sig["emt"]),
                            "N_signature_genes": sum(g in sig["angio"] or g in sig["emt"] for g in gs)})
    ov = pd.DataFrame(ov_rows)
    if len(ov):
        s.save(ov, "fig2c_fig3a_set_overlaps")
        s.table(ov, 20)
        s.find("Signature genes inside the Fig. 2C/3A sets: " +
               "; ".join(f"{r.Set} {r.N_signature_genes}/{r.N}" for r in ov.itertuples() if r.N_signature_genes))
    s.status = "PARTIAL"


# =============================================================================
# D. miRBase release
# =============================================================================

def parse_mature_fasta(path):
    recs = []
    with open_text(path) as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            h = line[1:].strip()
            parts = h.split()
            m = re.search(r"\b(MIMAT\d+)\b", h, re.I)
            if parts and m:
                recs.append((m.group(1).upper(), parts[0]))
    df = pd.DataFrame(recs, columns=["MIMAT", "Mature_miRNA"]).drop_duplicates()
    return df[df["Mature_miRNA"].str.lower().str.startswith("hsa-")]


def load_mapping_csv(path):
    df = pd.read_csv(path)
    if not {"MIMAT", "Mature_miRNA"} <= set(df.columns):
        mcol = next((c for c in df.columns if df[c].astype(str).str.match(r"^MIMAT\d+").mean() > 0.5), None)
        ncol = next((c for c in df.columns if df[c].astype(str).str.lower().str.startswith("hsa-").mean() > 0.5), None)
        if not (mcol and ncol):
            raise ValueError(f"cannot find MIMAT / name columns in {path}")
        df = df.rename(columns={mcol: "MIMAT", ncol: "Mature_miRNA"})
    out = df[["MIMAT", "Mature_miRNA"]].copy()
    out["MIMAT"] = out["MIMAT"].astype(str).str.upper().str.strip()
    out["Mature_miRNA"] = out["Mature_miRNA"].astype(str).str.strip()
    return out[out["MIMAT"].str.match(r"^MIMAT\d+$", na=False) &
               out["Mature_miRNA"].str.lower().str.startswith("hsa-", na=False)].drop_duplicates()


@section("D", "miRBase release", "miRBase release: the code uses a release 22 mapping file and a 'release 23' FASTA")
def sec_D(ctx, s):
    v22, fa, used = ctx.path("mimat_v22"), ctx.path("mirbase_fa"), ctx.path("mimat_used")
    fi = pd.DataFrame([{"Role": r, **file_info(p)} for r, p in (("v22 mapping CSV", v22), ("mature FASTA", fa),
                                                               ("mapping written by the run", used))])
    fi["Path"] = fi["Path"].map(ctx.rel)
    s.table(fi, 5)
    if not (v22.exists() or fa.exists() or used.exists()):
        s.find("None of the miRBase mapping files were found at the expected paths.")
        s.status = "NOT_FOUND"
        return
    rule = "v22 CSV" if v22.exists() and v22.stat().st_size > 100 else \
        ("FASTA" if fa.exists() and fa.stat().st_size > 1000 else "none")
    s.li(f"mirna_target_integration_v4.py uses the v22 CSV when it exists (>100 bytes), otherwise the FASTA. "
         f"On disk now, that rule picks: **{rule}**.")
    maps = {}
    if v22.exists():
        maps["v22"] = load_mapping_csv(v22)
    if fa.exists():
        maps["fasta"] = parse_mature_fasta(fa)
        hd = [l for l in head_lines(fa, 40, 200) if l.startswith(">")][:3]
        s.p("First FASTA headers (miRBase FASTA headers carry no release number):")
        s.code_block("\n".join(hd))
    if used.exists():
        maps["used"] = load_mapping_csv(used)
    pairs = {k: set(zip(v["MIMAT"], v["Mature_miRNA"])) for k, v in maps.items()}
    if "used" in pairs:
        for k in ("v22", "fasta"):
            if k in pairs:
                same = pairs["used"] == pairs[k]
                s.li(f"Mapping written by the run vs {k}: {'IDENTICAL' if same else 'different'} "
                     f"({len(pairs['used'])} vs {len(pairs[k])} pairs; shared {len(pairs['used'] & pairs[k])})")
                if same:
                    s.find(f"The run used the {('miRBaseConverter v22 CSV' if k == 'v22' else 'mature FASTA')} "
                           f"({ctx.rel(v22 if k == 'v22' else fa)}).")
    # high-confidence miRNAs: names under both sources
    hc_ids = []
    for cand in (ctx.path("hc_named"), ctx.project / "tables/paper1_nature/mirna_high_confidence.csv",
                 ctx.project / "tables/paper1_nature/mirna_interface_high_confidence.csv"):
        if cand.exists():
            d = pd.read_csv(cand)
            col = next((c for c in d.columns if d[c].astype(str).str.match(r"^MIMAT\d+").mean() > 0.5), None)
            if col:
                hc_ids = d[col].astype(str).str.upper().unique().tolist()
                s.li(f"High-confidence miRNAs: {len(hc_ids)} MIMAT IDs from {ctx.rel(cand)}")
                break
    if hc_ids and "v22" in maps and "fasta" in maps:
        a = maps["v22"].drop_duplicates("MIMAT").set_index("MIMAT")["Mature_miRNA"]
        b = maps["fasta"].drop_duplicates("MIMAT").set_index("MIMAT")["Mature_miRNA"]
        cmp_ = pd.DataFrame({"MIMAT": hc_ids})
        cmp_["Name_v22"] = cmp_["MIMAT"].map(a)
        cmp_["Name_FASTA"] = cmp_["MIMAT"].map(b)
        cmp_["Status"] = np.where(cmp_["Name_v22"].isna() & cmp_["Name_FASTA"].isna(), "missing in both",
                         np.where(cmp_["Name_v22"].isna(), "only FASTA",
                         np.where(cmp_["Name_FASTA"].isna(), "only v22",
                         np.where(cmp_["Name_v22"] == cmp_["Name_FASTA"], "same name", "DIFFERENT name"))))
        s.save(cmp_, "high_confidence_names_v22_vs_fasta")
        vc = cmp_["Status"].value_counts()
        s.find("High-confidence miRNA names, v22 vs FASTA: " + ", ".join(f"{k} {v}" for k, v in vc.items()))
        s.table(cmp_[cmp_["Status"] != "same name"], 20)
    # R script that made the v22 file
    rs = ctx.search([r"make_mimat_mapping", r"miRBaseConverter", r"miRNA_AccessionToName", r"mirbase\.org"])
    s.h("Code that created or names the mapping")
    s.table(rs[["File", "Line", "Text"]] if len(rs) else rs, 20)
    for f in sorted(set(rs["File"]))[:2] if len(rs) else []:
        if f.lower().endswith(".r"):
            s.code_block(ctx.text(ctx.project / f)[:4000], "r")
    out, err = r_query(ctx, R_FIXED)
    if out:
        for line in out.splitlines():
            fld = line.split("\t")
            if fld[0] == "PKG" and len(fld) > 2 and fld[1] == "miRBaseConverter":
                s.find(f"miRBaseConverter installed: {fld[2]}")
    for f in ctx.path("mimat_v22").parent.glob("*") if ctx.path("mimat_v22").parent.exists() else []:
        if re.search(r"(?i)readme|\.dat|release|version", f.name) and f.stat().st_size < 5e7:
            rel = [l for l in head_lines(f, 200, 200) if re.search(r"(?i)release|version", l)][:5]
            if rel:
                s.p(f"`{ctx.rel(f)}`: " + " / ".join(rel))
    if fa.exists():
        s.li(f"FASTA last modified {fmt_time(fa.stat().st_mtime)}; the code downloads it from miRBase 'CURRENT', "
             "so its release is whatever was current on that date (the file name says 23).")
    s.status = "FOUND" if any("The run used" in f for f in s.findings) else "PARTIAL"


# =============================================================================
# E. KEGG panels (Fig. 13B / 13C)
# =============================================================================

def kegg_columns(df):
    term = detect_col(df, exact=("Term", "Pathway", "pathway", "term", "Name", "Description", "KEGG_pathway"))
    if term is None:
        term = next((c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])), df.columns[0])
    fdr = detect_col(df, exact=("FDR", "fdr", "Adjusted P-value", "Adjusted_P", "padj", "q_value", "qvalue",
                                "FDR_BH", "BH_FDR", "adj_p"), contains=("fdr", "adjusted", "adj", "q_val"), numeric=True)
    pv = detect_col(df, exact=("P", "p", "pvalue", "P-value", "p_value", "P_value", "pval", "Pvalue"),
                    contains=("p-value", "pvalue", "p_value"), numeric=True)
    if pv == fdr:
        pv = None
    odds = detect_col(df, exact=("Odds Ratio", "odds_ratio", "OR"), contains=("odds",), numeric=True)
    ov = detect_col(df, exact=("Overlap_n", "Overlap_count", "k", "Hits", "N_overlap", "overlap_size"),
                    contains=("overlap_n", "n_overlap", "hits"), numeric=True)
    comb = detect_col(df, exact=("Combined Score",), contains=("combined",), numeric=True)
    return term, fdr, pv, odds, ov, comb


@section("E", "KEGG panels: rule behind the pathways shown",
         "Fig. 13B: criterion used to choose the 10 pathways shown (and Fig. 13C)")
def sec_E(ctx, s):
    kdir = ctx.path("kegg_dir")
    tables = [ctx.path("kegg_bridge")] + (sorted(kdir.glob("*.csv")) if kdir.exists() else [])
    tables = list(dict.fromkeys(t for t in tables if t.exists()))
    if not tables:
        s.find(f"No KEGG enrichment tables found in {ctx.rel(kdir)}")
        s.status = "NOT_FOUND"
        return
    # Displayed pathway lists: curated summary + CSVs next to the KEGG panels
    shown = OrderedDict()
    cands = [ctx.path("kegg_curated_summary")]
    for root in (ctx.project / "github_release", ctx.project / "figures"):
        cands += [f for f in walk_files(root, {".csv"}, {"__pycache__"}, max_files=20000)
                  if re.search(r"(?i)kegg", str(f))]
    for f in dict.fromkeys(c for c in cands if c.exists()):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        tcol = detect_col(d, exact=("Term", "Pathway", "pathway", "term", "Description", "Label", "Name"),
                          contains=("term", "pathway"))
        if tcol is None or len(d) > 60:
            continue
        panel = detect_col(d, exact=("Panel", "panel", "Gene_set", "Set", "Input", "List", "Analysis"))
        if panel:
            for pv_, grp in d.groupby(panel):
                shown[f"{ctx.rel(f)} [{panel}={pv_}]"] = grp[tcol].astype(str).tolist()
        else:
            shown[ctx.rel(f)] = d[tcol].astype(str).tolist()
    rows, crit_rows = [], []
    for t in tables:
        d = pd.read_csv(t)
        term, fdr, pv, odds, ov, comb = kegg_columns(d)
        if fdr is None:
            continue
        d = d.copy()
        d["_norm"] = d[term].map(norm_term)
        tested = d[pd.to_numeric(d[fdr], errors="coerce").notna()].copy()
        tested["_fdr"] = pd.to_numeric(tested[fdr], errors="coerce")
        n_sig = int((tested["_fdr"] < 0.05).sum())
        rows.append({"Table": ctx.rel(t), "Term_col": term, "FDR_col": fdr, "Tested": len(tested), "FDR<0.05": n_sig})
        orders = OrderedDict()
        orders["FDR (ascending)"] = tested.sort_values(["_fdr"] + ([pv] if pv else []), kind="mergesort")["_norm"].tolist()
        if pv:
            orders["P (ascending)"] = tested.sort_values(pv, kind="mergesort")["_norm"].tolist()
        if odds:
            orders["Odds ratio (descending)"] = tested[tested["_fdr"] < 0.05].sort_values(odds, ascending=False)["_norm"].tolist()
        if ov:
            orders["Overlap (descending)"] = tested.sort_values([ov, "_fdr"], ascending=[False, True])["_norm"].tolist()
        if comb:
            orders["Combined score (descending)"] = tested.sort_values(comb, ascending=False)["_norm"].tolist()
        fdr_rank = {n: i + 1 for i, n in enumerate(orders["FDR (ascending)"])}

        def kind_of(text):
            base = str(text).split(" [")[0].rsplit("/", 1)[-1] + " " + "".join(str(text).split(" [")[1:])
            low = base.lower()
            return "final" if re.search(r"146|final", low) else ("bridge" if "bridge" in low else None)

        for label, terms in shown.items():
            if kind_of(label) and kind_of(t.name) and kind_of(label) != kind_of(t.name):
                continue
            nterms = [norm_term(x) for x in terms]
            matched = [x for x in nterms if x in fdr_rank]
            if len(matched) < max(3, 0.6 * len(nterms)):
                continue
            k = len(nterms)
            rule = [name for name, order in orders.items() if set(order[:k]) == set(nterms)]
            crit_rows.append({"Enrichment_table": ctx.rel(t), "Displayed_list": label, "N_shown": k,
                              "Rule_reproducing_list": "; ".join(rule) or "none of the tested orderings",
                              "FDR_ranks_of_shown": ", ".join(str(fdr_rank.get(x, "NA")) for x in nterms),
                              "All_shown_FDR<0.05": all(fdr_rank.get(x, 10 ** 6) <= n_sig for x in nterms)})
        top = tested.sort_values("_fdr").head(15)[[term, fdr] + ([pv] if pv else [])]
        s.h(f"Top 15 by FDR in {ctx.rel(t)}")
        s.table(top, 15)
    td = pd.DataFrame(rows)
    s.save(td, "kegg_tables")
    s.h("Enrichment tables")
    s.table(td, 10)
    for _, r in td.iterrows():
        lab = "bridge" if "bridge" in r["Table"].lower() else ("final" if re.search(r"146|final", r["Table"], re.I) else "")
        if lab:
            exp = (EXPECTED["kegg_bridge_tested"], EXPECTED["kegg_bridge_sig"]) if lab == "bridge" else \
                (EXPECTED["kegg_final_tested"], EXPECTED["kegg_final_sig"])
            s.find(f"{r['Table']}: {r['Tested']} pathways tested, {r['FDR<0.05']} at FDR<0.05 "
                   f"(manuscript {exp[0]}/{exp[1]})")
    if crit_rows:
        cd = pd.DataFrame(crit_rows)
        s.save(cd, "displayed_pathways_rule")
        s.h("Which ordering reproduces each displayed pathway list")
        s.table(cd, 20)
        for r in cd.itertuples():
            s.find(f"{r.Displayed_list} vs {Path(r.Enrichment_table).name}: {r.N_shown} shown; rule: "
                   f"{r.Rule_reproducing_list}; FDR ranks {r.FDR_ranks_of_shown}")
    else:
        s.p("No CSV listing the displayed pathways was found next to the KEGG panels; see the plotting code below.")
    code = ctx.search([r"KEGG_A_bridge_pathways", r"KEGG_B_final146", r"replot_kegg_curated", r"KEGG_curated",
                       r"build_kegg_enrichment", r"(?i)curated[_ ]?(kegg|pathways|terms)"])
    s.save(code, "kegg_panel_code_hits")
    s.h("Plotting code for the KEGG panels")
    s.table(code[["File", "Line", "Text"]] if len(code) else code, 25)
    sel = re.compile(r"(?i)head\(|nsmallest|nlargest|\[:\s*\d+\]|iloc\[\s*:\s*\d+|top_?n|TOP_?N|curated|CURATED|"
                     r"keep\s*=|selected|SELECT|sort_values|FDR\s*<")
    for f in sorted(set(code["File"]))[:8] if len(code) else []:
        if not f.endswith(".py") or "kegg" not in Path(f).name.lower():
            continue
        lines = [i for i, l in enumerate(ctx.text(ctx.project / f).splitlines(), 1) if sel.search(l)]
        if lines:
            s.p(f"Selection-related lines in `{f}`:")
            s.code_block(ctx.excerpt(f, lines[:25], context=2, max_out=90), "python")
        lists = {k: v for k, v in ast_assignments(ctx.project / f).items()
                 if isinstance(v, list) and len(v) >= 3 and all(isinstance(x, str) for x in v)
                 and np.mean([len(x) > 8 and " " in x for x in v]) > 0.5}
        for k, v in lists.items():
            s.p(f"Hard-coded list `{k}` in `{f}` ({len(v)} items): " + "; ".join(v))
            s.find(f"Hard-coded pathway list `{k}` ({len(v)} items) in {f}")
    s.status = "FOUND" if crit_rows and any(r["Rule_reproducing_list"] != "none of the tested orderings"
                                            for r in crit_rows) else "PARTIAL"


# =============================================================================
# F. Random-signature null P value
# =============================================================================

@section("F", "Random-signature null: P-value formula", "Formula behind the random-null P value (Fig. 11)")
def sec_F(ctx, s):
    p = ctx.path("random_null")
    if not p.exists():
        s.find(f"Not found: {ctx.rel(p)}")
        s.status = "NOT_FOUND"
        return
    null = pd.read_csv(p)
    rcol = "rho" if "rho" in null.columns else detect_col(null, contains=("rho",), numeric=True)
    r = pd.to_numeric(null[rcol], errors="coerce").dropna()
    obs, src = np.nan, ""
    cp = ctx.path("coupling_hallmark")
    if cp.exists():
        c = pd.read_csv(cp)
        if "definition" in c.columns:
            row = c[c["definition"].astype(str) == "CustomA_CustomE"]
            if len(row):
                obs, src = float(row["rho"].iloc[0]), ctx.rel(cp)
    if not np.isfinite(obs):
        ps = ctx.path("program_scores")
        if ps.exists():
            d = pd.read_csv(ps, index_col=0)
            a = detect_col(d, exact=("Angiogenesis_score", "Angiogenesis"))
            e = detect_col(d, exact=("EMT_score", "EMT"))
            obs, _, _ = spear(d[a], d[e])
            src = ctx.rel(ps)
    N = len(r)
    k = int((r >= obs).sum())
    k_abs = int((r.abs() >= abs(obs)).sum())
    z = (obs - r.mean()) / r.std(ddof=1)
    res = OrderedDict([("Null draws N", N), ("Observed rho", f"{fnum(obs)} (from {src})"),
                       ("Null mean / SD", f"{fnum(r.mean())} / {fnum(r.std(ddof=1))}"),
                       ("Null 95th / 99th pct / max", f"{fnum(r.quantile(.95))} / {fnum(r.quantile(.99))} / {fnum(r.max())}"),
                       ("k = draws with rho >= observed", k), ("k (two-sided, |rho| >= |obs|)", k_abs),
                       ("P = (k+1)/(N+1)", fnum((k + 1) / (N + 1), 6)), ("P = k/N", fnum(k / N, 6)),
                       ("Normal approximation z, one-sided P", f"z = {fnum(z, 2)}, P = {fnum(stats.norm.sf(z), 3)}")])
    s.kv(res)
    s.find(f"{k} of {N} random pairs reached rho >= {fnum(obs)}; P = (k+1)/(N+1) = {fnum((k + 1) / (N + 1), 6)} "
           f"(k/N = {fnum(k / N, 6)}); null mean {fnum(r.mean())}, max {fnum(r.max())} "
           f"[manuscript: N {EXPECTED['null_n']}, mean {EXPECTED['null_mean']}, max {EXPECTED['null_max']}]")
    hits = ctx.search([r"random_signature_null", r"(?i)random[_ ]?null[^\n]{0,60}\bp\b"])
    s.save(hits, "code_using_random_null")
    s.h("Code that reads the random-null table (how the P value was printed)")
    s.table(hits[["File", "Line", "Text"]] if len(hits) else hits, 20)
    prx = re.compile(r"(\+\s*1\s*\)\s*/|/\s*\(\s*len\(|/\s*\(\s*n\w*\s*\+\s*1|mean\(\s*null|>=\s*obs|>=\s*custom|p_?emp|"
                     r"empirical|P\s*[<=]|p\s*=)", re.I)
    for f in sorted(set(hits["File"]))[:6] if len(hits) else []:
        lines = [i for i, l in enumerate(ctx.text(ctx.project / f).splitlines(), 1) if prx.search(l)]
        if lines:
            s.p(f"P-value lines in `{f}`:")
            s.code_block(ctx.excerpt(f, lines[:15], context=1, max_out=50), "python")
    s.status = "FOUND"


# =============================================================================
# G. Fig. 9D legacy vs frozen scorer
# =============================================================================

def coupling_variants(expr, angio, emt):
    rc = RankCache(expr)
    A, E = rc.score(angio), rc.score(emt)
    out = {"N": expr.shape[1], "Angio_found": len(rc.present(angio)), "EMT_found": len(rc.present(emt))}
    out["rho_frozen_rank"] = spear(A, E)[0]
    for name, fn in (("rho_mean_z", lambda g: expr.loc[g].sub(expr.loc[g].mean(axis=1), axis=0)
                      .div(expr.loc[g].std(axis=1, ddof=1), axis=0).mean(axis=0)),
                     ("rho_mean_expr", lambda g: expr.loc[g].mean(axis=0))):
        ga, ge = rc.present(angio), rc.present(emt)
        out[name] = spear(fn(ga), fn(ge))[0]
    return out


def locate_dataset(ctx, ds, legacy_literals):
    files = all_data_files(ctx)
    up = ds.upper()
    code = re.sub(r"^TCGA[_-]", "", up)
    hits = []
    for lit in legacy_literals:
        sub = re.sub(r"\{[^}]*\}", code, lit)
        name = Path(sub).name
        if code in name.upper():
            direct = ctx.remap(sub)
            if direct.exists() and direct.is_file():
                hits.append(direct)
            hits += [f for f in files if f.name == name]
    if up.startswith("GSE"):
        hits += [f for f in files if up in f.name.upper() and re.search(r"(?i)gene_expression|expr|processed", f.name)
                 and "series_matrix" not in f.name and f.suffix.lower() in {".csv", ".tsv", ".txt", ".gz"}]
    else:
        rx = re.compile(rf"(?<![A-Z]){re.escape(code)}(?![A-Z])")
        bad = re.compile(r"(?i)clinical|gistic|methyl|mirna|mutation|probemap|annot|cnv|survival|phenotype|percentile|exon|pancan")
        hits += [f for f in files if rx.search(f.name.upper()) and re.search(r"(?i)hiseq|rnaseq|rna_seq|expression|gene", f.name)
                 and not bad.search(f.name)]
    hits = list(dict.fromkeys(hits))
    hits.sort(key=lambda f: (0 if "HISEQV2" in f.name.upper() else 1, len(f.name)))
    return hits[0] if hits else None


@section("G", "Fig. 9D: legacy scoring and sample selection",
         "Fig. 9D: scoring implementation and sample selection (recompute with the frozen scorer on tumors)")
def sec_G(ctx, s):
    sig = get_signatures(ctx)
    angio, emt = sig["angio"], sig["emt"]
    lp = ctx.path("legacy_9d")
    legacy = pd.read_csv(lp) if lp.exists() else None
    if legacy is not None:
        s.h(f"Legacy table ({ctx.rel(lp)})")
        s.table(legacy, 20)
    # legacy script
    scripts = []
    sp = ctx.path("legacy_9d_script")
    if sp.exists():
        scripts.append(sp)
    hits = ctx.search([r"cross_cancer_cross_cohort_angio_emt", r"layer_20_cross_cancer"])
    for f in hits["File"].unique() if len(hits) else []:
        if re.search(r"to_csv|write", " ".join(hits.loc[hits["File"] == f, "Text"])) or "master_layers" in f:
            scripts.append(ctx.project / f)
    scripts = list(dict.fromkeys(scripts))
    literals = []
    for f in scripts[:4]:
        t = ctx.text(f)
        literals += re.findall(r"['\"]([^'\"\n]+\.(?:tsv|csv|txt|gz))['\"]", t)
        key = re.compile(r"(?i)def \w*score|zscore|z_score|ssgsea|gsva|singscore|\.rank\(|rank_score|mean\(|"
                         r"Angio_EMT_rho|Samples|-01|tumou?r|normal|sample_type|read_csv|HiSeq|GSE\d+|spearman")
        lines = [i for i, l in enumerate(t.splitlines(), 1) if key.search(l)]
        s.h(f"Scoring and sample-selection lines in `{ctx.rel(f)}`")
        s.code_block(ctx.excerpt(ctx.rel(f), lines[:60], context=1, max_out=140), "python")
    if not scripts:
        s.p("The legacy script was not found; only the recomputation below is available.")
    # recompute
    datasets = legacy["Dataset"].astype(str).tolist() if legacy is not None and "Dataset" in legacy.columns else \
        ["TCGA_OSCC", "GSE30784"]
    if ctx.args.quick:
        datasets = [d for d in datasets if d.upper() in {"TCGA_OSCC", "GSE30784"}]
    rows = []
    for ds in datasets:
        ctx.log(f"   Fig. 9D: {ds}")
        try:
            if ds.upper() == "TCGA_OSCC":
                p, rna, _ = get_tcga_p1(ctx)
                rows.append({"Dataset": ds, "Sample_set": "frozen cohort (all)", "File": ctx.rel(p),
                             **coupling_variants(rna, angio, emt)})
                continue
            if ds.upper() == "GSE30784":
                expr, classes, note = get_gse30784(ctx)
                if expr is not None:
                    rows.append({"Dataset": ds, "Sample_set": "all samples", "File": note,
                                 **coupling_variants(expr, angio, emt)})
                    if classes is not None:
                        for cls in ("OSCC", "Normal", "Dysplasia"):
                            cols = [c for c in expr.columns if classes.get(c) == cls]
                            if len(cols) >= 10:
                                rows.append({"Dataset": ds, "Sample_set": f"{cls} only", "File": note,
                                             **coupling_variants(expr[cols], angio, emt)})
                leg = locate_dataset(ctx, ds, literals)
                if leg is not None and "series_matrix" not in leg.name:
                    e2 = load_expression_generic(leg, angio + emt)
                    rows.append({"Dataset": ds, "Sample_set": "all samples (legacy processed file)", "File": ctx.rel(leg),
                                 **coupling_variants(e2, angio, emt)})
                    if classes is not None:
                        cols = [c for c in e2.columns if classes.get(c) == "OSCC"]
                        if len(cols) >= 10:
                            rows.append({"Dataset": ds, "Sample_set": "OSCC only (legacy processed file)",
                                         "File": ctx.rel(leg), **coupling_variants(e2[cols], angio, emt)})
                continue
            f = locate_dataset(ctx, ds, literals)
            if f is None:
                rows.append({"Dataset": ds, "Sample_set": "-", "File": "expression file not found"})
                continue
            expr = load_expression_generic(f, angio + emt)
            rows.append({"Dataset": ds, "Sample_set": "all samples", "File": ctx.rel(f), **coupling_variants(expr, angio, emt)})
            codes = pd.to_numeric(pd.Series({c: tcga_code(c) for c in expr.columns}, dtype=object), errors="coerce")
            if codes.notna().mean() > 0.8:
                for label, mask in (("tumor codes 01-09", codes.between(1, 9)), ("primary tumor 01", codes == 1),
                                    ("normal codes 10-19", codes.between(10, 19))):
                    cols = codes[mask.fillna(False)].index.tolist()
                    if len(cols) >= 10:
                        rows.append({"Dataset": ds, "Sample_set": label, "File": ctx.rel(f),
                                     **coupling_variants(expr[cols], angio, emt)})
            elif ds.upper().startswith("GSE"):
                sm = [x for x in all_data_files(ctx) if ds.upper() in x.name.upper() and "series_matrix" in x.name]
                if sm:
                    md = read_geo_series_meta(sm[0])
                    if len(md):
                        txt = md.drop(columns=["GSM"]).astype(str).agg(" | ".join, axis=1)
                        cls = pd.Series(txt.map(classify_tumor_normal).to_numpy(), index=md["GSM"])
                        for label in ("Tumor", "Normal"):
                            cols = [c for c in expr.columns if cls.get(c) == label]
                            if len(cols) >= 10:
                                rows.append({"Dataset": ds, "Sample_set": f"{label} only (series-matrix labels)",
                                             "File": ctx.rel(f), **coupling_variants(expr[cols], angio, emt)})
        except Exception as e:
            rows.append({"Dataset": ds, "Sample_set": "-", "File": f"ERROR: {e}"})
    rec = pd.DataFrame(rows)
    if legacy is not None and len(rec) and "Dataset" in legacy.columns:
        lmap = legacy.assign(Dataset=legacy["Dataset"].astype(str)).drop_duplicates("Dataset").set_index("Dataset")
        ncol = "Samples" if "Samples" in legacy.columns else detect_col(legacy, contains=("sample", "n"), numeric=True)
        rcol = "Angio_EMT_rho" if "Angio_EMT_rho" in legacy.columns else detect_col(legacy, contains=("rho",), numeric=True)
        rec["Legacy_N"] = rec["Dataset"].map(lmap[ncol]) if ncol else np.nan
        rec["Legacy_rho"] = rec["Dataset"].map(lmap[rcol]) if rcol else np.nan
    s.save(rec, "fig9d_recomputed")
    s.h("Recomputed coupling (frozen rank scorer vs two simple alternatives)")
    show = [c for c in ["Dataset", "Sample_set", "N", "Legacy_N", "Legacy_rho", "rho_frozen_rank", "rho_mean_z",
                        "rho_mean_expr", "Angio_found", "EMT_found"] if c in rec.columns]
    s.table(rec[show], 60)
    if "Legacy_rho" in rec.columns:
        best_rows = []
        for ds, g in rec.groupby("Dataset", sort=False):
            lr = g["Legacy_rho"].iloc[0]
            best = None
            for _, r in g.iterrows():
                for sc in ("rho_frozen_rank", "rho_mean_z", "rho_mean_expr"):
                    if sc in r and pd.notna(r.get(sc)) and pd.notna(lr):
                        dlt = abs(float(r[sc]) - float(lr))
                        if best is None or dlt < best[0]:
                            best = (dlt, sc, r["Sample_set"], r.get("N"), r.get("Legacy_N"))
            if best:
                best_rows.append({"Dataset": ds, "Legacy_rho": lr, "Closest_scorer": best[1], "Sample_set": best[2],
                                  "N": best[3], "Legacy_N": best[4], "Abs_diff": round(best[0], 4),
                                  "Reproduced(<0.005)": best[0] < 0.005})
        bd = pd.DataFrame(best_rows)
        s.save(bd, "fig9d_best_match")
        s.h("Closest reproduction of each legacy value")
        s.table(bd, 20)
        if len(bd):
            n_rep = int(bd["Reproduced(<0.005)"].sum())
            scorers = bd.loc[bd["Reproduced(<0.005)"], "Closest_scorer"].value_counts()
            s.find(f"{n_rep}/{len(bd)} legacy values reproduced within 0.005; scorer(s): "
                   + (", ".join(f"{k} ({v})" for k, v in scorers.items()) or "none"))
    for ds, label in (("TCGA_OSCC", "frozen cohort (all)"), ("GSE30784", "OSCC only")):
        g = rec[(rec["Dataset"] == ds) & (rec["Sample_set"] == label)] if len(rec) else rec
        if len(g):
            s.find(f"Frozen scorer, {ds} {label}: N = {int(g['N'].iloc[0])}, rho = {fnum(g['rho_frozen_rank'].iloc[0])}")
    computed = len(rec) and "rho_frozen_rank" in rec.columns and rec["rho_frozen_rank"].notna().any()
    if not computed:
        s.find("No dataset could be recomputed (expression files not found); see the File column for each dataset.")
    s.status = "FOUND" if computed and legacy is not None else ("PARTIAL" if computed else "NOT_FOUND")


# =============================================================================
# H. Focused candidates: OSMR / MICAL2 / LHFPL2
# =============================================================================

def cptac_tumor(ctx, angio, emt, genes_146, focused):
    rp, pp, cp = (ctx.path("cptac_rna", "cptac_expression"), ctx.path("cptac_prot", "cptac_proteomics"),
                  ctx.path("cptac_clin", "cptac_clinical"))
    if not (rp.exists() and pp.exists() and cp.exists()):
        return None
    rna = normalize_gene_index(pd.read_csv(rp, index_col=0))
    prot = normalize_gene_index(pd.read_csv(pp, index_col=0))
    clin = pd.read_csv(cp, index_col=0, low_memory=False)
    rna.columns = pd.Index(rna.columns.astype(str)).str.strip()
    prot.columns = pd.Index(prot.columns.astype(str)).str.strip()
    clin.index = pd.Index(clin.index.astype(str)).str.strip()
    stc = next((c for c in ("type_of_analyzed_samples", "sample_type", "tissue_type") if c in clin.columns), None)
    if stc is None:
        stc = next((c for c in clin.columns if any(w in c.lower() for w in ("sample", "tissue", "tumor"))), None)
    typ = clin[stc].fillna("").astype(str)
    tumor_ids = set(clin.index[typ.str.contains("tumor", case=False, regex=False)])
    tumor_ids -= set(clin.index[typ.str.fullmatch(r"\s*Normal\s*", case=False, na=False)])
    t_rna = [x for x in sorted(set(rna.columns) & set(clin.index)) if x in tumor_ids]
    rna_t = rna.loc[:, t_rna].apply(pd.to_numeric, errors="coerce")
    rc = RankCache(rna_t)
    A, E = rc.score(angio), rc.score(emt)
    I = zscore((A + E) / 2.0)
    out = {"n_tumor_rna": len(t_rna), "sample_type_col": stc, "rho_AE": spear(A, E)[0]}
    # candidate replication (master_reviewer_resolution rule)
    rows = []
    for g in genes_146:
        if g not in rna_t.index:
            continue
        rA, pA, nA = spear(rna_t.loc[g], A, 8)
        rE, pE, nE = spear(rna_t.loc[g], E, 8)
        rows.append({"Gene": g, "rho_A": rA, "p_A": pA, "rho_E": rE, "p_E": pE})
    cand = pd.DataFrame(rows)
    if len(cand):
        cand["FDR_A"] = bh(cand["p_A"])
        cand["FDR_E"] = bh(cand["p_E"])
        cand["replicates_dual"] = (cand["rho_A"] >= 0.2) & (cand["rho_E"] >= 0.2) & (cand["FDR_A"] < 0.05) & (cand["FDR_E"] < 0.05)
    out["cand"] = cand
    prow = []
    idx = I.index.intersection(prot.columns)
    for g in focused:
        r = {"Gene": g, "Protein_row_present": g in prot.index}
        if g in prot.index:
            pv = pd.to_numeric(prot.loc[g, idx], errors="coerce")
            r["n_protein_tumor"] = int(pv.notna().sum())
            r["rho_protein_Interface"], r["p_protein_Interface"], _ = spear(pv, I.loc[idx], 8)
            if g in rna_t.index:
                r["rho_protein_mRNA"], r["p_protein_mRNA"], _ = spear(pv, rna_t.loc[g, idx], 8)
        else:
            r["n_protein_tumor"] = 0
        if g in rna_t.index:
            r["rho_mRNA_Interface_CPTAC"], r["p_mRNA_Interface_CPTAC"], _ = spear(rna_t.loc[g], I, 8)
        prow.append(r)
    out["prot"] = pd.DataFrame(prow)
    return out


@section("H", "Focused candidates: what separates OSMR, MICAL2 and LHFPL2",
         "Focused candidates: rationale for choosing OSMR, MICAL2 and LHFPL2")
def sec_H(ctx, s):
    sig = get_signatures(ctx)
    focused, fsrc = get_focused(ctx)
    s.li(f"Focused list ({len(focused)}) from {fsrc}: {', '.join(focused)}")
    p146, f146, genes146 = get_frozen146(ctx)
    metrics = pd.DataFrame({"Gene": focused})
    metrics["Trio"] = metrics["Gene"].isin(TRIO)

    cp = cptac_tumor(ctx, sig["angio"], sig["emt"], genes146 or focused, focused)
    if cp is not None:
        s.h("CPTAC-HNSCC, tumor-only exact clinical IDs")
        s.kv({"Tumor RNA profiles": cp["n_tumor_rna"], "Sample-type column": cp["sample_type_col"],
              "Angiogenesis-EMT rho": fnum(cp["rho_AE"])})
        if len(cp["cand"]):
            n_rep, n_tot = int(cp["cand"]["replicates_dual"].sum()), len(cp["cand"])
            s.find(f"CPTAC tumor-only: N = {cp['n_tumor_rna']} (manuscript {EXPECTED['cptac_tumor_n']}), rho = "
                   f"{fnum(cp['rho_AE'])} (manuscript {EXPECTED['cptac_rho']}), dual replication {n_rep}/{n_tot} (manuscript 60/142)")
            s.save(cp["cand"], "cptac_candidate_replication")
        pr = cp["prot"]
        s.save(pr, "cptac_focused_protein")
        s.table(pr, 12)
        metrics = metrics.merge(pr, on="Gene", how="left")
        if len(cp["cand"]):
            metrics = metrics.merge(cp["cand"][["Gene", "rho_A", "rho_E", "replicates_dual"]].rename(
                columns={"rho_A": "CPTAC_rho_A", "rho_E": "CPTAC_rho_E", "replicates_dual": "CPTAC_replicates"}),
                on="Gene", how="left")
        meas = pr.loc[pr["n_protein_tumor"].fillna(0) >= 8, "Gene"].tolist()
        s.find(f"Proteins measured (>= 8 tumors) among the focused 10: {', '.join(meas) or 'none'}")
    else:
        s.p("CPTAC files not found; protein availability could not be checked.")

    # TCGA facts
    if f146 is not None:
        sub = f146[f146["Gene"].isin(focused)]
        s.save(sub, "frozen146_rows_focused10")
        s.h(f"Frozen-146 table rows for the focused 10 ({ctx.rel(p146)})")
        show = ["Gene"] + [c for c in sub.columns if c != "Gene" and re.search(
            r"(?i)rank|score|rho|fdr|layer|evidence|cnv|methyl|mirna|strong|support", str(c))][:14]
        s.table(sub[show], 12)
        num = sub.set_index("Gene")
        for c in num.columns:
            if num[c].dtype == object or pd.api.types.is_string_dtype(num[c]):
                low = num[c].astype(str).str.strip().str.lower()
                if set(low.dropna()) <= {"true", "false", "1", "0"}:
                    num[c] = low.isin(["true", "1"])
        num = num.select_dtypes(include=[np.number, "bool"])
        num.columns = [f"F146_{c}" for c in num.columns]
        metrics = metrics.merge(num, left_on="Gene", right_index=True, how="left")
        rk = detect_col(f146, exact=("Integrated_rank", "integrated_rank"), contains=("integrated_rank",), numeric=True)
        if rk:
            order = f146.sort_values(rk)["Gene"].tolist()
            s.find("Integrated rank within the 146: " + ", ".join(f"{g} {order.index(g) + 1}" for g in TRIO if g in order))
    gp = ctx.path("gene_prog_corr")
    if gp.exists():
        g = pd.read_csv(gp)
        if "Bridge" in g.columns and "Bridge_score" in g.columns:
            br = g[g["Bridge"].astype(str).str.lower().isin(["true", "1"])].sort_values("Bridge_score", ascending=False)
            pos = {x: i + 1 for i, x in enumerate(br["Gene"].astype(str).str.upper())}
            metrics["Bridge_score_rank_of_2396"] = metrics["Gene"].map(pos)
            s.find("Bridge-score rank among bridge genes: " + ", ".join(f"{x} {pos.get(x, 'NA')}" for x in TRIO) +
                   " (the bootstrap tested the top 50)")
    for key in ("fig10_table", "fig4b_focus"):
        p = ctx.path(key)
        if p.exists():
            d = pd.read_csv(p)
            gcol = detect_col(d, exact=("Gene", "gene"))
            if gcol:
                d2 = d[d[gcol].astype(str).str.upper().isin(focused)]
                s.h(f"{ctx.rel(p)} (focused genes)")
                s.table(d2, 30)
                if key == "fig10_table" and d2[gcol].is_unique:
                    num = d2.set_index(d2[gcol].astype(str).str.upper()).select_dtypes(include=[np.number])
                    num.columns = [f"Fig10_{c}" for c in num.columns]
                    metrics = metrics.merge(num, left_on="Gene", right_index=True, how="left")
    s.save(metrics, "focused10_metrics")

    # Search for a single metric whose top three among the 10 are exactly the trio
    hitsr = []
    for c in metrics.columns:
        if c in ("Gene", "Trio"):
            continue
        col = metrics[c]
        if col.dtype == bool or set(col.dropna().astype(str).str.lower()) <= {"true", "false"}:
            sel = set(metrics.loc[col.astype(str).str.lower() == "true", "Gene"])
            if sel == set(TRIO):
                hitsr.append(f"{c} is True only for the trio")
            continue
        v = pd.to_numeric(col, errors="coerce")
        if v.notna().sum() < 4:
            continue
        for asc in (False, True):
            vs = v.sort_values(ascending=asc, na_position="last")
            if pd.notna(vs.iloc[3]) and vs.iloc[2] == vs.iloc[3]:
                continue  # tie at the cut: no strict top three
            top = set(metrics.loc[vs.index[:3], "Gene"])
            if top == set(TRIO):
                hitsr.append(f"top 3 by {'lowest' if asc else 'highest'} {c}")
    s.h("Single metrics whose top three among the focused 10 are exactly OSMR, MICAL2, LHFPL2")
    s.p("; ".join(hitsr) if hitsr else "None of the available metrics selects exactly the trio.")
    s.find("Metrics that single out the trio: " + ("; ".join(hitsr[:6]) if hitsr else "none"))

    # Provenance of the trio in code
    lines = []
    for f in ctx.scope_files("code"):
        for i, l in enumerate(ctx.text(f).splitlines(), 1):
            if sum(g in l for g in TRIO) >= 2:
                lines.append({"File": ctx.rel(f), "Line": i, "Modified": fmt_time(f.stat().st_mtime), "Text": l.strip()[:250]})
    tl = pd.DataFrame(lines, columns=["File", "Line", "Modified", "Text"]).sort_values("Modified")
    s.save(tl, "trio_in_code")
    s.h("Earliest code lines naming two or more of the trio")
    s.table(tl.head(15), 15)
    fc = ctx.git.first_commit_with("LHFPL2")
    if fc:
        s.li(f"First git commit containing 'LHFPL2': {fc[0]} {fc[1]} \"{fc[2]}\"")
    s.status = "PARTIAL" if (cp is not None or f146 is not None) else "NOT_FOUND"


# =============================================================================
# I. Sensitivity analyses
# =============================================================================

@section("I", "Sensitivity: base of tongue, HPV, EMT sign, Interface weighting",
         "Base of tongue (27; 10 p16+) in the cohort; unsigned EMT score; Interface variance ratio 2.10")
def sec_I(ctx, s):
    sig = get_signatures(ctx)
    angio, emt = sig["angio"], sig["emt"]
    p, rna, n_raw = get_tcga_p1(ctx)
    s.kv({"Expression": ctx.rel(p), "Genes before / after variance filter": f"{n_raw} / {rna.shape[0]} "
          f"(manuscript {EXPECTED['tcga_tested_genes']} tested)", "Samples": rna.shape[1]})
    rc = RankCache(rna)
    A, E = rc.score(angio), rc.score(emt)

    # Equivalence with the frozen program scores
    ps = ctx.path("program_scores")
    if ps.exists():
        f = pd.read_csv(ps, index_col=0)
        acol = detect_col(f, exact=("Angiogenesis_score", "Angiogenesis"))
        ecol = detect_col(f, exact=("EMT_score", "EMT"))
        common = f.index.intersection(A.index)
        if acol and ecol and len(common):
            za, ze = zscore(A.loc[common], 1), zscore(E.loc[common], 1)
            da = float(np.max(np.abs(za - f.loc[common, acol])))
            de = float(np.max(np.abs(ze - f.loc[common, ecol])))
            ok = max(da, de) < 1e-6
            s.find(f"Re-implemented scorer vs {ctx.rel(ps)}: max |difference| {da:.1e} (angio), {de:.1e} (EMT) "
                   f"on {len(common)} samples -> {'EQUIVALENT' if ok else 'NOT equivalent'}")
    loop_check = rank_score_reference(rna.iloc[:, :3], angio)
    s.li(f"Vectorized scorer vs literal paper1_master.rank_score loop (3 samples): max |difference| "
         f"{float(np.max(np.abs(loop_check - A.iloc[:3]))):.1e}")

    r_all = spear(A, E)
    grm = GeneRankMatrix(rna)
    bt = bridge_table(grm, A, E)
    bridge_all = set(bt.loc[bt["Bridge"], "Gene"])
    bp, frozen_bridge = get_frozen_bridge(ctx)
    _, _, g146 = get_frozen146(ctx)
    focused, _ = get_focused(ctx)
    repro = (bridge_all == frozen_bridge) if frozen_bridge else None
    s.find(f"All {rna.shape[1]} tumors: rho = {fnum(r_all[0])}; bridge genes = {len(bridge_all)} "
           f"(frozen file {len(frozen_bridge)}; identical set: {repro})")

    meta, cols = sample_clinical_table(ctx, rna.columns)
    s.h("Clinical columns used")
    s.kv({"Clinical file": ctx.rel(get_tcga_clinical(ctx)[1]), **{k: v for k, v in cols.items()}})
    if "Subsite" not in meta.columns:
        s.find("No subsite column found in the clinical file; subsite sensitivity not run.")
        s.status = "PARTIAL"
        return
    ct = pd.crosstab(meta["Subsite"].fillna("missing"),
                     meta.get("HPV_p16", pd.Series(np.nan, index=meta.index)).map({0: "p16 negative", 1: "p16 positive"}).fillna("p16 missing"))
    ct["Total"] = ct.sum(axis=1)
    s.save(ct.reset_index(), "subsite_by_hpv_p16")
    s.h(f"Subsite by HPV p16 status ({len(meta)} tumors)")
    s.table(ct.reset_index(), 20)
    n_bot = int(meta["Base_of_tongue"].sum())
    n_bot_pos = int((meta["Base_of_tongue"] & (meta.get("HPV_p16") == 1)).sum()) if "HPV_p16" in meta else 0
    s.find(f"Base of tongue: {n_bot} tumors ({n_bot_pos} p16-positive) "
           f"[manuscript checklist: {EXPECTED['bot_n']} ({EXPECTED['bot_p16pos']})]")

    hpvpos = meta.get("HPV_p16", pd.Series(np.nan, index=meta.index)) == 1
    subsets = OrderedDict([("All tumors", pd.Series(True, index=meta.index)),
                           ("Excluding base of tongue", ~meta["Base_of_tongue"]),
                           ("Excluding HPV p16-positive", ~hpvpos),
                           ("Excluding base of tongue and p16-positive", ~meta["Base_of_tongue"] & ~hpvpos)])
    if "HPV_ISH" in meta:
        subsets["Excluding base of tongue, p16+ and ISH+"] = ~meta["Base_of_tongue"] & ~hpvpos & ~(meta["HPV_ISH"] == 1)
    rows, gene_rows = [], []
    for name, mask in subsets.items():
        cols_ = meta.index[mask.to_numpy()]
        sub = rna.loc[:, cols_]
        r = spear(A[cols_], E[cols_])
        b = bt if name == "All tumors" else bridge_table(GeneRankMatrix(sub), A[cols_], E[cols_])
        bset = set(b.loc[b["Bridge"], "Gene"])
        ref = frozen_bridge or bridge_all
        row = {"Subset": name, "N": len(cols_), "rho_AE": r[0], "p_AE": r[1], "Bridge_genes": len(bset),
               "Overlap_with_frozen_bridges": len(bset & ref), "Frozen_bridges_kept_%": round(100 * len(bset & ref) / max(1, len(ref)), 1),
               "New_bridges": len(bset - ref), "Jaccard": round(len(bset & ref) / max(1, len(bset | ref)), 3),
               "Final146_still_bridge": f"{len(bset & set(g146))}/{len(g146)}" if g146 else "",
               "Focused10_still_bridge": f"{len(bset & set(focused))}/{len(focused)}"}
        bi = b.set_index("Gene")
        for g in TRIO:
            if g in bi.index:
                row[f"{g} rhoA/rhoE"] = f"{fnum(bi.at[g, 'Angio_rho'])}/{fnum(bi.at[g, 'EMT_rho'])}"
        rows.append(row)
        keep = set(g146) | set(focused)
        gsub = b[b["Gene"].isin(keep)].assign(Subset=name)
        gene_rows.append(gsub)
    sd = pd.DataFrame(rows)
    s.save(sd, "subset_sensitivity")
    if gene_rows:
        s.save(pd.concat(gene_rows, ignore_index=True), "subset_sensitivity_candidate_genes")
    s.h("Coupling and bridge genes after excluding base of tongue / HPV-positive tumors")
    s.table(sd, 10)
    for r in rows[1:]:
        s.find(f"{r['Subset']}: N = {r['N']}, rho = {fnum(r['rho_AE'])}, bridge genes {r['Bridge_genes']} "
               f"({r['Frozen_bridges_kept_%']}% of the frozen set kept), final candidates still bridge "
               f"{r['Final146_still_bridge']}")

    # EMT sign variants (all tumors)
    mes = [g for g in emt if g not in EPITHELIAL_EMT]
    epi = [g for g in emt if g in EPITHELIAL_EMT]
    variants = OrderedDict([("EMT as published (unsigned, 20 genes)", E),
                            (f"Mesenchymal-only EMT ({len(mes)} genes)", rc.score(mes))])
    if len(rc.present(epi)) >= 3:
        variants["Signed EMT (mesenchymal minus epithelial)"] = rc.score(mes) - rc.score(epi)
    vrows = []
    for name, Ev in variants.items():
        b = bt if name.startswith("EMT as published") else bridge_table(grm, A, Ev)
        bset = set(b.loc[b["Bridge"], "Gene"])
        ref = frozen_bridge or bridge_all
        vrows.append({"EMT variant": name, "rho_with_angiogenesis": spear(A, Ev)[0],
                      "rho_with_published_EMT": spear(E, Ev)[0], "Bridge_genes": len(bset),
                      "Overlap_with_frozen": len(bset & ref),
                      "Final146_still_bridge": f"{len(bset & set(g146))}/{len(g146)}" if g146 else ""})
    vd = pd.DataFrame(vrows)
    s.save(vd, "emt_sign_sensitivity")
    s.h("EMT score variants (all tumors)")
    s.table(vd, 5)
    for r in vrows[1:]:
        s.find(f"{r['EMT variant']}: coupling rho {fnum(r['rho_with_angiogenesis'])}, bridge genes {r['Bridge_genes']}, "
               f"final candidates still bridge {r['Final146_still_bridge']}")

    # Interface weighting
    I1 = zscore((A + E) / 2.0)
    I2 = zscore(zscore(A) + zscore(E))
    varA, varE = float(A.var(ddof=0)), float(E.var(ddof=0))
    genes = [g for g in dict.fromkeys(list(g146) + focused) if g in rna.index]
    c1 = grm.corr(I1).set_index("Gene")
    c2 = grm.corr(I2).set_index("Gene")
    c1, c2 = c1[~c1.index.duplicated()].loc[genes], c2[~c2.index.duplicated()].loc[genes]
    dd = pd.DataFrame({"Gene": genes, "rho_Interface_published": c1["rho"].to_numpy(),
                       "rho_Interface_standardized": c2["rho"].to_numpy()})
    dd["Abs_change"] = (dd["rho_Interface_published"] - dd["rho_Interface_standardized"]).abs()
    s.save(dd, "interface_weighting_candidates")
    s.find(f"Interface weighting: variance ratio {fnum(max(varA, varE) / min(varA, varE), 2)} "
           f"(angiogenesis {varA:.3g}, EMT {varE:.3g}); rho(published, standardized Interface) = {fnum(spear(I1, I2)[0])}; "
           f"candidate rho with Interface changes by median {fnum(dd['Abs_change'].median())}, max {fnum(dd['Abs_change'].max())}")
    s.status = "FOUND"


# =============================================================================
# J. Six GSE30784-unmapped candidates
# =============================================================================

def gse_validation(expr, genes, angio, emt, min_n=50):
    rc = RankCache(expr)
    A, E = rc.score(angio), rc.score(emt)
    aset, eset = set(angio), set(emt)
    rows = []
    for g in genes:
        if g not in expr.index:
            rows.append({"Gene": g, "Mapped": False})
            continue
        x = expr.loc[g]
        if isinstance(x, pd.DataFrame):
            x = x.iloc[0]
        a = rc.score([q for q in angio if q != g]) if g in aset else A
        e = rc.score([q for q in emt if q != g]) if g in eset else E
        res = {"Gene": g, "Mapped": True, "LOO": g in aset or g in eset}
        for lab, sc in (("A", a), ("E", e)):
            xx = pd.to_numeric(x, errors="coerce")
            common = xx.index.intersection(sc.dropna().index)
            m = np.isfinite(xx.loc[common].to_numpy(dtype=float)) & np.isfinite(sc.loc[common].to_numpy(dtype=float))
            n = int(m.sum())
            if n < min_n or np.nanstd(xx.loc[common].to_numpy(dtype=float)[m]) == 0:
                res[f"rho_{lab}"], res[f"p_{lab}"] = np.nan, np.nan
            else:
                r = stats.spearmanr(xx.loc[common].to_numpy(dtype=float)[m], sc.loc[common].to_numpy(dtype=float)[m])
                res[f"rho_{lab}"], res[f"p_{lab}"] = float(r[0]), float(r[1])
        rows.append(res)
    out = pd.DataFrame(rows)
    for c in ("rho_A", "rho_E", "p_A", "p_E"):
        if c not in out.columns:
            out[c] = np.nan
    out["Mapped"] = out["Mapped"].astype(bool)
    for pc, fc in (("p_A", "FDR_A"), ("p_E", "FDR_E")):
        out[fc] = np.nan
        good = out["Mapped"] & out[pc].notna()
        if good.any():
            out.loc[good, fc] = bh(out.loc[good, pc])
    out["Dual_FDR05"] = out["Mapped"] & (out["rho_A"] > 0) & (out["rho_E"] > 0) & (out["FDR_A"] < 0.05) & (out["FDR_E"] < 0.05)
    mn = out[["rho_A", "rho_E"]].min(axis=1)
    out["Dual_FDR05_rho020"] = out["Dual_FDR05"] & (mn >= 0.20)
    out["Dual_FDR05_rho030"] = out["Dual_FDR05"] & (mn >= 0.30)
    return out, spear(A, E)


def load_hgnc(path):
    d = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    sym = detect_col(d, exact=("symbol", "Approved symbol", "approved_symbol"))
    prev = detect_col(d, exact=("prev_symbol", "Previous symbols", "previous_symbols"))
    alias = detect_col(d, exact=("alias_symbol", "Alias symbols", "alias_symbols"))
    m = {}
    for _, r in d.iterrows():
        s0 = str(r[sym]).upper()
        m.setdefault(s0, set()).add(s0)
        for c in (prev, alias):
            if c and isinstance(r[c], str):
                for x in re.split(r"[|,;]\s*", r[c].strip('"')):
                    x = x.strip().upper()
                    if x:
                        m.setdefault(x, set()).add(s0)
    return m, set(d[sym].astype(str).str.upper())


@section("J", "GSE30784-unmapped candidates: symbol harmonization",
         "The six GSE30784-unmapped candidates fail only because of outdated gene symbols")
def sec_J(ctx, s):
    sig = get_signatures(ctx)
    expr, classes, note = get_gse30784(ctx)
    if expr is None or classes is None:
        s.find("GSE30784 series matrix / annotation / sample classes not found.")
        s.status = "NOT_FOUND"
        return
    oscc = [c for c in expr.columns if classes.get(c) == "OSCC"]
    ox = expr[oscc]
    cp = ctx.path("candidates_308", "pre_external_candidates")
    if cp.exists():
        cd = pd.read_csv(cp, sep=sniff_sep(cp))
        gcol = detect_col(cd, exact=("Gene", "gene")) or cd.columns[0]
        genes = list(dict.fromkeys(cd[gcol].map(clean_gene_v3)))
    else:
        s.find(f"Pre-external candidate file not found ({ctx.rel(cp)}).")
        s.status = "NOT_FOUND"
        return
    val, rAE = gse_validation(ox, genes, sig["angio"], sig["emt"])
    s.save(val, "gse30784_validation_recomputed")
    _, _, g146 = get_frozen146(ctx)
    passed = set(val.loc[val["Dual_FDR05_rho020"], "Gene"])
    s.kv({"GSE30784 matrix": note, "OSCC samples": len(oscc), "Angiogenesis-EMT rho (OSCC)": fnum(rAE[0]),
          "Candidates": len(genes), "Mapped": int(val["Mapped"].sum()), "Pass (dual FDR<0.05, rho>=0.20)": len(passed)})
    s.find(f"Recomputed: {len(genes)} candidates, {int(val['Mapped'].sum())} mapped, {len(passed)} pass "
           f"(manuscript {EXPECTED['pre_external']}/{EXPECTED['gse_mapped']}/{EXPECTED['final_n']}); same set as frozen 146: "
           f"{passed == set(g146) if g146 else 'frozen file not found'}")
    unm = val.loc[~val["Mapped"], "Gene"].tolist()
    s.find(f"Unmapped in GSE30784: {', '.join(unm) or 'none'}")
    hg = ctx.args.hgnc
    if not hg:
        cands = [f for f in all_data_files(ctx) if f.name.lower().startswith("hgnc_complete_set")]
        hg = str(cands[0]) if cands else None
    if not hg or not Path(hg).exists():
        s.p("No HGNC table given. Download `hgnc_complete_set.txt` (HGNC website, Downloads, complete set, TSV) "
            "and rerun with --hgnc FILE to map the old symbols and redo the replication test with them.")
        s.status = "PARTIAL"
        return
    m, approved = load_hgnc(hg)
    rows, rename = [], {}
    for g in unm:
        new = sorted(m.get(g, set()))
        inexpr = [x for x in new if x in ox.index]
        rows.append({"Old_symbol": g, "Approved_symbol(s)": ", ".join(new) or "not found",
                     "Old_is_approved": g in approved, "Approved_in_GSE30784": ", ".join(inexpr)})
        if len(inexpr) == 1 and inexpr[0] not in genes:
            rename[g] = inexpr[0]
    hd = pd.DataFrame(rows)
    s.save(hd, "unmapped_symbol_harmonization")
    s.table(hd, 10)
    if rename:
        genes2 = [rename.get(g, g) for g in genes]
        val2, _ = gse_validation(ox, genes2, sig["angio"], sig["emt"])
        s.save(val2, "gse30784_validation_harmonized")
        passed2 = set(val2.loc[val2["Dual_FDR05_rho020"], "Gene"])
        back = {v: k for k, v in rename.items()}
        new_pass = sorted(back.get(x, x) + (f" ({x})" if x in back else "") for x in passed2 - passed)
        lost = sorted(passed - passed2)
        s.table(val2[val2["Gene"].isin(list(rename.values()))], 10)
        s.find(f"With harmonized symbols: {int(val2['Mapped'].sum())} mapped, {len(passed2)} pass; newly passing: "
               f"{', '.join(new_pass) or 'none'}; no longer passing: {', '.join(lost) or 'none'}")
    s.status = "FOUND"


# =============================================================================
# K. Reference metadata (network)
# =============================================================================

REFERENCES = [
    ("Benjamini & Hochberg, 1995", "doi", "10.1111/j.2517-6161.1995.tb02031.x"),
    ("Chen et al., 2008", "doi", "10.1158/1055-9965.EPI-07-2893"),
    ("Chu et al., 2022", "pmcid", "PMC9046084"),
    ("Cui et al., 2025", "doi", "10.1093/nar/gkae1072"),
    ("Davidson-Pilon, 2019", "doi", "10.21105/joss.01317"),
    ("Fang et al., 2022", "search", "GSEApy[Title] AND Fang Z[Author]"),
    ("Goldman et al., 2020", "pmid", "32444850"),
    ("Hu & Chikina, 2024", "pmcid", "PMC11245312"),
    ("Huang et al., 2021", "doi", "10.1016/j.ccell.2020.12.007"),
    ("Kanehisa & Goto, 2000", "doi", "10.1093/nar/28.1.27"),
    ("Kozomara et al., 2019", "pmid", "30423142"),
    ("Kuleshov et al., 2016", "doi", "10.1093/nar/gkw377"),
    ("Liberzon et al., 2015", "doi", "10.1016/j.cels.2015.12.004"),
    ("Mermel et al., 2011", "doi", "10.1186/gb-2011-12-4-r41"),
    ("Puram et al., 2017", "doi", "10.1016/j.cell.2017.10.044"),
    ("Seabold & Perktold, 2010", "doi", "10.25080/Majora-92bf1922-011"),
    ("The Cancer Genome Atlas Network, 2015", "doi", "10.1038/nature14129"),
    ("Virtanen et al., 2020", "doi", "10.1038/s41592-019-0686-2"),
    ("Yoshihara et al., 2013", "doi", "10.1038/ncomms3612"),
]


def http_json(url, ua, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


@section("K", "Reference metadata", "References: complete the bracketed details (Chu, Fang, Goldman, Hu & Chikina, Yoshihara)")
def sec_K(ctx, s):
    ua = f"oscc-methods-verification/{VERSION}" + (f" (mailto:{ctx.args.mailto})" if ctx.args.mailto else "")
    eutils = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    rows = []
    for ref, kind, ident in REFERENCES:
        row = {"Reference": ref, "Identifier": ident, "DOI": "", "PMID": "", "PMCID": "", "Title": "", "Journal": "",
               "Year": "", "Volume": "", "Issue": "", "Pages": "", "Article_number": "", "Source": "", "Error": ""}
        try:
            pmid = ""
            if kind == "pmid":
                pmid = ident
            elif kind == "search":
                q = urllib.parse.quote(ident)
                js = http_json(f"{eutils}/esearch.fcgi?db=pubmed&retmode=json&term={q}", ua)
                ids = js.get("esearchresult", {}).get("idlist", [])
                pmid = ids[0] if ids else ""
                if len(ids) > 1:
                    row["Error"] = f"note: {len(ids)} PubMed hits ({', '.join(ids[:5])}); first used"
            elif kind in ("pmcid", "doi"):
                for base in ("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
                             "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"):
                    try:
                        js = http_json(f"{base}?ids={urllib.parse.quote(ident)}&format=json&tool=oscc_methods_verification", ua)
                        rec = (js.get("records") or [{}])[0]
                        pmid = str(rec.get("pmid", "") or "")
                        row["PMCID"] = rec.get("pmcid", "") or row["PMCID"]
                        row["DOI"] = rec.get("doi", "") or row["DOI"]
                        break
                    except Exception:
                        continue
                if kind == "doi":
                    row["DOI"] = ident
                if kind == "pmcid" and not pmid:
                    js = http_json(f"{eutils}/esearch.fcgi?db=pubmed&retmode=json&term={ident}", ua)
                    ids = js.get("esearchresult", {}).get("idlist", [])
                    pmid = ids[0] if len(ids) == 1 else ""
            time.sleep(0.4)
            if pmid:
                js = http_json(f"{eutils}/esummary.fcgi?db=pubmed&retmode=json&id={pmid}", ua)
                r = js.get("result", {}).get(str(pmid), {})
                row.update({"PMID": pmid, "Title": r.get("title", ""), "Journal": r.get("fulljournalname", r.get("source", "")),
                            "Year": str(r.get("pubdate", ""))[:4], "Volume": r.get("volume", ""), "Issue": r.get("issue", ""),
                            "Pages": r.get("pages", ""), "Article_number": r.get("elocationid", ""), "Source": "PubMed"})
                for a in r.get("articleids", []):
                    if a.get("idtype") == "doi" and not row["DOI"]:
                        row["DOI"] = a.get("value", "")
                    if a.get("idtype") == "pmc" and not row["PMCID"]:
                        row["PMCID"] = a.get("value", "")
                time.sleep(0.4)
            if row["DOI"]:
                js = http_json("https://api.crossref.org/works/" + urllib.parse.quote(row["DOI"]), ua)
                m = js.get("message", {})
                parts = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[""]])
                row.update({"Title": row["Title"] or (m.get("title") or [""])[0],
                            "Journal": row["Journal"] or (m.get("container-title") or [""])[0],
                            "Year": row["Year"] or str(parts[0][0]), "Volume": row["Volume"] or m.get("volume", ""),
                            "Issue": row["Issue"] or m.get("issue", ""), "Pages": row["Pages"] or m.get("page", ""),
                            "Article_number": row["Article_number"] or m.get("article-number", ""),
                            "Source": (row["Source"] + "+Crossref").strip("+")})
                po = (m.get("published-online") or {}).get("date-parts", [[""]])[0]
                pp = (m.get("published-print") or {}).get("date-parts", [[""]])[0]
                row["Online/print"] = f"{'-'.join(map(str, po))} / {'-'.join(map(str, pp))}"
        except Exception as e:
            row["Error"] = f"{type(e).__name__}: {e}"
        if not row["Title"] and not row["Error"]:
            row["Error"] = "no metadata returned"
        rows.append(row)
    d = pd.DataFrame(rows).rename(columns={"Article_number": "ELocation/article_no"})
    s.save(d, "reference_metadata")
    s.table(d[["Reference", "DOI", "PMID", "Journal", "Year", "Volume", "Issue", "Pages", "ELocation/article_no"]], 25)
    ok = d["Title"].astype(str).str.len() > 0
    s.find(f"{int(ok.sum())}/{len(d)} references resolved" +
           (f"; not resolved: {', '.join(d.loc[~ok, 'Reference'])}" if (~ok).any() else ""))
    if not ok.any():
        s.find("All lookups failed (first error: " + str(d["Error"].iloc[0])[:120] + "). If compute nodes have no "
               "internet, run on a login node: python oscc_methods_verification.py --sections K --references")
    for name in ("Chu", "Fang", "Goldman", "Hu & Chikina", "Yoshihara", "Kozomara"):
        r = d[d["Reference"].str.startswith(name) & ok]
        if len(r):
            r = r.iloc[0]
            s.find(f"{r['Reference']}: {r['Journal']} {r['Year']};{r['Volume']}"
                   f"{'(' + str(r['Issue']) + ')' if r['Issue'] else ''}:{r['Pages'] or r['ELocation/article_no']}; "
                   f"doi:{r['DOI']}; PMID {r['PMID']}")
    s.status = "FOUND" if ok.all() else ("PARTIAL" if ok.any() else "ERROR")


# =============================================================================
# L. Code availability
# =============================================================================

@section("L", "Code availability", "Code availability: repository URL and archive DOI")
def sec_L(ctx, s):
    repos = []
    for d in [ctx.project] + [p.parent for p in ctx.project.glob("*/.git")] + [p.parent for p in ctx.project.glob("*/*/.git")]:
        rc, top, _ = run_cmd(["git", "-C", str(d), "rev-parse", "--show-toplevel"], 30)
        if rc != 0:
            continue
        top = top.strip()
        if top in [r["Repository"] for r in repos]:
            continue
        _, rem, _ = run_cmd(["git", "-C", top, "remote", "-v"], 30)
        _, last, _ = run_cmd(["git", "-C", top, "log", "-1", "--date=iso", "--format=%h %ad %s"], 30)
        _, tags, _ = run_cmd(["git", "-C", top, "tag", "--sort=-creatordate"], 30)
        repos.append({"Repository": top, "Remotes": "; ".join(sorted(set(l.split()[1] for l in rem.splitlines() if l.strip()))),
                      "Last_commit": last.strip(), "Tags": ", ".join(tags.split()[:5])})
    rd = pd.DataFrame(repos)
    s.save(rd, "git_repositories")
    s.table(rd, 10)
    meta = []
    for pat in ("CITATION.cff", ".zenodo.json", "codemeta.json", "README*", "LICENSE*", "environment*.yml",
                "requirements*.txt"):
        for root in (ctx.project, ctx.project / "github_release"):
            for f in root.glob(pat):
                if f.is_file():
                    meta.append(f)
    for f in dict.fromkeys(meta):
        txt = ctx.text(f)
        urls = sorted(set(re.findall(r"https?://(?:github\.com|zenodo\.org|doi\.org)[^\s)\"'>]+", txt)))
        dois = sorted(set(re.findall(r"10\.5281/zenodo\.\d+", txt)))
        gl = ctx.git.log_file(f, 1)
        s.li(f"`{ctx.rel(f)}` (modified {fmt_time(f.stat().st_mtime)}{'; last commit ' + gl[0][1] if gl else ''}): "
             f"{', '.join(urls + dois) or 'no repository/DOI links'}")
    remotes = [x for x in rd.get("Remotes", pd.Series(dtype=str)).tolist() if x]
    doi = [l for l in s.body if "10.5281/zenodo" in l]
    s.find(f"Git remotes: {'; '.join(remotes) or 'none found'}; Zenodo DOI: {'found' if doi else 'none found'}")
    s.status = "FOUND" if remotes and doi else "PARTIAL"


# =============================================================================
# M. Fig. 4D semi-partial vs full partial
# =============================================================================

@section("M", "Fig. 4D: semi-partial (as run) vs full partial correlation",
         "Fig. 4D is a semi-partial correlation; rerun with both sides adjusted for cell fractions")
def sec_M(ctx, s):
    sig = get_signatures(ctx)
    fp = ctx.path("fractions", "deconvolved_fractions")
    ep = ctx.path("tcga_rna", "tcga_expression")
    if not fp.exists() or not ep.exists():
        s.find(f"Missing input: {ctx.rel(fp) if not fp.exists() else ctx.rel(ep)}")
        s.status = "NOT_FOUND"
        return
    expr = load_tcga_upgrade(ep, sig["angio"] + sig["emt"], str(ctx.cfg.get("na_policy", "error")).lower())
    rc = RankCache(expr)
    A, E = rc.score(sig["angio"]), rc.score(sig["emt"])
    fr = pd.read_csv(fp)
    idc = next((c for c in fr.columns if c.lower() in {"sample", "sample_id", "patient", "patient_id", "barcode"}), fr.columns[0])
    fr["patient_id"] = fr[idc].map(harmonize_tcga)
    fr = fr.set_index("patient_id").select_dtypes(include=[np.number])
    if fr.index.duplicated().any():
        s.li(f"{int(fr.index.duplicated().sum())} duplicated patient rows in the fraction table; first kept.")
        fr = fr[~fr.index.duplicated()]
    s.kv({"Expression": ctx.rel(ep), "Fractions": ctx.rel(fp), "Covariates (as in step 3)": ", ".join(map(str, fr.columns))})
    _, _, g146 = get_frozen146(ctx)
    idx = A.index.intersection(fr.index)
    cov = fr.loc[idx]
    A_res, E_res = rank_residual(A.loc[idx], cov), rank_residual(E.loc[idx], cov)
    rows = []
    for g in g146:
        if g not in expr.index:
            continue
        x = pd.to_numeric(expr.loc[g, idx], errors="coerce")
        r = {"Gene": g}
        for lab, res_ in (("A", A_res), ("E", E_res)):
            xa = x.reindex(res_.index)
            ok = xa.notna() & res_.notna()
            if ok.sum() >= 10:
                t = stats.spearmanr(xa[ok], res_[ok])
                r[f"semi_rho_{lab}"], r[f"semi_p_{lab}"] = float(t[0]), float(t[1])
            else:
                r[f"semi_rho_{lab}"], r[f"semi_p_{lab}"] = np.nan, np.nan
        for lab, sc in (("A", A), ("E", E)):
            rr, pp, _ = partial_spearman(x, sc.loc[idx], cov)
            r[f"full_rho_{lab}"], r[f"full_p_{lab}"] = rr, pp
        rows.append(r)
    d = pd.DataFrame(rows)
    for kind in ("semi", "full"):
        d[f"{kind}_FDR_A"] = bh(d[f"{kind}_p_A"])
        d[f"{kind}_FDR_E"] = bh(d[f"{kind}_p_E"])
        d[f"{kind}_retained"] = ((d[f"{kind}_rho_A"] >= 0.20) & (d[f"{kind}_rho_E"] >= 0.20) &
                                 (d[f"{kind}_FDR_A"] < 0.05) & (d[f"{kind}_FDR_E"] < 0.05))
    s.save(d, "fraction_adjusted_semi_vs_full_partial")
    ns, nf = int(d["semi_retained"].sum()), int(d["full_retained"].sum())
    s.find(f"Semi-partial (as run): {ns}/{len(d)} retained (manuscript {EXPECTED['semi_partial_retained']}/146); "
           f"full partial (candidate expression also adjusted): {nf}/{len(d)}")
    lost = sorted(set(d.loc[d["semi_retained"] & ~d["full_retained"], "Gene"]))
    gained = sorted(set(d.loc[~d["semi_retained"] & d["full_retained"], "Gene"]))
    s.find(f"Retained only under semi-partial: {len(lost)}; only under full partial: {len(gained)}; "
           f"trio retained (semi/full): " + ", ".join(
               f"{g} {bool(d.loc[d['Gene'] == g, 'semi_retained'].any())}/{bool(d.loc[d['Gene'] == g, 'full_retained'].any())}"
               for g in TRIO))
    pr = ctx.path("frac_retention")
    if pr.exists():
        old = pd.read_csv(pr)
        if {"Gene", "rho_A_resid"} <= set(old.columns):
            mm = old.merge(d[["Gene", "semi_rho_A", "semi_rho_E", "semi_retained"]], on="Gene")
            diff = float(np.nanmax(np.abs(mm["rho_A_resid"] - mm["semi_rho_A"]))) if len(mm) else np.nan
            same = mm["retained_fraction_adjusted"].astype(str).str.lower().eq(mm["semi_retained"].astype(str).str.lower()).all() \
                if "retained_fraction_adjusted" in mm.columns else None
            s.li(f"Pipeline output {ctx.rel(pr)}: max |rho difference| {fnum(diff, 6)}; same retained flags: {same}")
    s.status = "FOUND"


# =============================================================================
# Main
# =============================================================================

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Read-only checks for the OSCC Methods placeholders and checklist.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--project", default=DEFAULT_PROJECT, help="project root (default: %(default)s)")
    ap.add_argument("--out", default=None, help="output folder (default: <project>/results/methods_verification_<stamp>)")
    ap.add_argument("--config", default=None, help="default: <project>/config/oscc_upgrade_config.json")
    ap.add_argument("--sections", default="A,B,C,D,E,F,G,H,I,J,L,M",
                    help="comma-separated letters; K (references) also needs --references")
    ap.add_argument("--references", action="store_true", help="look up reference metadata (needs internet)")
    ap.add_argument("--mailto", default="", help="optional e-mail for the Crossref/NCBI User-Agent")
    ap.add_argument("--hgnc", default=None, help="hgnc_complete_set.txt for section J")
    ap.add_argument("--puram-pemt-reference", default=None, help="published Puram p-EMT gene list, in order")
    ap.add_argument("--r-module", default=None, help="module to load before Rscript, e.g. R/4.4")
    ap.add_argument("--rscript", default=None, help="path to Rscript if it is not on PATH")
    ap.add_argument("--conda-prefix", action="append", default=[], help="extra conda env prefix (repeatable)")
    ap.add_argument("--shell-history", action="store_true", help="also search ~/.bash_history for download commands")
    ap.add_argument("--hash", action="store_true", help="SHA-256 of key input files (slow for big files)")
    ap.add_argument("--no-sacct", action="store_true", help="skip SLURM accounting lookups")
    ap.add_argument("--quick", action="store_true", help="skip the slow parts (methylation streaming, pan-cancer Fig. 9D)")
    ap.add_argument("--max-meth-lines", type=int, default=600000)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ctx = Ctx(args)
    codes = [c.strip().upper() for c in re.split(r"[,\s]+", args.sections) if c.strip()]
    if len(codes) == 1 and len(codes[0]) > 1:
        codes = list(codes[0])
    if args.references and "K" not in codes:
        codes.append("K")
    codes = [c for c in SECTIONS if c in codes]
    ctx.log(f"OSCC Methods verification {VERSION}; project {ctx.project}; output {ctx.out}")
    ctx.log(f"Sections: {', '.join(codes)}")
    for code in SECTIONS:
        title, checklist, fn = SECTIONS[code]
        s = Sec(ctx, code, title, checklist)
        if code not in codes:
            s.status = "SKIPPED"
            if code == "K":
                s.findings.append("Run with --references (needs internet).")
            ctx.sections.append(s)
            continue
        ctx.log(f"== {code}. {title}")
        t0 = time.time()
        try:
            fn(ctx, s)
        except Exception as e:
            s.status = "ERROR"
            s.findings.insert(0, f"{type(e).__name__}: {e}")
            s.code_block(traceback.format_exc())
            ctx.log(f"   ERROR in {code}: {e}")
        s.elapsed = time.time() - t0
        ctx.sections.append(s)
        write_report(ctx)
    write_report(ctx)
    ctx.log(f"Done. Report: {ctx.out / 'methods_verification_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
