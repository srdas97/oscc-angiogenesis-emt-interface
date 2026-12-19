#!/usr/bin/env python3
"""
OSCC Angio–EMT Manuscript Upgrade — Master Pipeline
===================================================

CHANGELOG — targeted fixes
--------------------------
1. Vectorized genome-wide Spearman correlations and BH-FDR calculation; Step 6 now
   pre-ranks and mean-centers the expression matrix once and uses a mat-vec per
   permutation. `spearman_panel()` uses the same vectorized implementation.
2. Step 6 fallback null is explicitly labeled PARTIAL / bridge-step-only; only a
   configured TCGA bridge selector is treated as a TCGA bridge-discovery permutation null.
3. Step 6 checkpoint/resume now persists and restores per-gene null-selection counts.
4. `load_expression()` now performs real orientation detection using TCGA barcodes
   and/or expected gene overlap, and fails clearly if orientation is ambiguous.
5. ESTIMATE tumor purity is optional; when absent it is derived from ESTIMATEScore
   using the Yoshihara et al. 2013 cosine formula.
6. Default Interface remains frozen-compatible z((A+E)/2), but variance imbalance is
   logged; OPTIONAL `interface_standardize_components` (default False) switches to
   z(z(A)+z(E)). OPTIONAL `interface_variance_ratio_warn` defaults to 2.0.
7. Removed hardcoded 308 and 116 traceability gaps. OPTIONAL
   `pre_external_candidate_count` and `marker_based_retained_count` may be supplied;
   otherwise the corresponding frozen files must expose the count.
8. Added NaN masking to fraction-based gene correlations and retained existing masks
   for other gene-vector correlations.
9. Step 5 random signatures now match the requested signature size exactly.
   Added CLI `--n-random` (default 1000); `--n-perm` remains Step 6 only.
10. Removed bare scorer retry-on-transpose. OPTIONAL `scorer_input_orientation`
    accepts `auto` (default), `gene_by_sample`, or `sample_by_gene`.
11. Partial-Spearman P values now use df = n - 2 - k covariates.
12. Added Matplotlib-compatible tick-label helper; Matplotlib >=3.1 is supported.
13. `--threads` is now used by the Step 6 permutation loop via ThreadPoolExecutor.
14. Removed legacy global `np.random.seed`; stochastic steps use local
    `numpy.random.default_rng` generators.
15. Step 2 dominant compartment can optionally rank by percent expressing via
    `puram_dominant_compartment_metric="pct"`; default remains `"mean"`.

16. Custom Step 6 selectors are now single-threaded by default for safety.
    OPTIONAL `selector_thread_safe` (default False) permits ThreadPoolExecutor only
    when the selector is pure/reentrant and does not mutate cfg or write shared files.
17. Added OPTIONAL `na_policy` with values `error` (default), `drop_genes`, or
    `drop_samples`. Missing-value handling is applied after numeric coercion so all
    steps share one complete gene×sample universe; dropped universes are surfaced.
18. Step 0 now reports genes/samples containing missing values before policy handling
    and writes retained gene/sample universes when a non-error policy drops anything.
19. ESTIMATE-derived TumorPurity is now clipped to [0, 1] after the Yoshihara cosine;
    out-of-range counts are logged.
20. Step 6 documents deterministic per-permutation SeedSequence behavior across
    thread counts and resume boundaries.


New OPTIONAL config keys (all preserve current behavior by default):
  interface_standardize_components: false
  interface_variance_ratio_warn: 2.0
  pre_external_candidate_count: null
  marker_based_retained_count: null
  scorer_input_orientation: "auto"
  puram_dominant_compartment_metric: "mean"
  selector_thread_safe: false
  na_policy: "error"

Implements the analysis ladder from the uploaded "OSCC upgrade code prompts":
  0) Shared setup + frozen definitions
  1) ESTIMATE / purity partial correlations
  2) Puram GSE103322 cell-source resolution + epithelial-only EMT
  3) Fraction-based deconvolution / re-residualization + Interface non-redundancy
  4) CPTAC-HNSCC RNA-seq + protein validation
  5) Signature robustness: Hallmark + leave-one-out + random null
  6) TCGA bridge-discovery permutation null

Design principles
-----------------
- Python 3.11+
- numpy seed 42 by default
- reuses YOUR existing rank-based scorer; does not silently reimplement it
- logs all thresholds
- CSV outputs under results/<step>/
- publication figures: PDF + 300 dpi PNG
- no significance-star glyphs
- no dashed statistical guide lines
- long steps support --seed, --n-perm, --threads, --checkpoint-every
- SLURM-friendly
- non-destructive: never overwrites frozen source files

IMPORTANT
---------
Several analyses require external datasets or specialized packages. This master script
expects paths to be supplied in config.json. It fails explicitly when required inputs
are missing rather than fabricating results.

For BayesPrism/InstaPrism and CPTAC, the script supports precomputed input tables
recommended for reproducibility. It also exposes hooks where site-specific loaders
can be added.

Author-facing output:
  results/00_setup/
  results/01_estimate/
  results/02_puram/
  results/03_deconvolution/
  results/04_cptac/
  results/05_signature_robustness/
  results/06_permutation/
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, rankdata, t as student_t
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_SEED = 42
_ACTIVE_LOGGER: Optional[logging.Logger] = None

@dataclass(frozen=True)
class Thresholds:
    bridge_rho: float = 0.30
    bridge_fdr: float = 0.05
    residual_rho: float = 0.20
    residual_fdr: float = 0.05
    external_rho: float = 0.20
    external_fdr: float = 0.05
    methylation_rho: float = -0.20
    methylation_fdr: float = 0.05
    mirna_rho: float = -0.20
    mirna_fdr: float = 0.05

THR = Thresholds()

def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    cfg = json.loads(p.read_text())
    cfg["_config_path"] = str(p.resolve())
    return cfg

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def setup_logging(outdir: Path, step: str) -> logging.Logger:
    global _ACTIVE_LOGGER
    logger = logging.getLogger(step)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(outdir / "run.log")
    sh = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    _ACTIVE_LOGGER = logger
    return logger

def _log_info(msg: str, *args):
    if _ACTIVE_LOGGER is not None:
        _ACTIVE_LOGGER.info(msg, *args)

def _log_warning(msg: str, *args):
    if _ACTIVE_LOGGER is not None:
        _ACTIVE_LOGGER.warning(msg, *args)
    else:
        logging.getLogger(__name__).warning(msg, *args)

def write_readme(outdir: Path, title: str, lines: Sequence[str]):
    text = [title, "=" * len(title), ""] + list(lines)
    (outdir / "README.txt").write_text("\n".join(text) + "\n")

# ---------------------------------------------------------------------
# Publication plotting
# ---------------------------------------------------------------------

def publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.5,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def set_xticks_compat(ax, ticks, labels, **kwargs):
    """Compatibility helper for Matplotlib versions where set_xticks(labels=...) differs."""
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, **kwargs)

def save_fig(fig, outdir: Path, stem: str):
    fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------------------------------------------------------------------
# Core data helpers
# ---------------------------------------------------------------------

def harmonize_tcga_barcode(x: str) -> str:
    s = str(x).strip()
    return s[:12] if s.startswith("TCGA-") and len(s) >= 12 else s

def read_gene_list(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() == ".csv":
        d = pd.read_csv(p)
        col = next((c for c in d.columns if c.lower() in {"gene","gene_symbol","symbol"}), d.columns[0])
        vals = d[col]
    else:
        vals = pd.Series([x.strip() for x in p.read_text().splitlines() if x.strip()])
    return sorted(pd.unique(vals.astype(str).str.upper()).tolist())

def _tcga_barcode_fraction(labels: Sequence[str]) -> float:
    vals = [str(x).strip() for x in labels]
    if not vals:
        return 0.0
    return float(np.mean([v.startswith("TCGA-") and len(v) >= 12 for v in vals]))

def _missingness_counts(d: pd.DataFrame) -> tuple[int, int]:
    return int(d.isna().any(axis=1).sum()), int(d.isna().any(axis=0).sum())

def load_expression(
    path: str | Path,
    expected_genes: Optional[Sequence[str]] = None,
    cfg: Optional[dict] = None,
) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    d = pd.read_csv(p, index_col=0)

    idx_labels = pd.Index(d.index.astype(str))
    col_labels = pd.Index(d.columns.astype(str))
    idx_tcga = _tcga_barcode_fraction(idx_labels)
    col_tcga = _tcga_barcode_fraction(col_labels)

    expected = set(str(g).upper() for g in (expected_genes or []))
    idx_gene_overlap = len(expected.intersection(idx_labels.str.upper())) if expected else 0
    col_gene_overlap = len(expected.intersection(col_labels.str.upper())) if expected else 0

    if idx_tcga >= 0.5 and col_tcga < 0.5:
        d = d.T
    elif col_tcga >= 0.5 and idx_tcga < 0.5:
        pass
    elif expected and col_gene_overlap > idx_gene_overlap:
        d = d.T
    elif expected and idx_gene_overlap > col_gene_overlap:
        pass
    else:
        raise ValueError(
            f"Cannot infer expression orientation for {p}: TCGA barcode fractions "
            f"(index={idx_tcga:.2f}, columns={col_tcga:.2f}) and expected-gene overlap "
            f"(index={idx_gene_overlap}, columns={col_gene_overlap}) are ambiguous."
        )

    d.index = d.index.astype(str).str.upper().str.replace(r"\.\d+$", "", regex=True)
    d.columns = [harmonize_tcga_barcode(c) for c in d.columns]
    d = d.loc[~d.index.duplicated(keep="first"), ~pd.Index(d.columns).duplicated(keep="first")]
    d = d.apply(pd.to_numeric, errors="coerce")

    na_policy = "error" if cfg is None else str(cfg.get("na_policy", "error")).lower()
    if na_policy not in {"error", "drop_genes", "drop_samples"}:
        raise ValueError("na_policy must be one of: error, drop_genes, drop_samples")

    genes_with_missing, samples_with_missing = _missingness_counts(d)
    if genes_with_missing or samples_with_missing:
        if na_policy == "error":
            raise ValueError(
                f"Expression matrix {p} contains missing values after numeric coercion: "
                f"{genes_with_missing} genes with >=1 NaN and "
                f"{samples_with_missing} samples with >=1 NaN. "
                "Set optional na_policy='drop_genes' or 'drop_samples' only if that "
                "complete-case universe is scientifically intended."
            )
        if na_policy == "drop_genes":
            before = d.shape[0]
            d = d.dropna(axis=0, how="any")
            dropped = before - d.shape[0]
            _log_warning(
                "na_policy=drop_genes removed %d genes from %s to enforce one complete "
                "gene×sample universe across all steps.",
                dropped, p,
            )
        elif na_policy == "drop_samples":
            before = d.shape[1]
            d = d.dropna(axis=1, how="any")
            dropped = before - d.shape[1]
            _log_warning(
                "na_policy=drop_samples removed %d samples from %s to enforce one complete "
                "gene×sample universe across all steps.",
                dropped, p,
            )

    post_genes_missing, post_samples_missing = _missingness_counts(d)
    if post_genes_missing or post_samples_missing:
        raise RuntimeError(
            "na_policy failed to produce a complete expression matrix; refusing to continue."
        )
    return d

def _raw_expression_missingness(
    path: str | Path,
    expected_genes: Optional[Sequence[str]] = None,
) -> tuple[int, int]:
    """Inspect missingness after orientation and numeric coercion, before na_policy."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    d = pd.read_csv(p, index_col=0)

    idx_labels = pd.Index(d.index.astype(str))
    col_labels = pd.Index(d.columns.astype(str))
    idx_tcga = _tcga_barcode_fraction(idx_labels)
    col_tcga = _tcga_barcode_fraction(col_labels)

    expected = set(str(g).upper() for g in (expected_genes or []))
    idx_gene_overlap = len(expected.intersection(idx_labels.str.upper())) if expected else 0
    col_gene_overlap = len(expected.intersection(col_labels.str.upper())) if expected else 0

    if idx_tcga >= 0.5 and col_tcga < 0.5:
        d = d.T
    elif col_tcga >= 0.5 and idx_tcga < 0.5:
        pass
    elif expected and col_gene_overlap > idx_gene_overlap:
        d = d.T
    elif expected and idx_gene_overlap > col_gene_overlap:
        pass
    else:
        raise ValueError(f"Cannot infer expression orientation for missingness audit of {p}.")

    d = d.apply(pd.to_numeric, errors="coerce")
    return _missingness_counts(d)

def _orientation_genes(cfg: dict) -> list[str]:
    genes = []
    for key in ("angio_signature", "emt_signature"):
        if cfg.get(key) and Path(cfg[key]).exists():
            genes.extend(read_gene_list(cfg[key]))
    return sorted(set(genes))

def load_clinical(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    d = pd.read_csv(p)
    id_col = next((c for c in d.columns if c.lower() in {
        "patient","patient_id","bcr_patient_barcode","submitter_id","case_submitter_id"
    }), d.columns[0])
    d["patient_id"] = d[id_col].map(harmonize_tcga_barcode)
    return d.drop_duplicates("patient_id")

def load_rank_scorer(cfg: dict):
    """
    Import the user's existing scorer.

    config keys:
      scorer_module_path: /abs/path/to/module.py   OR
      scorer_module_name: python.import.name
      scorer_function: function name

    Expected function contract:
      score = scorer(expr_gene_by_sample, gene_list)
    returning Series/array indexed to samples, OR
      score = scorer(expr_sample_by_gene, gene_list)

    If your scorer has a different signature, wrap it in a small adapter module
    and point scorer_function to the adapter.
    """
    fn_name = cfg.get("scorer_function")
    if not fn_name:
        raise ValueError("config.json must define scorer_function")

    if cfg.get("scorer_module_path"):
        mp = Path(cfg["scorer_module_path"])
        spec = importlib.util.spec_from_file_location("oscc_user_scorer", mp)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    elif cfg.get("scorer_module_name"):
        mod = importlib.import_module(cfg["scorer_module_name"])
    else:
        raise ValueError("Define scorer_module_path or scorer_module_name")

    if not hasattr(mod, fn_name):
        raise AttributeError(f"{fn_name} not found in scorer module")
    scorer = getattr(mod, fn_name)
    orientation = cfg.get("scorer_input_orientation", "auto")
    if orientation not in {"auto", "gene_by_sample", "sample_by_gene"}:
        raise ValueError("scorer_input_orientation must be auto, gene_by_sample, or sample_by_gene")
    try:
        setattr(scorer, "_oscc_input_orientation", orientation)
    except Exception:
        pass
    return scorer

def _normalize_scorer_output(out, expr: pd.DataFrame, orientation_used: str) -> tuple[Optional[pd.Series], str]:
    if isinstance(out, pd.Series):
        s = out.copy()
    elif isinstance(out, pd.DataFrame):
        if out.shape[1] == 1:
            s = out.iloc[:, 0].copy()
        elif out.shape[0] == 1:
            s = out.iloc[0, :].copy()
        else:
            return None, f"DataFrame shape {out.shape} is not a one-dimensional score"
    else:
        arr = np.asarray(out).reshape(-1)
        if len(arr) == expr.shape[1]:
            s = pd.Series(arr, index=expr.columns)
        elif len(arr) == expr.shape[0]:
            return None, (
                f"output length {len(arr)} matches gene count, not sample count; "
                f"orientation {orientation_used} is likely wrong"
            )
        else:
            return None, (
                f"output length {len(arr)} matches neither samples ({expr.shape[1]}) "
                f"nor genes ({expr.shape[0]})"
            )

    s.index = s.index.astype(str)
    sample_overlap = len(pd.Index(expr.columns).intersection(pd.Index(s.index)))
    gene_overlap = len(pd.Index(expr.index).intersection(pd.Index(s.index).str.upper()))
    if sample_overlap == 0 and len(s) == expr.shape[1]:
        s.index = expr.columns
    elif gene_overlap > sample_overlap and len(s) == expr.shape[0]:
        return None, "score index aligns to genes rather than samples"
    elif len(s) != expr.shape[1]:
        return None, f"score length {len(s)} does not match sample count {expr.shape[1]}"
    return pd.to_numeric(s.reindex(expr.columns), errors="coerce"), ""

def _call_scorer(scorer, expr: pd.DataFrame, genes: Sequence[str]) -> pd.Series:
    genes = [g for g in genes if g in expr.index]
    if len(genes) == 0:
        raise ValueError("No signature genes found in expression matrix")

    orientation = getattr(scorer, "_oscc_input_orientation", "auto")
    orientations = [orientation] if orientation != "auto" else ["gene_by_sample", "sample_by_gene"]
    first_mismatch = None

    for i, orient in enumerate(orientations):
        inp = expr if orient == "gene_by_sample" else expr.T
        try:
            out = scorer(inp, genes)
        except Exception as exc:
            raise RuntimeError(
                f"Rank scorer failed for {orient} input. Automatic retry after a scorer "
                "exception is disabled because it can mask real scorer bugs. Set optional "
                "scorer_input_orientation if the scorer expects the opposite orientation."
            ) from exc

        s, reason = _normalize_scorer_output(out, expr, orient)
        if s is not None:
            return s
        if orientation == "auto" and i == 0:
            first_mismatch = reason
            continue
        raise ValueError(f"Rank scorer output is incompatible with {orient}: {reason}")

    raise ValueError(
        "Unable to infer scorer orientation from output. "
        f"First orientation mismatch: {first_mismatch}"
    )

def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * np.nan

def score_programs(expr: pd.DataFrame, cfg: dict, emt_override: Optional[Sequence[str]] = None,
                   angio_override: Optional[Sequence[str]] = None) -> pd.DataFrame:
    scorer = load_rank_scorer(cfg)
    angio = read_gene_list(cfg["angio_signature"]) if angio_override is None else list(angio_override)
    emt = read_gene_list(cfg["emt_signature"]) if emt_override is None else list(emt_override)
    A = _call_scorer(scorer, expr, angio)
    E = _call_scorer(scorer, expr, emt)
    var_A = float(A.var(ddof=0))
    var_E = float(E.var(ddof=0))
    smaller = min(var_A, var_E)
    variance_ratio = max(var_A, var_E) / smaller if smaller > 0 else np.inf
    _log_info("Program-score variance: Angiogenesis=%.6g, EMT=%.6g, ratio=%.3f",
              var_A, var_E, variance_ratio)
    warn_at = float(cfg.get("interface_variance_ratio_warn", 2.0))
    if variance_ratio > warn_at:
        _log_warning(
            "Angiogenesis/EMT score variances differ by %.3fx. Frozen-compatible Interface "
            "is variance-weighted unless interface_standardize_components=true.",
            variance_ratio,
        )
    if bool(cfg.get("interface_standardize_components", False)):
        I = zscore(zscore(A) + zscore(E))
    else:
        I = zscore((A + E) / 2.0)
    return pd.DataFrame({"Angiogenesis": A, "EMT": E, "Interface": I})

def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out

def rank_residual(values: pd.Series, covars: pd.DataFrame) -> pd.Series:
    idx = values.dropna().index.intersection(covars.dropna().index)
    y = rankdata(values.loc[idx].values)
    X = np.column_stack([rankdata(covars.loc[idx, c].values) for c in covars.columns])
    model = LinearRegression().fit(X, y)
    resid = y - model.predict(X)
    return pd.Series(resid, index=idx)

def partial_spearman(x: pd.Series, y: pd.Series, covars: pd.DataFrame) -> tuple[float, float, int]:
    idx = x.dropna().index.intersection(y.dropna().index).intersection(covars.dropna().index)
    k = covars.shape[1]
    if len(idx) < max(10, k + 3):
        return np.nan, np.nan, len(idx)
    rx = rank_residual(x.loc[idx], covars.loc[idx])
    ry = rank_residual(y.loc[idx], covars.loc[idx])
    rho = float(np.corrcoef(rx.values, ry.values)[0, 1])
    df = len(idx) - 2 - k
    if df <= 0 or not np.isfinite(rho):
        return rho, np.nan, len(idx)
    rho_clip = np.clip(rho, -1 + 1e-15, 1 - 1e-15)
    t_stat = rho_clip * math.sqrt(df / max(1e-30, 1.0 - rho_clip**2))
    p = 2.0 * student_t.sf(abs(t_stat), df)
    return rho, float(p), len(idx)

def _rho_p_from_centered(Rc: np.ndarray, row_ss: np.ndarray, rs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    score_ss = float(np.dot(rs, rs))
    denom = np.sqrt(row_ss * score_ss)
    rho = np.divide(Rc @ rs, denom, out=np.full(Rc.shape[0], np.nan), where=denom > 0)
    n = Rc.shape[1]
    rho_clip = np.clip(rho, -1 + 1e-15, 1 - 1e-15)
    t_stat = rho_clip * np.sqrt((n - 2) / np.maximum(1e-30, 1.0 - rho_clip**2))
    p = 2.0 * student_t.sf(np.abs(t_stat), df=n - 2)
    p[~np.isfinite(rho)] = np.nan
    return rho, p

def _prepare_complete_spearman_cache(expr: pd.DataFrame, sample_index: Sequence[str]) -> dict:
    idx = pd.Index(sample_index)
    sub = expr.loc[:, idx]
    if sub.isna().any().any():
        n_missing = int(sub.isna().sum().sum())
        raise ValueError(
            "Step 6 single-mat-vec Spearman cache requires complete expression values "
            f"across the matched genome-by-sample matrix; found {n_missing} missing values. "
            "Resolve missingness upstream rather than silently changing the genome-wide FDR universe."
        )
    R = sub.rank(axis=1, method="average").to_numpy(dtype=float)
    Rc = R - R.mean(axis=1, keepdims=True)
    row_ss = np.einsum("ij,ij->i", Rc, Rc)
    return {"genes": sub.index.to_numpy(), "samples": idx, "Rc": Rc, "row_ss": row_ss}

def _spearman_from_complete_cache(cache: dict, score: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(score.reindex(cache["samples"]), errors="coerce")
    if s.isna().any():
        raise ValueError("Score vector contains missing values in complete-cache Spearman calculation")
    rs = rankdata(s.to_numpy(dtype=float), method="average")
    rs = rs - rs.mean()
    rho, p = _rho_p_from_centered(cache["Rc"], cache["row_ss"], rs)
    d = pd.DataFrame({"Gene": cache["genes"], "rho": rho, "p": p, "n": len(s)})
    d["FDR"] = bh_fdr(d["p"])
    return d

def spearman_panel(expr: pd.DataFrame, score: pd.Series, genes: Sequence[str]) -> pd.DataFrame:
    requested = [g for g in genes if g in expr.index]
    if not requested:
        return pd.DataFrame(columns=["Gene", "rho", "p", "n", "FDR"])

    common_samples = score.dropna().index.intersection(expr.columns)
    if len(common_samples) < 10:
        return pd.DataFrame(columns=["Gene", "rho", "p", "n", "FDR"])

    sub = expr.loc[requested, common_samples]
    s = pd.to_numeric(score.loc[common_samples], errors="coerce")
    valid_score = s.notna()
    sub = sub.loc[:, valid_score]
    s = s.loc[valid_score]

    rows = []
    masks = {}
    finite = sub.notna().to_numpy()
    for i, mask in enumerate(finite):
        key = np.packbits(mask).tobytes()
        masks.setdefault(key, []).append(i)

    values = sub.to_numpy(dtype=float)
    score_values = s.to_numpy(dtype=float)
    for inds in masks.values():
        mask = finite[inds[0]]
        n = int(mask.sum())
        if n < 10:
            continue
        rs = rankdata(score_values[mask], method="average")
        rs = rs - rs.mean()

        block = values[np.asarray(inds)][:, mask]
        R = pd.DataFrame(block).rank(axis=1, method="average").to_numpy(dtype=float)
        Rc = R - R.mean(axis=1, keepdims=True)
        row_ss = np.einsum("ij,ij->i", Rc, Rc)
        rho, p = _rho_p_from_centered(Rc, row_ss, rs)
        for local_i, row_i in enumerate(inds):
            rows.append((requested[row_i], rho[local_i], p[local_i], n))

    d = pd.DataFrame(rows, columns=["Gene", "rho", "p", "n"])
    if len(d):
        d["FDR"] = bh_fdr(d["p"])
    return d

def candidate_funnel(cfg: dict) -> dict:
    """
    One traceable definition of the frozen funnel.
    """
    if cfg.get("pre_external_candidates"):
        pre_external_n = len(read_gene_list(cfg["pre_external_candidates"]))
    elif cfg.get("pre_external_candidate_count") is not None:
        pre_external_n = int(cfg["pre_external_candidate_count"])
    else:
        raise ValueError(
            "candidate_funnel requires pre_external_candidates or optional "
            "pre_external_candidate_count; refusing to use a hardcoded fallback."
        )
    return {
        "bridge_genes": len(read_gene_list(cfg["bridge_genes"])),
        "pre_external_candidates": pre_external_n,
        "frozen_external_candidates": len(read_gene_list(cfg["frozen_146"])),
        "focused_candidates": len(read_gene_list(cfg["focused_10"])),
    }

# ---------------------------------------------------------------------
# Step 0
# ---------------------------------------------------------------------

def step0(cfg: dict, args):
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "00_setup")
    log = setup_logging(out, "00_setup")
    raw_genes_with_missing, raw_samples_with_missing = _raw_expression_missingness(
        cfg["tcga_expression"], _orientation_genes(cfg)
    )
    expr = load_expression(cfg["tcga_expression"], _orientation_genes(cfg), cfg)
    clinical = load_clinical(cfg["tcga_clinical"])
    scores = score_programs(expr, cfg)
    scores.to_csv(out / "tcga_program_scores.csv")

    summary = {
        "expression_shape_genes_by_samples": list(expr.shape),
        "genes_with_missing": raw_genes_with_missing,
        "samples_with_missing": raw_samples_with_missing,
        "na_policy": str(cfg.get("na_policy", "error")).lower(),
        "clinical_unique_patients": int(clinical["patient_id"].nunique()),
        "angio_signature_n": len(read_gene_list(cfg["angio_signature"])),
        "emt_signature_n": len(read_gene_list(cfg["emt_signature"])),
        **candidate_funnel(cfg),
        "thresholds": THR.__dict__,
    }
    if summary["na_policy"] != "error" and (
        raw_genes_with_missing > 0 or raw_samples_with_missing > 0
    ):
        (out / "gene_universe.txt").write_text("\n".join(map(str, expr.index)) + "\n")
        (out / "sample_universe.txt").write_text("\n".join(map(str, expr.columns)) + "\n")

    (out / "reproducibility_summary.json").write_text(json.dumps(summary, indent=2))
    write_readme(
        out,
        "Step 0 — shared setup",
        [
            json.dumps(summary, indent=2),
            f"Missingness before na_policy: genes={raw_genes_with_missing}, samples={raw_samples_with_missing}",
            "Program scores saved to tcga_program_scores.csv",
        ],
    )
    log.info("Startup summary: %s", json.dumps(summary))
    return summary

# ---------------------------------------------------------------------
# Step 1: ESTIMATE / purity partial correlations
# ---------------------------------------------------------------------

def _read_estimate(path: str | Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    id_col = next((c for c in d.columns if c.lower() in {"sample","sample_id","patient","patient_id","barcode"}),
                  d.columns[0])
    d["patient_id"] = d[id_col].map(harmonize_tcga_barcode)
    wanted_map = {}
    for c in d.columns:
        n = c.lower().replace("_","")
        if "stromal" in n:
            wanted_map[c] = "StromalScore"
        elif "immune" in n:
            wanted_map[c] = "ImmuneScore"
        elif "estimatescore" in n:
            wanted_map[c] = "ESTIMATEScore"
        elif "purity" in n:
            wanted_map[c] = "TumorPurity"
    d = d.rename(columns=wanted_map)
    req = ["StromalScore","ImmuneScore"]
    for c in req:
        if c not in d:
            raise ValueError(f"ESTIMATE table missing required column: {c}")
    if "TumorPurity" not in d:
        if "ESTIMATEScore" in d:
            derived_purity = np.cos(
                0.6049872018 + 0.0001467884 * pd.to_numeric(d["ESTIMATEScore"], errors="coerce")
            )
            outside = derived_purity.notna() & ((derived_purity < 0.0) | (derived_purity > 1.0))
            n_outside = int(outside.sum())
            if n_outside:
                _log_warning(
                    "Derived ESTIMATE TumorPurity had %d samples outside [0, 1]; values "
                    "were clipped to the valid interval.",
                    n_outside,
                )
            # Yoshihara et al. 2013 ESTIMATE purity transform.
            # Verify constants against the exact ESTIMATE implementation/version used.
            d["TumorPurity"] = derived_purity.clip(lower=0.0, upper=1.0)
        else:
            raise ValueError(
                "ESTIMATE table contains neither TumorPurity nor ESTIMATEScore; "
                "tumor purity cannot be derived."
            )
    return d.set_index("patient_id")

def _partial_candidate(expr, scores, candidates, covars):
    rows = []
    for g in candidates:
        if g not in expr.index:
            continue
        gene = expr.loc[g]
        ra, pa, na = partial_spearman(gene, scores["Angiogenesis"], covars)
        re, pe, ne = partial_spearman(gene, scores["EMT"], covars)
        rows.append((g,ra,pa,na,re,pe,ne))
    d = pd.DataFrame(rows, columns=["Gene","rho_A","p_A","n_A","rho_E","p_E","n_E"])
    if len(d):
        d["FDR_A"] = bh_fdr(d["p_A"])
        d["FDR_E"] = bh_fdr(d["p_E"])
        d["retained_dual"] = (
            (d["rho_A"] >= THR.residual_rho) &
            (d["rho_E"] >= THR.residual_rho) &
            (d["FDR_A"] < THR.residual_fdr) &
            (d["FDR_E"] < THR.residual_fdr)
        )
    return d

def step1(cfg: dict, args):
    publication_style()
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "01_estimate")
    log = setup_logging(out, "01_estimate")

    expr = load_expression(cfg["tcga_expression"], _orientation_genes(cfg), cfg)
    scores = score_programs(expr, cfg)
    est = _read_estimate(cfg["estimate_scores"])
    common = scores.index.intersection(est.index)
    scores, est = scores.loc[common], est.loc[common]

    raw_rho, raw_p = spearmanr(scores["Angiogenesis"], scores["EMT"])
    rows = [{"model":"raw", "rho":raw_rho, "p":raw_p, "n":len(common), "retention_fraction":1.0}]

    for name, cols in [
        ("purity", ["TumorPurity"]),
        ("stromal_immune", ["StromalScore","ImmuneScore"]),
        ("purity_stromal_immune", ["TumorPurity","StromalScore","ImmuneScore"]),
    ]:
        r,p,n = partial_spearman(scores["Angiogenesis"], scores["EMT"], est[cols])
        rows.append({"model":name,"rho":r,"p":p,"n":n,
                     "retention_fraction": r/raw_rho if raw_rho else np.nan})

    coupling = pd.DataFrame(rows)
    coupling.to_csv(out / "raw_vs_partial_coupling.csv", index=False)

    cands = read_gene_list(cfg["frozen_146"])
    for name, cols in [
        ("purity_only", ["TumorPurity"]),
        ("purity_marker_adjusted", ["TumorPurity","StromalScore","ImmuneScore"]),
    ]:
        d = _partial_candidate(expr, scores, cands, est[cols])
        d.to_csv(out / f"candidate_{name}_partial_correlations.csv", index=False)
        log.info("%s retained %d/%d", name, int(d["retained_dual"].sum()), len(d))

    # Figure A: scatter colored by purity
    fig, ax = plt.subplots(figsize=(6.2,5.3))
    clean_ax(ax)
    sc = ax.scatter(scores["Angiogenesis"], scores["EMT"], c=est["TumorPurity"],
                    cmap="viridis", s=20, alpha=.8, edgecolors="none")
    ax.set_xlabel("Angiogenesis score")
    ax.set_ylabel("EMT score")
    ax.set_title("Angiogenesis–EMT coupling across TCGA-OSCC")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Estimated tumor purity")
    save_fig(fig, out, "Fig01A_angio_emt_by_purity")

    # Figure B: rho retention
    fig, ax = plt.subplots(figsize=(6.4,4.8))
    clean_ax(ax)
    plot = coupling.set_index("model")["rho"]
    x = np.arange(len(plot))
    ax.bar(x, plot.values, color=["0.55","0.65","0.72","0.80"])
    set_xticks_compat(ax, x, ["Raw","Purity","Stromal+\nimmune","Purity+\nstromal+immune"])
    ax.set_ylabel("Spearman / partial Spearman ρ")
    ax.set_title("Angiogenesis–EMT coupling before and after composition adjustment")
    for i,v in enumerate(plot.values):
        ax.text(i, v + .02*np.sign(v if v != 0 else 1), f"{v:.2f}", ha="center", va="bottom")
    save_fig(fig, out, "Fig01B_coupling_retention")

    write_readme(out, "Step 1 — ESTIMATE partial correlations",
                 [f"Raw rho={raw_rho:.4f}", "See CSVs for purity-adjusted candidate retention."])
    return coupling

# ---------------------------------------------------------------------
# Step 2: Puram GSE103322
# ---------------------------------------------------------------------

def _load_puram(cfg):
    expr = pd.read_csv(cfg["puram_expression"], index_col=0)
    expr.index = expr.index.astype(str).str.upper().str.replace(r"\.\d+$","",regex=True)
    meta = pd.read_csv(cfg["puram_metadata"])
    cell_col = cfg.get("puram_cell_id_column", meta.columns[0])
    meta = meta.set_index(cell_col)
    common = expr.columns.intersection(meta.index)
    if len(common) == 0 and len(expr.index.intersection(meta.index)) > 0:
        expr = expr.T
        common = expr.columns.intersection(meta.index)
    expr = expr.loc[:, common]
    meta = meta.loc[common]
    return expr, meta

def step2(cfg: dict, args):
    publication_style()
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "02_puram")
    log = setup_logging(out, "02_puram")
    expr_sc, meta = _load_puram(cfg)

    type_col = cfg.get("puram_cell_type_column", "cell_type")
    malignant_col = cfg.get("puram_malignant_column", "malignant")
    if type_col not in meta.columns:
        raise ValueError(f"Puram metadata missing {type_col}")

    focus = sorted(set(
        ["OSMR","MICAL2","LHFPL2"] +
        read_gene_list(cfg["focused_10"]) +
        read_gene_list(cfg["frozen_146"])
    ))
    rows = []
    for g in focus:
        if g not in expr_sc.index:
            continue
        for cell_type, idx in meta.groupby(type_col).groups.items():
            vals = pd.to_numeric(expr_sc.loc[g, idx], errors="coerce")
            rows.append({
                "Gene":g, "Compartment":cell_type,
                "MeanExpression":vals.mean(),
                "PctExpressing":100*(vals>0).mean(),
                "Ncells":len(vals)
            })
    tab = pd.DataFrame(rows)
    # Dominant compartment; default preserves mean-expression ranking.
    dominant_metric = str(cfg.get("puram_dominant_compartment_metric", "mean")).lower()
    if dominant_metric not in {"mean", "pct"}:
        raise ValueError("puram_dominant_compartment_metric must be 'mean' or 'pct'")
    sort_cols = (
        ["Gene", "PctExpressing", "MeanExpression"]
        if dominant_metric == "pct"
        else ["Gene", "MeanExpression", "PctExpressing"]
    )
    dom = (
        tab.sort_values(sort_cols, ascending=[True,False,False])
           .drop_duplicates("Gene")
           [["Gene","Compartment","MeanExpression","PctExpressing"]]
           .rename(columns={"Compartment":"DominantCompartment",
                            "MeanExpression":"DominantMeanExpression",
                            "PctExpressing":"DominantPctExpressing"})
    )
    tab = tab.merge(dom, on="Gene", how="left")
    tab.to_csv(out / "candidate_compartment_expression.csv", index=False)
    dom.to_csv(out / "candidate_dominant_compartment.csv", index=False)

    # Epithelial-only EMT: intersect original EMT signature with genes expressed
    # and variable in malignant cells. We use authors' malignant labels, no re-clustering.
    if malignant_col not in meta.columns:
        raise ValueError(f"Puram metadata missing malignant label column: {malignant_col}")
    malignant_mask = meta[malignant_col].astype(str).str.lower().isin(["true","1","yes","malignant"])
    mal_cells = meta.index[malignant_mask]
    if len(mal_cells) == 0:
        raise ValueError("No malignant cells identified from configured malignant column")

    orig_emt = read_gene_list(cfg["emt_signature"])
    epithelial_emt = []
    for g in orig_emt:
        if g not in expr_sc.index:
            continue
        vals = pd.to_numeric(expr_sc.loc[g, mal_cells], errors="coerce")
        if (vals > 0).mean() >= cfg.get("puram_min_pct_expressing", 0.10) and vals.var() > 0:
            epithelial_emt.append(g)
    pd.DataFrame({"Gene":epithelial_emt}).to_csv(out / "epithelial_only_emt_signature.csv", index=False)

    bulk = load_expression(cfg["tcga_expression"], _orientation_genes(cfg), cfg)
    original_scores = score_programs(bulk, cfg)
    epithelial_scores = score_programs(bulk, cfg, emt_override=epithelial_emt)
    r0,p0 = spearmanr(original_scores["Angiogenesis"], original_scores["EMT"])
    r1,p1 = spearmanr(epithelial_scores["Angiogenesis"], epithelial_scores["EMT"])
    comp = pd.DataFrame([
        {"EMT_definition":"original_20_gene","rho":r0,"p":p0,"n_genes":len(orig_emt)},
        {"EMT_definition":"epithelial_restricted","rho":r1,"p":p1,"n_genes":len(epithelial_emt)},
    ])
    comp["retention_fraction"] = comp["rho"] / r0
    comp.to_csv(out / "epithelial_only_coupling_comparison.csv", index=False)

    # Focused dot heatmap
    core = [g for g in ["OSMR","MICAL2","LHFPL2"] + read_gene_list(cfg["focused_10"]) if g in tab["Gene"].unique()]
    z = tab[tab["Gene"].isin(core)].copy()
    mean_mat = z.pivot_table(index="Gene", columns="Compartment", values="MeanExpression")
    pct_mat = z.pivot_table(index="Gene", columns="Compartment", values="PctExpressing")
    fig, ax = plt.subplots(figsize=(max(7, .9*mean_mat.shape[1]+4), max(4.5, .45*mean_mat.shape[0]+2)))
    clean_ax(ax)
    vals = mean_mat.to_numpy(float)
    finite = vals[np.isfinite(vals)]
    vmax = np.nanpercentile(finite, 95) if len(finite) else 1.0
    for i,g in enumerate(mean_mat.index):
        for j,c in enumerate(mean_mat.columns):
            m = mean_mat.loc[g,c]
            pct = pct_mat.loc[g,c] if c in pct_mat.columns else 0
            if pd.notna(m):
                ax.scatter(j,i,s=15+2.0*pct,c=[[min(m/vmax,1),0.45,0.25]],edgecolor="black",linewidth=.25)
    set_xticks_compat(ax, range(len(mean_mat.columns)), mean_mat.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(mean_mat.index)), mean_mat.index)
    ax.set_title("Cell-source resolution of focused Angio–EMT candidates")
    ax.set_xlabel("Puram annotated compartment")
    ax.set_ylabel("Candidate gene")
    save_fig(fig, out, "Fig02_candidate_compartment_dotplot")

    write_readme(out, "Step 2 — Puram cell-source resolution",
                 [f"Malignant cells used: {len(mal_cells)}",
                  f"Epithelial-restricted EMT genes: {len(epithelial_emt)}",
                  f"Original coupling rho={r0:.4f}; epithelial-restricted rho={r1:.4f}"])
    return comp

# ---------------------------------------------------------------------
# Step 3: fraction-based deconvolution + non-redundancy
# ---------------------------------------------------------------------

def _load_fraction_table(path):
    d = pd.read_csv(path)
    id_col = next((c for c in d.columns if c.lower() in {"sample","sample_id","patient","patient_id","barcode"}),
                  d.columns[0])
    d["patient_id"] = d[id_col].map(harmonize_tcga_barcode)
    d = d.set_index("patient_id")
    numeric = d.select_dtypes(include=[np.number])
    return numeric

def _dual_residual_by_fractions(expr, scores, cands, fractions):
    idx = scores.index.intersection(fractions.index)
    covars = fractions.loc[idx]
    A_res = rank_residual(scores.loc[idx,"Angiogenesis"], covars)
    E_res = rank_residual(scores.loc[idx,"EMT"], covars)
    rows = []
    for g in cands:
        if g not in expr.index:
            continue
        x = pd.to_numeric(expr.loc[g, idx], errors="coerce")
        xa = x.reindex(A_res.index)
        oka = xa.notna() & A_res.notna()
        xe = x.reindex(E_res.index)
        oke = xe.notna() & E_res.notna()
        rrA,pA = spearmanr(xa[oka], A_res[oka]) if oka.sum() >= 10 else (np.nan, np.nan)
        rrE,pE = spearmanr(xe[oke], E_res[oke]) if oke.sum() >= 10 else (np.nan, np.nan)
        rows.append((g,rrA,pA,rrE,pE))
    d = pd.DataFrame(rows, columns=["Gene","rho_A_resid","p_A_resid","rho_E_resid","p_E_resid"])
    d["FDR_A"] = bh_fdr(d["p_A_resid"])
    d["FDR_E"] = bh_fdr(d["p_E_resid"])
    d["retained_fraction_adjusted"] = (
        (d["rho_A_resid"] >= THR.residual_rho) &
        (d["rho_E_resid"] >= THR.residual_rho) &
        (d["FDR_A"] < THR.residual_fdr) &
        (d["FDR_E"] < THR.residual_fdr)
    )
    return d, A_res, E_res

def _marker_based_retained_count(cfg: dict) -> int:
    if cfg.get("marker_based_retained_count") is not None:
        return int(cfg["marker_based_retained_count"])
    path = cfg.get("tme_supported_genes")
    if not path or not Path(path).exists():
        raise ValueError(
            "Step 3 figure requires optional marker_based_retained_count or a readable "
            "tme_supported_genes frozen CSV with a retained/support flag."
        )
    d = pd.read_csv(path)
    flag_cols = [
        c for c in d.columns
        if any(token in c.lower() for token in ("retained", "dual_residual_support", "tme_robust", "support"))
    ]
    for c in flag_cols:
        s = d[c]
        if pd.api.types.is_bool_dtype(s):
            return int(s.sum())
        vals = s.astype(str).str.lower()
        if vals.isin(["true","false","1","0","yes","no"]).all():
            return int(vals.isin(["true","1","yes"]).sum())
    if d.shape[1] == 1:
        return int(d.iloc[:,0].dropna().nunique())
    raise ValueError(
        f"Could not infer marker-based retained count from {path}; set optional "
        "marker_based_retained_count explicitly."
    )

def step3(cfg: dict, args):
    publication_style()
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "03_deconvolution")
    log = setup_logging(out, "03_deconvolution")
    if not cfg.get("deconvolved_fractions"):
        raise ValueError(
            "Step 3 requires config['deconvolved_fractions'] pointing to a BayesPrism/"
            "InstaPrism fraction CSV. This master deliberately does not fake BayesPrism in Python."
        )
    fractions = _load_fraction_table(cfg["deconvolved_fractions"])
    expr = load_expression(cfg["tcga_expression"], _orientation_genes(cfg), cfg)
    scores = score_programs(expr, cfg)
    cands = read_gene_list(cfg["frozen_146"])
    d, Ares, Eres = _dual_residual_by_fractions(expr, scores, cands, fractions)
    d.to_csv(out / "fraction_adjusted_candidate_retention.csv", index=False)

    # sanity check with ESTIMATE purity
    est = _read_estimate(cfg["estimate_scores"])
    common = fractions.index.intersection(est.index)
    sanity = []
    for c in fractions.columns:
        rho,p = spearmanr(fractions.loc[common,c], est.loc[common,"TumorPurity"])
        sanity.append((c,rho,p))
    pd.DataFrame(sanity, columns=["Fraction","rho_vs_ESTIMATE_purity","p"]).to_csv(
        out / "fraction_vs_estimate_purity.csv", index=False
    )

    # Interface vs purity vs p-EMT
    if not cfg.get("puram_pemt_score_tcga"):
        raise ValueError("Step 3 requires Puram p-EMT score on TCGA in config['puram_pemt_score_tcga']")
    pemt = pd.read_csv(cfg["puram_pemt_score_tcga"])
    id_col = next((c for c in pemt.columns if c.lower() in {"sample","sample_id","patient","patient_id","barcode"}),
                  pemt.columns[0])
    score_col = next((c for c in pemt.columns if c.lower() not in {id_col.lower()}), pemt.columns[-1])
    pemt.index = pemt[id_col].map(harmonize_tcga_barcode)
    pemt_s = pd.to_numeric(pemt[score_col], errors="coerce")

    idx = scores.index.intersection(est.index).intersection(pemt_s.index)
    xI = scores.loc[idx,"Interface"]
    purity = est.loc[idx,"TumorPurity"]
    xp = pemt_s.loc[idx]

    pair_rows = []
    for a_name,a in [("Interface",xI),("Purity",purity),("pEMT",xp)]:
        for b_name,b in [("Interface",xI),("Purity",purity),("pEMT",xp)]:
            if a_name < b_name:
                rho,p = spearmanr(a,b)
                pair_rows.append((a_name,b_name,rho,p))
    # partials
    r_ip,p_ip,n_ip = partial_spearman(xI,xp,pd.DataFrame({"Purity":purity}))
    r_iq,p_iq,n_iq = partial_spearman(xI,purity,pd.DataFrame({"pEMT":xp}))
    nonred = pd.DataFrame(pair_rows, columns=["A","B","rho","p"])
    partials = pd.DataFrame([
        {"comparison":"Interface~pEMT | Purity","rho":r_ip,"p":p_ip,"n":n_ip},
        {"comparison":"Interface~Purity | pEMT","rho":r_iq,"p":p_iq,"n":n_iq},
    ])
    nonred.to_csv(out / "interface_purity_pemt_pairwise.csv", index=False)
    partials.to_csv(out / "interface_purity_pemt_partial.csv", index=False)

    # Figure: retained count
    retained = int(d["retained_fraction_adjusted"].sum())
    marker_based_retained = _marker_based_retained_count(cfg)
    fig, ax = plt.subplots(figsize=(5.4,4.7))
    clean_ax(ax)
    counts_to_plot = [marker_based_retained, retained]
    ax.bar(["Marker-based\nmanuscript","Fraction-adjusted"], counts_to_plot, color=["0.7","0.45"])
    ax.set_ylabel("Frozen primary candidates retained")
    ax.set_title("TME-robust retention after fraction adjustment")
    for i,v in enumerate(counts_to_plot):
        ax.text(i,v+2,str(v),ha="center")
    save_fig(fig,out,"Fig03_fraction_adjusted_retention")

    write_readme(out, "Step 3 — fraction-based deconvolution",
                 [f"Fraction-adjusted retained candidates: {retained}/{len(d)}",
                  "Interpret as fraction-adjusted, not cell-intrinsic."])
    return d

# ---------------------------------------------------------------------
# Step 4: CPTAC validation
# ---------------------------------------------------------------------

def step4(cfg: dict, args):
    publication_style()
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "04_cptac")
    log = setup_logging(out, "04_cptac")

    # For reproducibility across package/API changes, master expects exported CSVs.
    # A separate optional downloader can be written once exact local CPTAC API is confirmed.
    req = ["cptac_expression","cptac_clinical"]
    for k in req:
        if not cfg.get(k):
            raise ValueError(f"Step 4 requires config['{k}']")
    expr = load_expression(cfg["cptac_expression"], _orientation_genes(cfg), cfg)
    clinical = pd.read_csv(cfg["cptac_clinical"])
    scores = score_programs(expr, cfg)

    rho,p = spearmanr(scores["Angiogenesis"], scores["EMT"])
    pd.DataFrame([{"rho":rho,"p":p,"n":len(scores)}]).to_csv(out/"cptac_coupling.csv",index=False)

    cands = read_gene_list(cfg["frozen_146"])
    a = spearman_panel(expr, scores["Angiogenesis"], cands).rename(
        columns={"rho":"rho_A","p":"p_A","FDR":"FDR_A","n":"n_A"})
    e = spearman_panel(expr, scores["EMT"], cands).rename(
        columns={"rho":"rho_E","p":"p_E","FDR":"FDR_E","n":"n_E"})
    val = a.merge(e,on="Gene",how="outer")
    val["replicates_dual"] = (
        (val["rho_A"] >= THR.external_rho) &
        (val["rho_E"] >= THR.external_rho) &
        (val["FDR_A"] < THR.external_fdr) &
        (val["FDR_E"] < THR.external_fdr)
    )
    val.to_csv(out/"cptac_candidate_rnaseq_validation.csv",index=False)

    prot_rows = []
    if cfg.get("cptac_proteomics"):
        prot = pd.read_csv(cfg["cptac_proteomics"], index_col=0)
        prot.index = prot.index.astype(str).str.upper().str.replace(r"\.\d+$","",regex=True)
        prot.columns = [harmonize_tcga_barcode(c) for c in prot.columns]
        core = ["OSMR","MICAL2","LHFPL2"]
        for g in core:
            if g not in prot.index:
                prot_rows.append({"Gene":g,"Protein_available":False})
                continue
            idx = scores.index.intersection(prot.columns)
            pv = pd.to_numeric(prot.loc[g,idx],errors="coerce")
            ok = pv.notna() & scores.loc[idx,"Interface"].notna()
            if ok.sum() >= 8:
                rI,pI = spearmanr(pv[ok], scores.loc[idx,"Interface"][ok])
            else:
                rI,pI = np.nan,np.nan
            if g in expr.index:
                rv = expr.loc[g,idx]
                ok2 = pv.notna() & rv.notna()
                if ok2.sum() >= 8:
                    rr,pr = spearmanr(pv[ok2],rv[ok2])
                else:
                    rr,pr = np.nan,np.nan
            else:
                rr,pr = np.nan,np.nan
            prot_rows.append({
                "Gene":g,"Protein_available":True,"n_protein":int(pv.notna().sum()),
                "rho_protein_Interface":rI,"p_protein_Interface":pI,
                "rho_protein_mRNA":rr,"p_protein_mRNA":pr
            })
    pd.DataFrame(prot_rows).to_csv(out/"cptac_core_protein_validation.csv",index=False)

    # Figure coupling
    fig, ax = plt.subplots(figsize=(5.8,5.0))
    clean_ax(ax)
    ax.scatter(scores["Angiogenesis"],scores["EMT"],s=22,alpha=.7,color="0.45")
    ax.set_xlabel("CPTAC angiogenesis score")
    ax.set_ylabel("CPTAC EMT score")
    ax.set_title(f"CPTAC-HNSCC RNA-seq coupling (ρ={rho:.2f})")
    save_fig(fig,out,"Fig04_cptac_coupling")

    write_readme(out,"Step 4 — CPTAC validation",
                 [f"CPTAC coupling rho={rho:.4f}, n={len(scores)}",
                  f"Frozen candidate dual replications={int(val['replicates_dual'].sum())}/{len(val)}",
                  "Protein missingness is reported explicitly."])
    return val

# ---------------------------------------------------------------------
# Step 5: signature robustness
# ---------------------------------------------------------------------

def _read_gmt(path):
    sets = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                sets[parts[0]] = [g.upper() for g in parts[2:]]
    return sets

def step5(cfg: dict, args):
    publication_style()
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "05_signature_robustness")
    log = setup_logging(out,"05_signature_robustness")
    rng = np.random.default_rng(args.seed)
    expr = load_expression(cfg["tcga_expression"], _orientation_genes(cfg), cfg)
    customA = read_gene_list(cfg["angio_signature"])
    customE = read_gene_list(cfg["emt_signature"])
    gmt = _read_gmt(cfg["msigdb_hallmark_gmt"])
    hallA = gmt.get("HALLMARK_ANGIOGENESIS")
    hallE = gmt.get("HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION")
    if not hallA or not hallE:
        raise ValueError("Hallmark GMT missing angiogenesis or EMT sets")

    defs = [
        ("CustomA_CustomE",customA,customE),
        ("HallmarkA_CustomE",hallA,customE),
        ("CustomA_HallmarkE",customA,hallE),
        ("HallmarkA_HallmarkE",hallA,hallE),
    ]
    rows = []
    scorer = load_rank_scorer(cfg)

    # -------------------------------------------------------------
    # Step 5 rank cache
    #
    # Frozen rank_score() ranks the complete transcriptome once
    # within each sample and then computes:
    #
    # mean(rank of signature genes) -
    # mean(rank of all non-signature genes)
    #
    # Those transcriptome-wide ranks depend only on expression,
    # not on the selected signature. Cache them once so that the
    # Hallmark, LOO and random-null calculations do not repeatedly
    # rerank the entire expression matrix.
    # -------------------------------------------------------------
    rank_cache = expr.rank(axis=0, pct=True)

    def cached_rank_score(genes):
        present = [g for g in genes if g in rank_cache.index]

        if len(present) < 3:
            raise RuntimeError("Too few signature genes found.")

        sig_sum = rank_cache.loc[present].sum(axis=0)
        sig_n = len(present)

        total_sum = rank_cache.sum(axis=0)
        total_n = rank_cache.count(axis=0)

        nonsig_n = total_n - sig_n

        if (nonsig_n <= 0).any():
            raise RuntimeError(
                "Cached rank scorer has no non-signature genes."
            )

        sig_mean = sig_sum / sig_n
        nonsig_mean = (total_sum - sig_sum) / nonsig_n

        return sig_mean - nonsig_mean

    # -------------------------------------------------------------
    # Exact equivalence audit against frozen scorer
    # -------------------------------------------------------------
    equivalence_rows = []

    for label, genes in [
        ("Custom_Angiogenesis", customA),
        ("Custom_EMT", customE),
        ("Hallmark_Angiogenesis", hallA),
        ("Hallmark_EMT", hallE),
    ]:
        old_score = _call_scorer(scorer, expr, genes)
        new_score = cached_rank_score(genes)

        old_score = old_score.loc[expr.columns]
        new_score = new_score.loc[expr.columns]

        diff = np.abs(
            old_score.to_numpy(dtype=float) -
            new_score.to_numpy(dtype=float)
        )

        pearson_r = np.corrcoef(
            old_score.to_numpy(dtype=float),
            new_score.to_numpy(dtype=float)
        )[0, 1]

        spearman_r = spearmanr(
            old_score,
            new_score
        ).statistic

        equivalence_rows.append({
            "signature": label,
            "max_abs_difference": float(np.nanmax(diff)),
            "mean_abs_difference": float(np.nanmean(diff)),
            "pearson_r": float(pearson_r),
            "spearman_r": float(spearman_r),
        })

    equivalence = pd.DataFrame(equivalence_rows)

    equivalence.to_csv(
        out / "cached_rank_score_equivalence.csv",
        index=False
    )

    max_diff = equivalence["max_abs_difference"].max()

    log.info(
        "Step 5 cached-rank equivalence max absolute difference: %.3e",
        max_diff
    )

    # Numerical equivalence is judged primarily by direct score
    # differences. Differences at ~machine precision can slightly
    # perturb Spearman ranks when scores contain ties/nearly-tied
    # values, even though the actual scores are numerically identical.
    if (
        max_diff > 1e-12
        or equivalence["pearson_r"].min() < 0.999999999
        or equivalence["spearman_r"].min() < 0.999999
    ):
        raise RuntimeError(
            "Cached rank scorer failed equivalence audit against "
            "the frozen rank_score implementation."
        )

    for name,Agenes,Egenes in defs:
        A = cached_rank_score(Agenes)
        E = cached_rank_score(Egenes)
        rho,p = spearmanr(A,E)
        rows.append({"definition":name,"rho":rho,"p":p,"n_A":len([g for g in Agenes if g in expr.index]),
                     "n_E":len([g for g in Egenes if g in expr.index])})
    coup = pd.DataFrame(rows)
    coup.to_csv(out/"custom_vs_hallmark_coupling.csv",index=False)

    # Hallmark candidate persistence
    Hscores = score_programs(expr,cfg,angio_override=hallA,emt_override=hallE)
    cands = read_gene_list(cfg["frozen_146"])
    ah = spearman_panel(expr,Hscores["Angiogenesis"],cands).rename(columns={"rho":"rho_A","FDR":"FDR_A"})
    eh = spearman_panel(expr,Hscores["EMT"],cands).rename(columns={"rho":"rho_E","FDR":"FDR_E"})
    keepcols = ["Gene","rho_A","FDR_A"]
    val = ah[keepcols].merge(eh[["Gene","rho_E","FDR_E"]],on="Gene")
    val["persists_hallmark"] = (
        (val["rho_A"] >= THR.external_rho) & (val["rho_E"] >= THR.external_rho) &
        (val["FDR_A"] < THR.external_fdr) & (val["FDR_E"] < THR.external_fdr)
    )
    val.to_csv(out/"candidate_persistence_hallmark.csv",index=False)

    # Leave-one-out, 40 recomputes
    loo = []
    for side, genesA, genesE in [("Angio",customA,customE),("EMT",customA,customE)]:
        target = genesA if side=="Angio" else genesE
        for g in target:
            Agenes = [x for x in genesA if not (side=="Angio" and x==g)]
            Egenes = [x for x in genesE if not (side=="EMT" and x==g)]
            A = cached_rank_score(Agenes)
            E = cached_rank_score(Egenes)
            rho,p = spearmanr(A,E)
            loo.append({"dropped_from":side,"dropped_gene":g,"rho":rho,"p":p})
    loo = pd.DataFrame(loo)
    loo.to_csv(out/"leave_one_gene_out_coupling.csv",index=False)

    # Random-signature null, expression-level matched approximately by mean-expression quantile.
    gene_mean = expr.mean(axis=1)
    usable = gene_mean.dropna()
    bins = pd.qcut(usable.rank(method="first"), q=20, labels=False, duplicates="drop")
    binmap = pd.Series(bins,index=usable.index)

    original_signature_genes = set(customA) | set(customE)

    def matched_random(signature, extra_exclude=None):
        available_bins = [int(binmap[g]) for g in signature if g in binmap.index]
        if not available_bins:
            raise ValueError("None of the signature genes are represented in expression-matching bins")

        fallback_bin = int(np.median(available_bins))
        target_bins = [
            int(binmap[g]) if g in binmap.index else fallback_bin
            for g in signature
        ]

        excluded = set(original_signature_genes)
        if extra_exclude is not None:
            excluded.update(extra_exclude)

        picks = []

        for b in sorted(set(target_bins)):
            k = target_bins.count(b)

            pool = (
                binmap[binmap == b]
                .index
                .difference(excluded)
            )

            if len(pool) < k:
                raise ValueError(
                    f"Expression-matched null has only {len(pool)} eligible genes "
                    f"in bin {b}; {k} unique genes are required."
                )

            sampled = rng.choice(
                pool.to_numpy(),
                size=k,
                replace=False
            )

            picks.extend(sampled.tolist())

        if len(picks) != len(signature):
            raise RuntimeError(
                "Random-signature sampler failed to preserve exact signature size"
            )

        if len(set(picks)) != len(picks):
            raise RuntimeError(
                "Random signature contains duplicate genes"
            )

        rng.shuffle(picks)

        return picks

    null_rows=[]
    n_null=args.n_random

    for i in range(n_null):
        ra = matched_random(customA)

        re = matched_random(
            customE,
            extra_exclude=set(ra)
        )

        if set(ra).intersection(re):
            raise RuntimeError(
                "Random Angio and EMT signatures overlap"
            )

        if len(ra) != len(customA) or len(re) != len(customE):
            raise RuntimeError(
                "Random-signature null did not preserve exact signature sizes"
            )
        A=cached_rank_score(ra)
        E=cached_rank_score(re)
        rho,p=spearmanr(A,E)
        null_rows.append({"perm":i,"rho":rho,"p":p,"n_A":len(ra),"n_E":len(re)})
    null=pd.DataFrame(null_rows)
    null.to_csv(out/"random_signature_null.csv",index=False)

    fig,ax=plt.subplots(figsize=(7.0,5.0))
    clean_ax(ax)
    ax.hist(null["rho"],bins=35,color="0.82",edgecolor="0.35")
    ax.scatter(loo["rho"],np.full(len(loo),0.5),s=12,color="0.25",alpha=.55,label="Leave-one-out")
    custom_rho=float(coup.loc[coup["definition"]=="CustomA_CustomE","rho"].iloc[0])
    ax.axvline(custom_rho,color="black",linewidth=1.4)
    ax.text(custom_rho,ax.get_ylim()[1]*.9,f"Observed ρ={custom_rho:.2f}",ha="right")
    ax.set_xlabel("Angiogenesis–EMT coupling ρ")
    ax.set_ylabel("Random-signature null count")
    ax.set_title("Signature robustness and expression-matched random null")
    ax.legend()
    save_fig(fig,out,"Fig05_signature_robustness")

    write_readme(out,"Step 5 — signature robustness",
                 [f"Random null permutations={len(null)}",
                  f"Hallmark-persistent candidates={int(val['persists_hallmark'].sum())}/{len(val)}",
                  f"LOO rho range={loo['rho'].min():.4f} to {loo['rho'].max():.4f}"])
    return coup

# ---------------------------------------------------------------------
# Step 6: TCGA bridge-discovery permutation null
# ---------------------------------------------------------------------

def _load_optional_gene_set(path):
    return set(read_gene_list(path)) if path and Path(path).exists() else set()

def _fixed_external_and_regulatory_sets(cfg):
    """
    Load fixed downstream evidence sets.

    To preserve the intended null, sample-score labels are permuted in TCGA discovery
    while external/regulatory evidence sets remain fixed, unless the user provides
    a custom selector module that explicitly reruns those layers.

    This tests how often a random TCGA program assignment would feed genes into the
    already-frozen external/regulatory conjunction.
    """
    sets = {}
    for key in [
        "external_supported_genes",
        "tme_supported_genes",
        "cnv_supported_genes",
        "mirna_supported_genes",
        "promoter_methylation_supported_genes",
    ]:
        if cfg.get(key):
            sets[key] = _load_optional_gene_set(cfg[key])
    return sets

def _select_candidates_from_scores(expr, scores, cfg, fixed_sets, rank_cache=None):
    if rank_cache is None:
        A = spearman_panel(expr, scores["Angiogenesis"], expr.index)
        E = spearman_panel(expr, scores["EMT"], expr.index)
    else:
        A = _spearman_from_complete_cache(rank_cache, scores["Angiogenesis"])
        E = _spearman_from_complete_cache(rank_cache, scores["EMT"])

    A = A.rename(columns={"rho":"rho_A","FDR":"FDR_A"})
    E = E.rename(columns={"rho":"rho_E","FDR":"FDR_E"})
    d = A[["Gene","rho_A","FDR_A"]].merge(E[["Gene","rho_E","FDR_E"]],on="Gene")
    bridge = set(d.loc[
        (d["rho_A"]>=THR.bridge_rho)&(d["rho_E"]>=THR.bridge_rho)&
        (d["FDR_A"]<THR.bridge_fdr)&(d["FDR_E"]<THR.bridge_fdr),
        "Gene"
    ])
    survivors = bridge
    for _, s in fixed_sets.items():
        survivors = survivors.intersection(s)
    return survivors

def step6(cfg: dict, args):
    """Custom selectors may run in parallel only if pure/reentrant and free of cfg/shared-file mutation."""
    publication_style()
    out = ensure_dir(Path(cfg["project_root"]) / "results" / "06_permutation")
    log = setup_logging(out,"06_permutation")
    expr=load_expression(cfg["tcga_expression"], _orientation_genes(cfg), cfg)
    scores=score_programs(expr,cfg)

    selector=None
    if cfg.get("full_selector_module_path") and cfg.get("full_selector_function"):
        mp=Path(cfg["full_selector_module_path"])
        spec=importlib.util.spec_from_file_location("oscc_full_selector",mp)
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        selector=getattr(mod,cfg["full_selector_function"])

    fixed_sets=_fixed_external_and_regulatory_sets(cfg)
    partial_fallback = selector is None

    rank_cache = None
    if partial_fallback:
        if not fixed_sets:
            raise ValueError(
                "Step 6 needs either a custom full selector module OR fixed downstream "
                "evidence-set files in config (external_supported_genes, etc.)."
            )
        log.warning(
            "PARTIAL NULL ONLY: no full_selector is configured. Permutations re-derive the "
            "TCGA bridge step but keep external/CNV/methylation/miRNA evidence sets fixed. "
            "Do NOT report this fallback as a complete TCGA bridge-discovery permutation null."
        )
        # load_expression applies one configured na_policy in every step, so discovery
        # and this Step 6 cache now share the same complete gene×sample universe.
        rank_cache = _prepare_complete_spearman_cache(expr, scores.index)
        observed=_select_candidates_from_scores(expr,scores,cfg,fixed_sets,rank_cache=rank_cache)
        summary_name = "bridge_step_permutation_fdr_PARTIAL.csv"
        figure_stem = "Fig06_bridge_step_permutation_null_PARTIAL"
        figure_title = "PARTIAL permutation null: bridge step re-derived; downstream sets fixed"
        null_name = "bridge_step_null_survivor_counts_PARTIAL.csv"
        freq_name = "bridge_step_per_gene_null_frequency_PARTIAL.csv"
    else:
        observed=set(selector(scores=scores, expr=expr, config=cfg))
        summary_name = "tcga_bridge_permutation_summary.csv"
        figure_stem = "Fig06_tcga_bridge_discovery_permutation_null"
        figure_title = "TCGA bridge-discovery permutation null"
        null_name = "tcga_bridge_null_survivor_counts.csv"
        freq_name = "tcga_bridge_per_gene_null_selection_frequency.csv"

    selector_thread_safe = bool(cfg.get("selector_thread_safe", False))
    effective_threads = int(args.threads)
    if selector is not None and args.threads > 1 and not selector_thread_safe:
        effective_threads = 1
        log.warning(
            "Custom full_selector parallelism disabled: selector_thread_safe=false by "
            "default. Set selector_thread_safe=true only if the selector is pure/reentrant "
            "and does not mutate cfg or write shared files."
        )

    counts=[]
    gene_freq={}
    checkpoint=out/"permutation_checkpoint.csv"
    gene_checkpoint=out/"permutation_gene_freq_checkpoint.json"
    start=0
    if checkpoint.exists():
        old=pd.read_csv(checkpoint)
        counts=old.to_dict("records")
        start=int(old["perm"].max())+1 if len(old) else 0
        if start > 0:
            if not gene_checkpoint.exists():
                raise RuntimeError(
                    "Permutation count checkpoint exists but per-gene frequency checkpoint "
                    "is missing. Refusing to resume with corrupted null-selection frequencies."
                )
            gene_freq={str(k):int(v) for k,v in json.loads(gene_checkpoint.read_text()).items()}

    sample_index=np.arange(len(scores))

    def evaluate_perm(i: int):
        # SeedSequence([seed, i]) makes each permutation independent of thread count and
        # resume boundaries; it will not reproduce the earlier sequential-RNG stream.
        local_rng = np.random.default_rng(np.random.SeedSequence([args.seed, i]))
        perm = local_rng.permutation(sample_index)
        ps = scores.iloc[perm, :].copy()
        ps.index = scores.index
        if selector:
            surv=set(selector(scores=ps, expr=expr, config=cfg))
        else:
            surv=_select_candidates_from_scores(expr,ps,cfg,fixed_sets,rank_cache=rank_cache)
        return i, surv

    next_i = start
    while next_i < args.n_perm:
        stop = min(next_i + args.checkpoint_every, args.n_perm)
        batch_ids = list(range(next_i, stop))
        if effective_threads > 1 and len(batch_ids) > 1:
            with ThreadPoolExecutor(max_workers=effective_threads) as pool:
                batch_results = list(pool.map(evaluate_perm, batch_ids))
        else:
            batch_results = [evaluate_perm(i) for i in batch_ids]

        batch_results.sort(key=lambda x: x[0])
        for i, surv in batch_results:
            counts.append({"perm":i,"survivor_count":len(surv)})
            for g in surv:
                gene_freq[g]=gene_freq.get(g,0)+1

        pd.DataFrame(counts).to_csv(checkpoint,index=False)
        gene_checkpoint.write_text(json.dumps(gene_freq, sort_keys=True))
        log.info("checkpoint %d/%d", stop, args.n_perm)
        next_i = stop

    null=pd.DataFrame(counts).sort_values("perm").reset_index(drop=True)
    null.to_csv(out/null_name,index=False)
    mean_null=float(null["survivor_count"].mean())
    observed_n=len(observed)
    estimated_null_survivor_fraction=mean_null/observed_n if observed_n else np.nan
    permutation_p=(1+(null["survivor_count"]>=observed_n).sum())/(len(null)+1)

    freq=pd.DataFrame(
        [{"Gene":g,"Null_selection_count":n,
          "Null_selection_frequency":n/len(null)} for g,n in sorted(gene_freq.items())]
    )
    freq.to_csv(out/freq_name,index=False)
    pd.DataFrame([{
        "null_scope": "bridge-step-only PARTIAL" if partial_fallback else "TCGA bridge-discovery",
        "observed_survivors":observed_n,
        "mean_null_survivors":mean_null,
        "estimated_null_survivor_fraction":estimated_null_survivor_fraction,
        "permutation_P_count_ge_observed":permutation_p,
        "n_permutations":len(null)
    }]).to_csv(out/summary_name,index=False)
    pd.DataFrame({"Gene":sorted(observed)}).to_csv(out/"observed_survivors.csv",index=False)

    fig,ax=plt.subplots(figsize=(6.5,5.0))
    clean_ax(ax)
    ax.hist(null["survivor_count"],bins=35,color="0.78",edgecolor="0.35")
    ax.axvline(observed_n,color="black",linewidth=1.5)
    prefix = "PARTIAL bridge-step null\n" if partial_fallback else ""
    ax.text(.98,.95,
            f"{prefix}Observed={observed_n}\nMean null={mean_null:.2f}\nEstimated null survivor fraction={estimated_null_survivor_fraction:.3g}\nPermutation P={permutation_p:.3g}",
            transform=ax.transAxes,ha="right",va="top")
    ax.set_xlabel("Genes surviving conjunction")
    ax.set_ylabel("Permutation count")
    ax.set_title(figure_title)
    save_fig(fig,out,figure_stem)

    readme_lines = [
        f"Observed survivors={observed_n}",
        f"Mean null survivors={mean_null:.4f}",
        f"Estimated null survivor fraction={estimated_null_survivor_fraction:.6g}",
        f"Permutation P={permutation_p:.6g}",
    ]
    if partial_fallback:
        readme_lines.append(
            "WARNING: this is a PARTIAL bridge-step-only null because downstream evidence "
            "sets remain fixed. A complete TCGA bridge-discovery null requires the validated selector to "
            "re-derive every data-dependent layer under permutation."
        )
        title = "Step 6 — PARTIAL bridge-step permutation null"
    else:
        readme_lines.append("Every data-dependent layer is delegated to the configured full selector.")
        title = "Step 6 — TCGA bridge-discovery permutation null"
    write_readme(out,title,readme_lines)
    return null

# ---------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------

STEPS = {
    "0": step0,
    "1": step1,
    "2": step2,
    "3": step3,
    "4": step4,
    "5": step5,
    "6": step6,
}

def run_steps(cfg, args, step_list):
    results={}
    for s in step_list:
        fn=STEPS[s]
        print("\n"+"="*90)
        print(f"RUNNING STEP {s}: {fn.__name__}")
        print("="*90)
        t0=time.time()
        results[s]=fn(cfg,args)
        print(f"STEP {s} COMPLETE in {(time.time()-t0)/60:.1f} min")
    return results

def parse_args():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--steps",default="0,1,5,2,3,4,6",
                    help="Comma-separated steps, e.g. 0,1,5 or all")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--n-perm",type=int,default=1000)
    ap.add_argument("--n-random",type=int,default=1000)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--checkpoint-every",type=int,default=50)
    return ap.parse_args()

def main():
    args=parse_args()
    cfg=load_config(args.config)
    step_list=list(STEPS) if args.steps=="all" else [x.strip() for x in args.steps.split(",") if x.strip()]
    bad=[x for x in step_list if x not in STEPS]
    if bad:
        raise ValueError(f"Unknown steps: {bad}")
    run_steps(cfg,args,step_list)

if __name__=="__main__":
    main()
