"""
Optimized TCGA Angiogenesis-EMT bridge selector for Step 6.

Scientifically equivalent target:
    rho_A >= 0.30
    rho_E >= 0.30
    BH-FDR_A < 0.05
    BH-FDR_E < 0.05

This implementation caches gene-wise expression ranks so repeated
permutations require only ranking the score vectors and matrix-vector
correlation calculations.

No downstream GEO/CPTAC/CNV/methylation/miRNA evidence is recomputed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t
from statsmodels.stats.multitest import multipletests


BRIDGE_RHO = 0.30
BRIDGE_FDR = 0.05

# Cache is keyed by identity of the expression DataFrame used by Step 6.
_CACHE = {}


def _bh_fdr(p):
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)

    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(
            p[ok],
            method="fdr_bh"
        )[1]

    return out


def _prepare_cache(expr: pd.DataFrame, sample_index) -> dict:
    idx = pd.Index(sample_index)

    # Require exact sample availability.
    missing = idx.difference(expr.columns)
    if len(missing):
        raise ValueError(
            f"{len(missing)} score samples are absent from expression matrix."
        )

    sub = expr.loc[:, idx]

    if sub.isna().any().any():
        n_missing = int(sub.isna().sum().sum())
        raise ValueError(
            "Fast Step-6 selector requires a complete gene x sample "
            f"expression matrix; found {n_missing} missing values."
        )

    ranks = sub.rank(
        axis=1,
        method="average"
    ).to_numpy(dtype=float)

    centered = ranks - ranks.mean(axis=1, keepdims=True)

    row_ss = np.einsum(
        "ij,ij->i",
        centered,
        centered
    )

    return {
        "genes": sub.index.to_numpy(),
        "samples": idx,
        "Rc": centered,
        "row_ss": row_ss,
    }


def _get_cache(expr: pd.DataFrame, sample_index) -> dict:
    idx = pd.Index(sample_index)

    key = (
        id(expr),
        tuple(idx)
    )

    cache = _CACHE.get(key)

    if cache is None:
        cache = _prepare_cache(expr, idx)
        _CACHE.clear()
        _CACHE[key] = cache

    return cache


def _fast_spearman(cache: dict, score: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(
        score.reindex(cache["samples"]),
        errors="coerce"
    )

    if s.isna().any():
        raise ValueError(
            "Score vector contains missing values."
        )

    rs = rankdata(
        s.to_numpy(dtype=float),
        method="average"
    )

    rs = rs - rs.mean()

    score_ss = float(np.dot(rs, rs))

    denom = np.sqrt(
        cache["row_ss"] * score_ss
    )

    numerator = cache["Rc"] @ rs

    with np.errstate(divide="ignore", invalid="ignore"):
        rho = numerator / denom

    rho[denom == 0] = np.nan

    n = len(s)

    rho_clip = np.clip(
        rho,
        -1.0 + 1e-15,
        1.0 - 1e-15
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = rho_clip * np.sqrt(
            (n - 2) /
            np.maximum(
                1e-30,
                1.0 - rho_clip**2
            )
        )

    p = 2.0 * student_t.sf(
        np.abs(t_stat),
        df=n - 2
    )

    p[~np.isfinite(rho)] = np.nan

    fdr = _bh_fdr(p)

    return pd.DataFrame({
        "Gene": cache["genes"],
        "rho": rho,
        "p": p,
        "FDR": fdr,
    })


def full_selector(*, scores, expr, config):
    required = {"Angiogenesis", "EMT"}

    missing = required.difference(scores.columns)

    if missing:
        raise ValueError(
            f"Missing required score columns: {sorted(missing)}"
        )

    cache = _get_cache(
        expr,
        scores.index
    )

    A = _fast_spearman(
        cache,
        scores["Angiogenesis"]
    )

    E = _fast_spearman(
        cache,
        scores["EMT"]
    )

    A_pass = set(
        A.loc[
            (A["rho"] >= BRIDGE_RHO) &
            (A["FDR"] < BRIDGE_FDR),
            "Gene"
        ]
    )

    E_pass = set(
        E.loc[
            (E["rho"] >= BRIDGE_RHO) &
            (E["FDR"] < BRIDGE_FDR),
            "Gene"
        ]
    )

    return A_pass & E_pass


tcga_bridge_selector = full_selector
