"""
TCGA Angiogenesis-EMT bridge selector for Step 6 permutation testing.

This selector re-runs the data-dependent TCGA bridge-discovery rule for
the observed and permuted Angiogenesis/EMT sample scores.

Definition:
    rho_A >= 0.30
    rho_E >= 0.30
    BH-FDR_A < 0.05
    BH-FDR_E < 0.05

Independent downstream validation layers (GEO, CPTAC, CNV,
methylation, miRNA, etc.) are deliberately NOT recomputed here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


BRIDGE_RHO = 0.30
BRIDGE_FDR = 0.05


def _gene_correlations(expr: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    """
    Compute gene-wise Spearman correlations and BH-FDR.

    expr:
        gene x sample expression matrix

    score:
        sample-indexed program score
    """

    common = expr.columns.intersection(score.index)

    if len(common) < 3:
        raise ValueError(
            f"Too few common samples between expression and scores: {len(common)}"
        )

    x = expr.loc[:, common]
    y = score.loc[common].astype(float).values

    rows = []

    for gene in x.index:
        values = pd.to_numeric(x.loc[gene], errors="coerce").values.astype(float)

        ok = np.isfinite(values) & np.isfinite(y)

        if ok.sum() < 3:
            rho = np.nan
            p = np.nan
        else:
            rho, p = spearmanr(values[ok], y[ok])

        rows.append((str(gene), rho, p))

    out = pd.DataFrame(rows, columns=["Gene", "rho", "p"])

    out["FDR"] = np.nan
    valid = out["p"].notna()

    if valid.any():
        out.loc[valid, "FDR"] = multipletests(
            out.loc[valid, "p"].values,
            method="fdr_bh"
        )[1]

    return out


def full_selector(*, scores, expr, config):
    """
    Return genes passing the TCGA Angiogenesis-EMT bridge rule.

    Required interface for oscc_upgrade_master.py Step 6:
        selector(scores=scores, expr=expr, config=cfg)

    The function is pure:
      - no files are written
      - config is not modified
      - expression/scores are not modified
    """

    required = {"Angiogenesis", "EMT"}

    missing = required.difference(scores.columns)

    if missing:
        raise ValueError(
            f"Step 6 selector missing score columns: {sorted(missing)}"
        )

    A = _gene_correlations(expr, scores["Angiogenesis"])
    E = _gene_correlations(expr, scores["EMT"])

    A = A.rename(
        columns={
            "rho": "rho_A",
            "p": "p_A",
            "FDR": "FDR_A",
        }
    )

    E = E.rename(
        columns={
            "rho": "rho_E",
            "p": "p_E",
            "FDR": "FDR_E",
        }
    )

    d = A.merge(E, on="Gene", how="inner")

    keep = (
        (d["rho_A"] >= BRIDGE_RHO)
        & (d["rho_E"] >= BRIDGE_RHO)
        & (d["FDR_A"] < BRIDGE_FDR)
        & (d["FDR_E"] < BRIDGE_FDR)
    )

    return set(d.loc[keep, "Gene"].astype(str))


# Alias retained for clarity if we later rename the config function.
tcga_bridge_selector = full_selector
