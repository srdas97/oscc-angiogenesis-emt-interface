#!/usr/bin/env python3
"""
OSCC Paper 1 — Tumor microenvironment / purity sensitivity analysis v2

Purpose
-------
Test whether the Angiogenesis–EMT Interface signal in TCGA-OSCC can be
explained simply by stromal / immune composition.

This script:
1. loads the processed TCGA-OSCC RNA matrix and program_scores.csv
2. calculates transparent rank-based marker scores for:
      CAF
      Endothelial
      Macrophage
      Pan-immune
      Hypoxia
3. correlates each TME score with Angiogenesis, EMT and Interface
4. detects any existing tumor-purity column in tcga_clinical_oscc.csv
5. fits multivariable linear models:
      Interface ~ CAF + Endothelial + Macrophage + Immune + Hypoxia [+ Purity]
6. creates a residualized Interface score
7. re-tests bridge genes against the residualized Interface score
8. writes publication-ready QC tables and figures

Important
---------
These are marker-based TME scores, not canonical xCell/MCP-counter/ESTIMATE
scores. The output labels explicitly say "marker score" to avoid overclaiming.
If a recognized TCGA purity estimate is already present in the clinical table,
it is incorporated as an additional covariate.

The goal is a sensitivity analysis, not replacement of the primary Interface
definition.
"""

from pathlib import Path
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm


ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

RNA_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"
CLIN_FILE = ROOT / "data_processed_new" / "tcga_clinical_oscc.csv"

TABLES = ROOT / "tables" / "paper1_nature"
FIGURES = ROOT / "figures" / "paper1_nature"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SCORES_FILE = TABLES / "program_scores.csv"

BRIDGE_CANDIDATE_FILES = [
    TABLES / "bridge_genes.csv",
    TABLES / "bridge_gene_results.csv",
    TABLES / "bridge_gene_correlations.csv",
    TABLES / "bridge_genes_filtered.csv",
    TABLES / "bridge_genes_strict.csv",
]

MIN_GENES_PER_SCORE = 3
MIN_SAMPLES = 30
FDR_THRESHOLD = 0.05

log = logging.getLogger("paper1_tme")

if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

warnings.filterwarnings("ignore", category=RuntimeWarning)


MARKERS = {
    "CAF_marker_score": [
        "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2",
        "DCN", "LUM", "FAP", "PDGFRA", "PDGFRB",
        "THY1", "ACTA2", "TAGLN"
    ],
    "Endothelial_marker_score": [
        "PECAM1", "VWF", "EMCN", "KDR", "ESAM",
        "ENG", "RAMP2", "PLVAP", "CDH5", "EGFL7"
    ],
    "Macrophage_marker_score": [
        "CD68", "CSF1R", "C1QA", "C1QB", "C1QC",
        "CTSS", "FCER1G", "TYROBP", "AIF1", "LST1"
    ],
    "Immune_marker_score": [
        "PTPRC", "CD3D", "CD3E", "CD247", "CD79A",
        "MS4A1", "NKG7", "GNLY", "TRAC", "HLA-DRA"
    ],
    "Hypoxia_marker_score": [
        "CA9", "VEGFA", "SLC2A1", "LDHA", "PGK1",
        "ENO1", "BNIP3", "P4HA1", "NDRG1", "ADM"
    ],
}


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


def savefig(fig, stem):
    png = FIGURES / f"{stem}.png"
    pdf = FIGURES / f"{stem}.pdf"

    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    log.info("Saved figure: %s", png)
    log.info("Saved figure: %s", pdf)


def tcga_patient(x):
    s = str(x).strip()
    parts = s.split("-")

    if len(parts) >= 3 and parts[0].upper() == "TCGA":
        return "-".join(parts[:3]).upper()

    return s.upper()


def clean_gene(x):
    x = str(x).strip()

    if "|" in x:
        x = x.split("|", 1)[0]

    return x.strip().upper()


def bh(pvalues):
    p = pd.to_numeric(pd.Series(pvalues), errors="coerce")

    out = np.full(len(p), np.nan, dtype=float)

    good = p.notna() & np.isfinite(p)

    if good.sum() > 0:
        out[good.values] = multipletests(
            p.loc[good].values,
            alpha=FDR_THRESHOLD,
            method="fdr_bh"
        )[1]

    return out


def orient_rna(df):
    df = df.copy()

    row_tcga = np.mean([
        str(x).upper().startswith("TCGA-")
        for x in df.index[: min(100, len(df.index))]
    ]) if len(df.index) else 0

    col_tcga = np.mean([
        str(x).upper().startswith("TCGA-")
        for x in df.columns[: min(100, len(df.columns))]
    ]) if len(df.columns) else 0

    if row_tcga > col_tcga:
        df = df.T

    return df


def load_rna():
    rna = pd.read_csv(
        RNA_FILE,
        index_col=0,
        low_memory=False
    )

    rna = orient_rna(rna)

    rna.index = [clean_gene(x) for x in rna.index]

    if rna.index.duplicated().any():
        rna = (
            rna.groupby(rna.index)
            .median(numeric_only=True)
        )

    rna = rna.apply(pd.to_numeric, errors="coerce")

    log.info(
        "RNA: %d genes × %d samples",
        rna.shape[0],
        rna.shape[1]
    )

    return rna


def build_patient_map(ids):
    mapping = {}

    for sid in ids:
        sid = str(sid)
        pid = tcga_patient(sid)

        score = 0

        parts = sid.split("-")
        if len(parts) >= 4:
            sample_piece = parts[3]

            try:
                sample_code = int(sample_piece[:2])

                if sample_code == 1:
                    score = 10
                else:
                    score = -sample_code
            except Exception:
                pass

        if pid not in mapping or score > mapping[pid][1]:
            mapping[pid] = (sid, score)

    return {
        pid: value[0]
        for pid, value in mapping.items()
    }


def rank_score(rna, genes):
    """
    Robust marker-set score.

    IMPORTANT:
    Rank each marker gene ACROSS PATIENTS (axis=0 after transpose),
    then average the gene-wise percentile ranks for each patient.

    Do NOT rank genes within each patient and then average them:
    that makes the mean rank nearly constant by construction.
    """
    genes = [
        clean_gene(g)
        for g in genes
        if clean_gene(g) in rna.index
    ]

    genes = sorted(set(genes))

    if len(genes) < MIN_GENES_PER_SCORE:
        raise ValueError(
            f"Too few genes available for score: {genes}"
        )

    # patients x marker genes
    x = (
        rna.loc[genes]
        .T
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    # Rank each marker gene across patients.
    ranks = x.rank(
        axis=0,
        method="average",
        pct=True,
        na_option="keep"
    )

    score = ranks.mean(
        axis=1,
        skipna=True
    )

    score_sd = float(
        score.std(
            ddof=0
        )
    )

    if (
        not np.isfinite(
            score_sd
        )
        or
        score_sd < 1e-6
    ):
        raise ValueError(
            "Marker score has near-zero variance. "
            "Check scoring orientation / input expression matrix."
        )

    return score, genes


def load_scores():
    if not SCORES_FILE.exists():
        raise FileNotFoundError(
            f"Missing {SCORES_FILE}. Run program_scores first."
        )

    scores = pd.read_csv(
        SCORES_FILE,
        index_col=0
    )

    scores.index = [tcga_patient(x) for x in scores.index]

    scores = (
        scores
        .groupby(scores.index)
        .mean(numeric_only=True)
    )

    required = [
        "Angiogenesis_score",
        "EMT_score",
        "Interface_score"
    ]

    missing = [
        c for c in required
        if c not in scores.columns
    ]

    if missing:
        raise ValueError(
            f"program_scores.csv missing columns: {missing}"
        )

    return scores


def detect_purity(clin):
    candidates = [
        "ABSOLUTE_Purity",
        "absolute_purity",
        "Absolute_Purity",
        "CPE",
        "consensus_purity_estimate",
        "Consensus_Purity_Estimate",
        "ESTIMATE_Purity",
        "estimate_purity",
        "Tumor_Purity",
        "tumor_purity",
        "purity"
    ]

    lower_map = {
        str(c).lower(): c
        for c in clin.columns
    }

    for c in candidates:
        if c in clin.columns:
            return c

    for c in candidates:
        key = c.lower()

        if key in lower_map:
            return lower_map[key]

    for c in clin.columns:
        if "purity" in str(c).lower():
            return c

    return None


def load_clinical_purity():
    if not CLIN_FILE.exists():
        return None, None

    clin = pd.read_csv(
        CLIN_FILE,
        low_memory=False
    )

    id_candidates = [
        "bcr_patient_barcode",
        "submitter_id",
        "case_id",
        "patient",
        "Patient",
        "patient_id"
    ]

    id_col = None

    for c in id_candidates:
        if c in clin.columns:
            id_col = c
            break

    if id_col is None:
        first = clin.columns[0]

        frac = (
            clin[first]
            .astype(str)
            .str.upper()
            .str.startswith("TCGA-")
            .mean()
        )

        if frac > 0.5:
            id_col = first

    if id_col is None:
        log.warning(
            "Could not identify clinical patient-ID column."
        )
        return None, None

    purity_col = detect_purity(clin)

    if purity_col is None:
        log.info(
            "No recognized tumor-purity column detected in clinical table."
        )
        return None, None

    out = clin[[id_col, purity_col]].copy()

    out["Patient"] = (
        out[id_col]
        .astype(str)
        .map(tcga_patient)
    )

    out["Tumor_purity"] = pd.to_numeric(
        out[purity_col],
        errors="coerce"
    )

    out = (
        out[["Patient", "Tumor_purity"]]
        .dropna()
        .drop_duplicates("Patient")
        .set_index("Patient")
    )

    if len(out) < MIN_SAMPLES:
        log.warning(
            "Purity column %s found but only %d usable patients.",
            purity_col,
            len(out)
        )
        return None, purity_col

    log.info(
        "Detected tumor-purity column: %s | usable patients=%d",
        purity_col,
        len(out)
    )

    return out, purity_col


def spearman_table(df, score_cols, outcomes):
    rows = []

    for tme in score_cols:
        for outcome in outcomes:
            sub = df[[tme, outcome]].dropna()

            if len(sub) < MIN_SAMPLES:
                continue

            rho, p = spearmanr(
                sub[tme],
                sub[outcome]
            )

            rows.append({
                "TME_feature": tme,
                "Outcome": outcome,
                "N": len(sub),
                "rho": rho,
                "pvalue": p
            })

    out = pd.DataFrame(rows)

    if not out.empty:
        out["FDR"] = bh(out["pvalue"])

    return out


def standardized_residuals(df, outcome, covariates):
    use = [outcome] + list(covariates)

    sub = df[use].dropna().copy()

    if len(sub) < MIN_SAMPLES:
        raise ValueError(
            "Too few complete cases for residualization."
        )

    X = sub[covariates].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = (
        X - X.mean(axis=0)
    ) / X.std(axis=0, ddof=0).replace(0, np.nan)

    X = X.dropna(axis=1, how="all")
    X = X.fillna(0)

    X = sm.add_constant(
        X,
        has_constant="add"
    )

    y = pd.to_numeric(
        sub[outcome],
        errors="coerce"
    )

    model = sm.OLS(
        y,
        X
    ).fit()

    residuals = model.resid

    residuals = (
        residuals - residuals.mean()
    ) / residuals.std(ddof=0)

    model_table = pd.DataFrame({
        "Term": model.params.index,
        "Coefficient": model.params.values,
        "SE": model.bse.values,
        "t": model.tvalues.values,
        "pvalue": model.pvalues.values
    })

    model_table["N"] = len(sub)
    model_table["R_squared"] = model.rsquared
    model_table["Adjusted_R_squared"] = model.rsquared_adj

    return residuals, model_table, model


def load_bridge_genes():
    for f in BRIDGE_CANDIDATE_FILES:
        if f.exists():
            d = pd.read_csv(
                f,
                low_memory=False
            )

            if "Gene" in d.columns:
                return d

    f = TABLES / "multiomics_gene_ranking.csv"

    if f.exists():
        d = pd.read_csv(
            f,
            low_memory=False
        )

        if "Gene" in d.columns:
            log.info(
                "Using bridge-gene universe from %s",
                f
            )
            return d

    return None


def residual_bridge_test(
    rna,
    residual_interface,
    bridges
):
    if bridges is None:
        log.warning(
            "No bridge-gene table found; skipping residual bridge test."
        )
        return None

    genes = [
        clean_gene(g)
        for g in bridges["Gene"]
    ]

    genes = [
        g
        for g in genes
        if g in rna.index
    ]

    genes = sorted(set(genes))

    patient_rna = build_patient_map(rna.columns)

    common = sorted(
        set(patient_rna)
        &
        set(residual_interface.index)
    )

    if len(common) < MIN_SAMPLES:
        raise ValueError(
            "Too few matched patients for residual bridge test."
        )

    y = residual_interface.loc[common].values

    rows = []

    for gene in genes:
        x = (
            rna.loc[
                gene,
                [patient_rna[p] for p in common]
            ]
            .astype(float)
            .values
        )

        mask = np.isfinite(x) & np.isfinite(y)

        if mask.sum() < MIN_SAMPLES:
            continue

        if np.nanstd(x[mask]) == 0:
            continue

        rho, p = spearmanr(
            x[mask],
            y[mask]
        )

        rows.append({
            "Gene": gene,
            "N": int(mask.sum()),
            "Residual_Interface_rho": rho,
            "pvalue": p
        })

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    out["FDR"] = bh(out["pvalue"])

    out["Residual_support"] = (
        (out["FDR"] < FDR_THRESHOLD)
        &
        (out["Residual_Interface_rho"].abs() >= 0.20)
    )

    keep = [
        c
        for c in [
            "Gene",
            "Bridge_score",
            "Angio_rho",
            "EMT_rho",
            "Angio_FDR",
            "EMT_FDR",
            "Evidence_layers",
            "Integrated_rank",
            "Integrated_rank_score"
        ]
        if c in bridges.columns
    ]

    if "Gene" in keep:
        meta = bridges[keep].copy()

        meta["Gene"] = meta["Gene"].map(clean_gene)
        meta = meta.drop_duplicates("Gene")

        out = out.merge(
            meta,
            on="Gene",
            how="left"
        )

    out = out.sort_values(
        [
            "Residual_support",
            "FDR",
            "Residual_Interface_rho"
        ],
        ascending=[
            False,
            True,
            False
        ]
    )

    return out


def main():
    publication_style()

    log.info("=" * 70)
    log.info("TME / PURITY SENSITIVITY ANALYSIS")
    log.info("=" * 70)

    rna = load_rna()
    scores = load_scores()

    patient_rna = build_patient_map(rna.columns)

    common = sorted(
        set(patient_rna)
        &
        set(scores.index)
    )

    if len(common) < MIN_SAMPLES:
        raise ValueError(
            f"Too few RNA-score matched patients: {len(common)}"
        )

    log.info(
        "Matched RNA-score patients: %d",
        len(common)
    )

    rna_sub = rna[
        [patient_rna[p] for p in common]
    ].copy()

    rna_sub.columns = common

    tme = pd.DataFrame(index=common)
    marker_qc = []

    for score_name, markers in MARKERS.items():
        score, used = rank_score(
            rna_sub,
            markers
        )

        tme[score_name] = score

        marker_qc.append({
            "Score": score_name,
            "Markers_requested": len(markers),
            "Markers_found": len(used),
            "Score_mean": float(score.mean()),
            "Score_SD": float(score.std(ddof=0)),
            "Score_min": float(score.min()),
            "Score_max": float(score.max()),
            "Markers_used": ";".join(used)
        })

        log.info(
            "%s: %d/%d markers found | score SD=%.4f",
            score_name,
            len(used),
            len(markers),
            float(score.std(ddof=0))
        )

    marker_qc = pd.DataFrame(marker_qc)

    marker_qc.to_csv(
        TABLES / "tme_marker_score_qc.csv",
        index=False
    )

    analysis = scores.loc[common].join(
        tme,
        how="inner"
    )

    purity_df, purity_source = load_clinical_purity()

    if purity_df is not None:
        analysis = analysis.join(
            purity_df,
            how="left"
        )

    analysis.to_csv(
        TABLES / "tme_patient_scores.csv"
    )

    tme_cols = list(MARKERS.keys())

    if "Tumor_purity" in analysis.columns:
        tme_cols_with_purity = tme_cols + ["Tumor_purity"]
    else:
        tme_cols_with_purity = tme_cols

    corr = spearman_table(
        analysis,
        tme_cols_with_purity,
        [
            "Angiogenesis_score",
            "EMT_score",
            "Interface_score"
        ]
    )

    corr.to_csv(
        TABLES / "tme_program_correlations.csv",
        index=False
    )

    covariates = list(MARKERS.keys())

    if (
        "Tumor_purity" in analysis.columns
        and
        analysis["Tumor_purity"].notna().sum()
        >= MIN_SAMPLES
    ):
        covariates.append("Tumor_purity")

    residuals, model_table, model = standardized_residuals(
        analysis,
        "Interface_score",
        covariates
    )

    model_table["Purity_source_column"] = (
        purity_source
        if purity_source is not None
        else ""
    )

    model_table.to_csv(
        TABLES / "interface_tme_adjustment_model.csv",
        index=False
    )

    residual_df = pd.DataFrame({
        "Patient": residuals.index,
        "Residual_Interface_score": residuals.values
    }).set_index("Patient")

    residual_df.to_csv(
        TABLES / "residual_interface_scores.csv"
    )

    bridges = load_bridge_genes()

    residual_bridge = residual_bridge_test(
        rna,
        residuals,
        bridges
    )

    if residual_bridge is not None:
        residual_bridge.to_csv(
            TABLES / "bridge_genes_after_tme_adjustment.csv",
            index=False
        )

    subcorr = corr[
        corr["Outcome"] == "Interface_score"
    ].copy()

    if not subcorr.empty:
        subcorr = subcorr.sort_values("rho")

        fig, ax = plt.subplots(
            figsize=(6.2, 4.2)
        )

        ax.barh(
            subcorr["TME_feature"],
            subcorr["rho"]
        )

        ax.axvline(0, lw=0.8)

        ax.set_xlabel(
            "Spearman rho with Interface score"
        )

        ax.set_ylabel("")

        ax.set_title(
            "Association of the Angio–EMT Interface with TME features"
        )

        savefig(
            fig,
            "Figure_TME_Interface_correlations"
        )

    pair = analysis.loc[
        residuals.index,
        ["Interface_score"]
    ].copy()

    pair["Residual_Interface_score"] = residuals

    fig, ax = plt.subplots(
        figsize=(4.8, 4.5)
    )

    ax.scatter(
        pair["Interface_score"],
        pair["Residual_Interface_score"],
        s=14,
        alpha=0.65
    )

    rho_resid, p_resid = spearmanr(
        pair["Interface_score"],
        pair["Residual_Interface_score"]
    )

    ax.set_xlabel("Original Interface score")
    ax.set_ylabel("TME-adjusted residual Interface score")

    ax.set_title(
        f"Residualized Interface\nrho={rho_resid:.2f}, p={p_resid:.2e}"
    )

    savefig(
        fig,
        "Figure_TME_Residualized_Interface"
    )

    summary = {
        "Matched_patients": len(common),
        "TME_covariates": ";".join(covariates),
        "Tumor_purity_available": int(
            "Tumor_purity" in analysis.columns
            and
            analysis["Tumor_purity"].notna().sum()
            >= MIN_SAMPLES
        ),
        "Tumor_purity_source_column": (
            purity_source
            if purity_source is not None
            else ""
        ),
        "Interface_model_R2": float(model.rsquared),
        "Interface_model_adjusted_R2": float(model.rsquared_adj),
        "Residual_Interface_original_rho": float(rho_resid),
        "Residual_Interface_original_p": float(p_resid)
    }

    if residual_bridge is not None and not residual_bridge.empty:
        summary.update({
            "Bridge_genes_retested": int(len(residual_bridge)),
            "Bridge_genes_residual_FDR05_absrho020": int(
                residual_bridge["Residual_support"].sum()
            )
        })

    pd.DataFrame([summary]).to_csv(
        TABLES / "tme_purity_analysis_summary.csv",
        index=False
    )

    log.info(
        "Interface model R2: %.4f | adjusted R2: %.4f",
        model.rsquared,
        model.rsquared_adj
    )

    if residual_bridge is not None and not residual_bridge.empty:
        log.info(
            "Bridge genes retaining residual support: %d/%d",
            int(residual_bridge["Residual_support"].sum()),
            len(residual_bridge)
        )

    log.info(
        "TME / purity sensitivity analysis complete."
    )


if __name__ == "__main__":
    main()
