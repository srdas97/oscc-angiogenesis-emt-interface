#!/usr/bin/env python3
"""
Updated standalone miRNA analysis for OSCC Paper 1.

Key updates
-----------
- Uses 20% matched-cohort coverage threshold instead of fixed N=20.
- Keeps an absolute minimum of 20 matched patients.
- Robust TCGA patient-ID matching.
- Handles sparse miRNAs and constant vectors safely.
- BH-FDR is applied only to valid tests.
- Saves QC, tested, significant, and high-confidence tables.
- Saves publication-quality PNG and PDF figures.
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


# =====================================================================
# Project configuration
# =====================================================================

PROJECT_ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

MIRNA_FILE = (
    PROJECT_ROOT
    / "data_processed_new"
    / "tcga_mirna_oscc.csv"
)

SCORES_FILE = (
    PROJECT_ROOT
    / "tables"
    / "paper1_nature"
    / "program_scores.csv"
)

TABLES = (
    PROJECT_ROOT
    / "tables"
    / "paper1_nature"
)

FIGURES = (
    PROJECT_ROOT
    / "figures"
    / "paper1_nature"
)

TABLES.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# Analysis thresholds
# =====================================================================

# Primary publication-quality miRNA coverage requirement:
# each miRNA must be measured in at least 20% of matched tumors.
MIN_COVERAGE_FRACTION = 0.20

# Absolute floor in case a future cohort is very small.
MIN_MATCHED_PATIENTS = 20

# Statistical thresholds.
FDR_THRESHOLD = 0.05
EFFECT_SIZE_THRESHOLD = 0.20


# =====================================================================
# Logging
# =====================================================================

log = logging.getLogger(
    "paper1_mirna"
)

if not log.handlers:

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )
    )

# Silence noisy fontTools PDF-subsetting INFO logs.
logging.getLogger(
    "fontTools"
).setLevel(
    logging.WARNING
)

logging.getLogger(
    "matplotlib"
).setLevel(
    logging.WARNING
)


# =====================================================================
# Benjamini-Hochberg FDR
# =====================================================================

def bh(pvalues):
    """
    Benjamini-Hochberg multiple-testing correction.

    Parameters
    ----------
    pvalues : array-like
        Finite p-values only.

    Returns
    -------
    numpy.ndarray
        BH-adjusted p-values in original order.
    """

    p = np.asarray(
        pvalues,
        dtype=float
    )

    if p.size == 0:
        return np.array(
            [],
            dtype=float
        )

    if not np.all(
        np.isfinite(p)
    ):
        raise ValueError(
            "bh() requires finite p-values only."
        )

    n = p.size

    order = np.argsort(
        p
    )

    ranked = p[
        order
    ]

    adjusted_ranked = (
        ranked
        * n
        / np.arange(
            1,
            n + 1
        )
    )

    # Correct BH monotonicity.
    adjusted_ranked = (
        np.minimum.accumulate(
            adjusted_ranked[::-1]
        )[::-1]
    )

    adjusted_ranked = np.clip(
        adjusted_ranked,
        0.0,
        1.0
    )

    adjusted = np.empty(
        n,
        dtype=float
    )

    adjusted[
        order
    ] = adjusted_ranked

    return adjusted


# =====================================================================
# Plotting style
# =====================================================================

def publication_style():
    """
    Consistent publication-style matplotlib formatting.
    """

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
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# =====================================================================
# TCGA helper functions
# =====================================================================

def tcga_patient_id(x):
    """
    Convert a TCGA sample barcode to patient-level TCGA ID.

    Example
    -------
    TCGA-CV-A45Q-01 -> TCGA-CV-A45Q
    """

    x = (
        str(x)
        .strip()
        .replace(
            ".",
            "-"
        )
        .upper()
    )

    parts = x.split(
        "-"
    )

    if (
        len(parts) >= 3
        and
        parts[0] == "TCGA"
    ):
        return "-".join(
            parts[:3]
        )

    return x


def looks_like_tcga(x):
    """
    Return True if value resembles a TCGA barcode.
    """

    return (
        str(x)
        .replace(
            ".",
            "-"
        )
        .upper()
        .startswith(
            "TCGA-"
        )
    )


# =====================================================================
# miRNA analysis
# =====================================================================

def mirna_analysis(
    mirna_file,
    scores
):
    """
    Correlate TCGA OSCC miRNA expression with the Angio-EMT
    Interface score.

    Primary inclusion criterion:
        miRNA measured in >=20% of matched tumors.

    High-confidence criterion:
        coverage threshold satisfied
        AND FDR < 0.05
        AND |Spearman rho| >= 0.20
    """

    log.info(
        "=" * 70
    )

    log.info(
        "miRNA ANALYSIS"
    )

    log.info(
        "=" * 70
    )

    mirna_file = Path(
        mirna_file
    )

    # -----------------------------------------------------------------
    # Input checks
    # -----------------------------------------------------------------

    if not mirna_file.exists():

        raise FileNotFoundError(
            f"miRNA file does not exist: {mirna_file}"
        )

    if (
        scores is None
        or
        scores.empty
    ):

        raise ValueError(
            "Program-score dataframe is empty."
        )

    if (
        "Interface_score"
        not in scores.columns
    ):

        raise ValueError(
            "Interface_score not found in program-score dataframe."
        )

    # -----------------------------------------------------------------
    # Load miRNA data
    # -----------------------------------------------------------------

    mir = pd.read_csv(
        mirna_file,
        index_col=0
    )

    log.info(
        "Raw miRNA matrix shape: %d x %d",
        mir.shape[0],
        mir.shape[1]
    )

    # -----------------------------------------------------------------
    # Detect orientation
    # -----------------------------------------------------------------

    n_tcga_columns = sum(
        looks_like_tcga(x)
        for x in mir.columns
    )

    n_tcga_rows = sum(
        looks_like_tcga(x)
        for x in mir.index
    )

    log.info(
        "TCGA-like IDs: columns=%d, rows=%d",
        n_tcga_columns,
        n_tcga_rows
    )

    # Expected structure:
    # rows = miRNAs, columns = TCGA samples.
    if (
        n_tcga_rows
        >
        n_tcga_columns
    ):

        log.info(
            "TCGA samples detected in rows; transposing miRNA matrix."
        )

        mir = mir.T

    log.info(
        "miRNA matrix after orientation check: %d miRNAs x %d samples",
        mir.shape[0],
        mir.shape[1]
    )

    # Numeric conversion.
    mir = mir.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # -----------------------------------------------------------------
    # Build patient mappings
    # -----------------------------------------------------------------

    mir_patient = {}

    for col in mir.columns:

        patient = tcga_patient_id(
            col
        )

        # Keep first sample encountered per patient.
        # Current OSCC matrix is expected to already be primary-tumor filtered.
        if (
            patient
            not in mir_patient
        ):
            mir_patient[
                patient
            ] = col

    score_patient = {}

    for idx in scores.index:

        patient = tcga_patient_id(
            idx
        )

        if (
            patient
            not in score_patient
        ):
            score_patient[
                patient
            ] = idx

    common = sorted(
        set(
            mir_patient
        )
        &
        set(
            score_patient
        )
    )

    log.info(
        "Unique miRNA patients: %d",
        len(
            mir_patient
        )
    )

    log.info(
        "Unique score patients: %d",
        len(
            score_patient
        )
    )

    log.info(
        "Matched miRNA-score patients: %d",
        len(
            common
        )
    )

    # -----------------------------------------------------------------
    # Cohort-level minimum
    # -----------------------------------------------------------------

    if (
        len(common)
        <
        MIN_MATCHED_PATIENTS
    ):

        raise ValueError(
            "Too few matched miRNA patients: "
            f"{len(common)}"
        )

    # Publication-quality coverage threshold.
    min_mirna_samples = max(
        MIN_MATCHED_PATIENTS,
        int(
            np.ceil(
                MIN_COVERAGE_FRACTION
                *
                len(common)
            )
        )
    )

    log.info(
        "Minimum miRNA coverage threshold: %d patients (%.0f%% of matched cohort)",
        min_mirna_samples,
        MIN_COVERAGE_FRACTION
        *
        100
    )

    # For current 314 matched patients this evaluates to 63.

    # -----------------------------------------------------------------
    # Align matched samples
    # -----------------------------------------------------------------

    mcols = [
        mir_patient[
            patient
        ]
        for patient in common
    ]

    srows = [
        score_patient[
            patient
        ]
        for patient in common
    ]

    interface = pd.to_numeric(
        scores.loc[
            srows,
            "Interface_score"
        ],
        errors="coerce"
    ).to_numpy(
        dtype=float
    )

    n_interface = int(
        np.isfinite(
            interface
        ).sum()
    )

    log.info(
        "Interface measurements available: %d/%d",
        n_interface,
        len(
            interface
        )
    )

    # -----------------------------------------------------------------
    # miRNA coverage QC
    # -----------------------------------------------------------------

    coverage = (
        mir.loc[
            :,
            mcols
        ]
        .notna()
        .sum(
            axis=1
        )
    )

    coverage_table = pd.DataFrame({
        "miRNA": coverage.index,
        "N_nonmissing": coverage.values,
        "Fraction_nonmissing": (
            coverage.values
            /
            len(common)
        ),
        "Pass_primary_coverage": (
            coverage.values
            >=
            min_mirna_samples
        )
    })

    coverage_table = (
        coverage_table
        .sort_values(
            "N_nonmissing",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    coverage_table.to_csv(
        TABLES
        /
        "mirna_coverage_qc.csv",
        index=False
    )

    log.info(
        "miRNA coverage median N: %.1f",
        float(
            coverage.median()
        )
    )

    log.info(
        "miRNAs passing primary coverage threshold: %d/%d",
        int(
            (
                coverage
                >=
                min_mirna_samples
            ).sum()
        ),
        len(
            coverage
        )
    )

    # -----------------------------------------------------------------
    # Correlation testing
    # -----------------------------------------------------------------

    rows = []

    for mi in mir.index:

        x = pd.to_numeric(
            mir.loc[
                mi,
                mcols
            ],
            errors="coerce"
        ).to_numpy(
            dtype=float
        )

        valid = (
            np.isfinite(
                x
            )
            &
            np.isfinite(
                interface
            )
        )

        n_valid = int(
            valid.sum()
        )

        rho = np.nan
        p = np.nan
        status = "not_tested"

        if (
            n_valid
            <
            min_mirna_samples
        ):

            status = (
                "insufficient_samples"
            )

        else:

            xv = x[
                valid
            ]

            yv = interface[
                valid
            ]

            # Spearman undefined for constant vectors.
            if (
                np.unique(
                    xv
                ).size
                <
                2
                or
                np.unique(
                    yv
                ).size
                <
                2
            ):

                status = (
                    "constant_vector"
                )

            else:

                try:

                    rho, p = spearmanr(
                        xv,
                        yv
                    )

                    rho = float(
                        rho
                    )

                    p = float(
                        p
                    )

                    if (
                        np.isfinite(
                            rho
                        )
                        and
                        np.isfinite(
                            p
                        )
                    ):

                        status = (
                            "tested"
                        )

                    else:

                        rho = np.nan
                        p = np.nan
                        status = (
                            "invalid_result"
                        )

                except Exception as e:

                    log.warning(
                        "Spearman failed for %s (N=%d): %s",
                        mi,
                        n_valid,
                        e
                    )

                    rho = np.nan
                    p = np.nan
                    status = (
                        "spearman_error"
                    )

        rows.append({
            "miRNA": mi,
            "N": n_valid,
            "Coverage_fraction": (
                n_valid
                /
                len(common)
            ),
            "Pass_primary_coverage": (
                n_valid
                >=
                min_mirna_samples
            ),
            "Interface_rho": rho,
            "pvalue": p,
            "Status": status
        })

    out = pd.DataFrame(
        rows
    )

    # -----------------------------------------------------------------
    # BH-FDR
    # -----------------------------------------------------------------

    out[
        "FDR"
    ] = np.nan

    valid_p = (
        out[
            "pvalue"
        ].notna()
        &
        np.isfinite(
            out[
                "pvalue"
            ]
        )
    )

    n_tests = int(
        valid_p.sum()
    )

    log.info(
        "Valid miRNA statistical tests: %d",
        n_tests
    )

    if (
        n_tests
        >
        0
    ):

        out.loc[
            valid_p,
            "FDR"
        ] = bh(
            out.loc[
                valid_p,
                "pvalue"
            ].to_numpy(
                dtype=float
            )
        )

    # -----------------------------------------------------------------
    # Final classifications
    # -----------------------------------------------------------------

    out[
        "Significant_FDR05"
    ] = (
        out[
            "FDR"
        ]
        <
        FDR_THRESHOLD
    )

    out[
        "Moderate_effect"
    ] = (
        out[
            "Interface_rho"
        ]
        .abs()
        >=
        EFFECT_SIZE_THRESHOLD
    )

    out[
        "High_confidence"
    ] = (
        out[
            "Pass_primary_coverage"
        ]
        &
        out[
            "Significant_FDR05"
        ]
        &
        out[
            "Moderate_effect"
        ]
    )

    out[
        "Direction"
    ] = np.where(
        out[
            "Interface_rho"
        ]
        >
        0,
        "Positive",
        np.where(
            out[
                "Interface_rho"
            ]
            <
            0,
            "Negative",
            "Undefined"
        )
    )

    # -----------------------------------------------------------------
    # Sort
    # -----------------------------------------------------------------

    out = (
        out
        .sort_values(
            by=[
                "FDR",
                "pvalue",
                "Interface_rho"
            ],
            ascending=[
                True,
                True,
                False
            ],
            na_position="last"
        )
        .reset_index(
            drop=True
        )
    )

    # -----------------------------------------------------------------
    # Save tables
    # -----------------------------------------------------------------

    out.to_csv(
        TABLES
        /
        "mirna_interface_correlations.csv",
        index=False
    )

    tested = (
        out.loc[
            out[
                "Status"
            ]
            ==
            "tested"
        ]
        .copy()
    )

    tested.to_csv(
        TABLES
        /
        "mirna_interface_correlations_tested.csv",
        index=False
    )

    sig = (
        out.loc[
            out[
                "Significant_FDR05"
            ]
        ]
        .copy()
    )

    sig.to_csv(
        TABLES
        /
        "mirna_interface_correlations_FDR05.csv",
        index=False
    )

    high = (
        out.loc[
            out[
                "High_confidence"
            ]
        ]
        .copy()
    )

    high.to_csv(
        TABLES
        /
        "mirna_interface_high_confidence.csv",
        index=False
    )

    # -----------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------

    summary = pd.DataFrame([
        {
            "Matched_patients": len(
                common
            ),
            "Coverage_fraction_required": (
                MIN_COVERAGE_FRACTION
            ),
            "Minimum_patients_per_miRNA": (
                min_mirna_samples
            ),
            "Total_miRNAs": len(
                out
            ),
            "miRNAs_tested": len(
                tested
            ),
            "FDR05_miRNAs": len(
                sig
            ),
            "High_confidence_miRNAs": len(
                high
            ),
            "FDR_threshold": (
                FDR_THRESHOLD
            ),
            "Effect_size_threshold_abs_rho": (
                EFFECT_SIZE_THRESHOLD
            )
        }
    ])

    summary.to_csv(
        TABLES
        /
        "mirna_analysis_summary.csv",
        index=False
    )

    # -----------------------------------------------------------------
    # Logging summary
    # -----------------------------------------------------------------

    log.info(
        "Total miRNAs: %d",
        len(
            out
        )
    )

    log.info(
        "miRNAs tested: %d",
        len(
            tested
        )
    )

    log.info(
        "Skipped for insufficient coverage: %d",
        int(
            (
                out[
                    "Status"
                ]
                ==
                "insufficient_samples"
            ).sum()
        )
    )

    log.info(
        "Skipped constant vectors: %d",
        int(
            (
                out[
                    "Status"
                ]
                ==
                "constant_vector"
            ).sum()
        )
    )

    log.info(
        "FDR < %.2f miRNAs: %d",
        FDR_THRESHOLD,
        len(
            sig
        )
    )

    log.info(
        "High-confidence miRNAs "
        "(coverage>=%.0f%%, FDR<%.2f, |rho|>=%.2f): %d",
        MIN_COVERAGE_FRACTION
        *
        100,
        FDR_THRESHOLD,
        EFFECT_SIZE_THRESHOLD,
        len(
            high
        )
    )

    # -----------------------------------------------------------------
    # Publication figure
    # -----------------------------------------------------------------

    plot_df = (
        tested
        .dropna(
            subset=[
                "Interface_rho",
                "FDR"
            ]
        )
        .copy()
    )

    if not plot_df.empty:

        publication_style()

        plot_df[
            "minus_log10_FDR"
        ] = (
            -np.log10(
                plot_df[
                    "FDR"
                ]
                .clip(
                    lower=1e-300
                )
            )
        )

        fig, ax = plt.subplots(
            figsize=(
                6.2,
                5.0
            )
        )

        ax.scatter(
            plot_df[
                "Interface_rho"
            ],
            plot_df[
                "minus_log10_FDR"
            ],
            s=18,
            alpha=0.60,
            edgecolors="none"
        )

        ax.axvline(
            0,
            linewidth=0.8,
            linestyle="--"
        )

        ax.axvline(
            EFFECT_SIZE_THRESHOLD,
            linewidth=0.8,
            linestyle=":"
        )

        ax.axvline(
            -EFFECT_SIZE_THRESHOLD,
            linewidth=0.8,
            linestyle=":"
        )

        ax.axhline(
            -np.log10(
                FDR_THRESHOLD
            ),
            linewidth=0.8,
            linestyle="--"
        )

        ax.set_xlabel(
            "Spearman rho with Angio-EMT Interface"
        )

        ax.set_ylabel(
            "-log10(FDR)"
        )

        ax.set_title(
            "miRNA regulation of the Angio-EMT interface"
        )

        fig.tight_layout()

        fig.savefig(
            FIGURES
            /
            "mirna_interface_correlations.png",
            dpi=300,
            bbox_inches="tight"
        )

        fig.savefig(
            FIGURES
            /
            "mirna_interface_correlations.pdf",
            bbox_inches="tight"
        )

        plt.close(
            fig
        )

    log.info(
        "miRNA analysis complete"
    )

    return out


# =====================================================================
# Standalone execution
# =====================================================================

def main():

    if not SCORES_FILE.exists():

        raise FileNotFoundError(
            f"Program score file not found: {SCORES_FILE}"
        )

    scores = pd.read_csv(
        SCORES_FILE,
        index_col=0
    )

    result = mirna_analysis(
        MIRNA_FILE,
        scores
    )

    print()

    print(
        "miRNA analysis finished successfully."
    )

    print(
        f"Results written to: {TABLES}"
    )

    print(
        f"Figures written to: {FIGURES}"
    )

    print(
        f"Total result rows: {len(result)}"
    )


if __name__ == "__main__":
    main()
