#!/usr/bin/env python3
"""
Robust methylation analysis for OSCC Paper 1.

This module fixes the current methylation-stage problems by:
1. Reading the methylation file as TAB-separated, despite its .csv extension.
2. Matching TCGA methylation samples to Interface-score samples at patient level.
3. Processing ~485k CpGs in chunks to avoid loading/ranking the full matrix at once.
4. Filtering very sparse CpGs.
5. Median-imputing remaining within-CpG missing values, matching the original pipeline logic.
6. Computing vectorized Spearman correlations with the Angio-EMT Interface score.
7. Applying BH-FDR only to valid tests.
8. Saving both exploratory and high-confidence methylation hits.
9. Annotating CpGs to genes when a 450K annotation file is available.

Expected project root:
    /blue/rcstudents/sr.das/oscc_project
"""

from pathlib import Path
import logging
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import t as t_dist


# =====================================================================
# Project configuration
# =====================================================================

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

METH_FILE = (
    ROOT
    / "data_raw"
    / "methylation"
    / "methylation.csv"
)

ANNOT_FILE = (
    ROOT
    / "data_raw"
    / "annotation"
    / "450k_annotation.csv"
)

TABLES = (
    ROOT
    / "tables"
    / "paper1_nature"
)

TABLES.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# Analysis settings
# =====================================================================

CHUNK_SIZE = 5000

# Require each CpG to have observed beta values in at least 20% of
# matched patients. Dense TCGA methylation data will usually far exceed this.
MIN_CPG_COVERAGE_FRACTION = 0.20
MIN_MATCHED_PATIENTS = 20

FDR_THRESHOLD = 0.05
EFFECT_SIZE_THRESHOLD = 0.20

# Keep the original exploratory screen for continuity with the old pipeline.
DISCOVERY_P_THRESHOLD = 1e-4


# =====================================================================
# Logging
# =====================================================================

log = logging.getLogger("paper1_methylation")

if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )


# =====================================================================
# Helpers
# =====================================================================

def tcga_patient(x):
    """
    Convert a TCGA sample barcode to patient-level ID.

    Examples
    --------
    TCGA-BA-5149-01 -> TCGA-BA-5149
    TCGA-BA-5149-01A-01D-XXXX-05 -> TCGA-BA-5149
    """
    x = (
        str(x)
        .strip()
        .replace(".", "-")
        .upper()
    )

    parts = x.split("-")

    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])

    return x


def build_patient_map(columns):
    """
    Build deterministic patient -> sample mapping.

    If multiple columns map to one patient, prefer a sample whose
    sample-type component begins with 01 (primary tumor).
    """
    mapping = {}

    for col in columns:
        patient = tcga_patient(col)
        text = str(col).replace(".", "-").upper()
        parts = text.split("-")

        if patient not in mapping:
            mapping[patient] = col
            continue

        old_text = str(
            mapping[patient]
        ).replace(".", "-").upper()

        old_parts = old_text.split("-")

        new_primary = (
            len(parts) >= 4
            and parts[3].startswith("01")
        )

        old_primary = (
            len(old_parts) >= 4
            and old_parts[3].startswith("01")
        )

        if new_primary and not old_primary:
            mapping[patient] = col

    return mapping


def bh(pvalues):
    """
    Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    pvalues : array-like
        Finite p-values only.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in original order.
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


def detect_delimiter(path):
    """
    Detect whether a small annotation/input text file is tab- or comma-delimited.
    """
    path = Path(path)

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as handle:
        line = handle.readline()

    if line.count("\t") > line.count(","):
        return "\t"

    return ","


def read_annotation(path):
    """
    Read CpG annotation with simple delimiter detection.
    """
    path = Path(path)

    sep = detect_delimiter(
        path
    )

    log.info(
        "Reading 450K annotation with delimiter %r",
        sep
    )

    ann = pd.read_csv(
        path,
        sep=sep,
        index_col=0,
        low_memory=False
    )

    ann.index = ann.index.astype(
        str
    )

    return ann


# =====================================================================
# Chunk-level correlation
# =====================================================================

def process_chunk(
    chunk,
    meth_columns,
    y,
    min_cpg_samples
):
    """
    Process one CpG chunk and return gene-independent CpG statistics.

    The original pipeline median-imputed missing beta values before
    rank transformation. This function retains that logic, but does
    so per chunk to control memory use.
    """

    # Restrict to aligned methylation sample columns.
    chunk = chunk.loc[
        :,
        meth_columns
    ]

    # Convert beta values to numeric.
    chunk = chunk.apply(
        pd.to_numeric,
        errors="coerce"
    )

    beta = chunk.to_numpy(
        dtype=float
    )

    # Invalid methylation beta values are treated as missing.
    invalid_beta = (
        (beta < 0)
        |
        (beta > 1)
    )

    if invalid_beta.any():
        beta[
            invalid_beta
        ] = np.nan

    # Number of actually observed values before imputation.
    n_nonmissing = np.sum(
        np.isfinite(beta),
        axis=1
    )

    coverage_fraction = (
        n_nonmissing
        /
        len(y)
    )

    # Require minimum observed coverage.
    coverage_ok = (
        n_nonmissing
        >=
        min_cpg_samples
    )

    # Row medians for within-CpG imputation.
    with np.errstate(
        all="ignore"
    ):
        med = np.nanmedian(
            beta,
            axis=1
        )

    finite_median = np.isfinite(
        med
    )

    keep = (
        coverage_ok
        &
        finite_median
    )

    if not np.any(
        keep
    ):
        return pd.DataFrame(
            columns=[
                "CpG",
                "N",
                "Coverage_fraction",
                "Methylation_Interface_rho",
                "pvalue",
                "Status"
            ]
        )

    beta = beta[
        keep
    ]

    cpgs = chunk.index[
        keep
    ].astype(
        str
    )

    kept_n = n_nonmissing[
        keep
    ]

    kept_coverage = coverage_fraction[
        keep
    ]

    kept_med = med[
        keep
    ]

    # Median-impute remaining missing values in retained CpGs.
    missing = ~np.isfinite(
        beta
    )

    if missing.any():
        row_idx, col_idx = np.where(
            missing
        )

        beta[
            row_idx,
            col_idx
        ] = kept_med[
            row_idx
        ]

    # Exclude constant CpGs after imputation.
    variable = (
        np.std(
            beta,
            axis=1
        )
        >
        0
    )

    rows = []

    # Record constant rows so QC remains transparent.
    if np.any(
        ~variable
    ):
        for cpg, n_obs, cov in zip(
            cpgs[
                ~variable
            ],
            kept_n[
                ~variable
            ],
            kept_coverage[
                ~variable
            ]
        ):
            rows.append({
                "CpG": cpg,
                "N": int(
                    n_obs
                ),
                "Coverage_fraction": float(
                    cov
                ),
                "Methylation_Interface_rho": np.nan,
                "pvalue": np.nan,
                "Status": "constant_vector"
            })

    if not np.any(
        variable
    ):
        return pd.DataFrame(
            rows
        )

    beta_var = beta[
        variable
    ]

    cpg_var = cpgs[
        variable
    ]

    n_var = kept_n[
        variable
    ]

    cov_var = kept_coverage[
        variable
    ]

    # Spearman = Pearson correlation of ranks.
    ranks = np.apply_along_axis(
        rankdata,
        1,
        beta_var
    )

    yrank = rankdata(
        y
    )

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
        R
        @
        Y
    )

    denominator = np.sqrt(
        (R ** 2).sum(
            axis=1
        )
        *
        (Y ** 2).sum()
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):
        rho = (
            numerator
            /
            denominator
        )

    finite_rho = np.isfinite(
        rho
    )

    rho_safe = np.clip(
        rho,
        -0.999999,
        0.999999
    )

    n = len(
        y
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):
        tval = (
            rho_safe
            *
            np.sqrt(
                (n - 2)
                /
                (
                    1
                    -
                    rho_safe ** 2
                )
            )
        )

    p = (
        2
        *
        t_dist.sf(
            np.abs(
                tval
            ),
            df=n - 2
        )
    )

    for (
        cpg,
        n_obs,
        cov,
        r,
        pv,
        valid_r
    ) in zip(
        cpg_var,
        n_var,
        cov_var,
        rho,
        p,
        finite_rho
    ):
        if valid_r and np.isfinite(
            pv
        ):
            status = "tested"
            r_out = float(
                r
            )
            p_out = float(
                pv
            )
        else:
            status = "invalid_result"
            r_out = np.nan
            p_out = np.nan

        rows.append({
            "CpG": cpg,
            "N": int(
                n_obs
            ),
            "Coverage_fraction": float(
                cov
            ),
            "Methylation_Interface_rho": r_out,
            "pvalue": p_out,
            "Status": status
        })

    return pd.DataFrame(
        rows
    )



def build_cpg_annotation_map(annotation_file, target_cpgs=None):
    """
    Build a CpG -> gene annotation table robustly.

    The Illumina 450K annotation used in this project stores CpG probe IDs
    in the 'Name' column, not in the dataframe index. This helper detects
    the CpG-ID column and the gene-symbol column explicitly.

    Parameters
    ----------
    annotation_file : path-like
        450K annotation file.
    target_cpgs : iterable or None
        Optional CpG set used to choose the annotation column with maximal
        overlap.

    Returns
    -------
    map_df : pandas.DataFrame
        Columns: CpG, Gene_annotation
    metadata : dict
        Annotation-column metadata and overlap information.
    """
    annotation_file = Path(annotation_file)

    sep = detect_delimiter(annotation_file)

    log.info(
        "Reading 450K annotation with delimiter %r",
        sep
    )

    ann = pd.read_csv(
        annotation_file,
        sep=sep,
        low_memory=False
    )

    if ann.empty:
        raise ValueError(
            "450K annotation file is empty."
        )

    target_set = None

    if target_cpgs is not None:
        target_set = set(
            pd.Series(
                list(target_cpgs),
                dtype="object"
            )
            .dropna()
            .astype(str)
        )

    # -------------------------------------------------------------
    # Detect CpG probe-ID column.
    # Prefer columns dominated by cg... values and, when target CpGs
    # are provided, the column with maximal direct overlap.
    # -------------------------------------------------------------

    candidates = []

    for col in ann.columns:
        vals = (
            ann[col]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if len(vals) == 0:
            continue

        cg_fraction = float(
            vals.str.lower()
            .str.startswith("cg")
            .mean()
        )

        overlap = 0

        if target_set is not None:
            overlap = len(
                target_set
                &
                set(vals)
            )

        if cg_fraction >= 0.10 or overlap > 0:
            candidates.append(
                (
                    col,
                    overlap,
                    cg_fraction
                )
            )

    if not candidates:
        raise ValueError(
            "Could not identify a CpG probe-ID column in the 450K annotation."
        )

    # Maximize overlap first, then cg fraction.
    candidates = sorted(
        candidates,
        key=lambda x: (
            x[1],
            x[2]
        ),
        reverse=True
    )

    cpg_col, cpg_overlap, cpg_fraction = candidates[0]

    log.info(
        "Detected annotation CpG column: %s | cg fraction=%.4f | target overlap=%d",
        cpg_col,
        cpg_fraction,
        cpg_overlap
    )

    # -------------------------------------------------------------
    # Detect gene-symbol annotation column.
    # -------------------------------------------------------------

    possible_gene_columns = [
        "UCSC_RefGene_Name",
        "gene_symbol",
        "Gene",
        "gene",
        "Gene_Symbol"
    ]

    gene_col = next(
        (
            col
            for col in possible_gene_columns
            if col in ann.columns
        ),
        None
    )

    if gene_col is None:
        raise ValueError(
            "Could not identify a gene-symbol column in the 450K annotation."
        )

    log.info(
        "Detected annotation gene column: %s",
        gene_col
    )

    map_df = ann[
        [
            cpg_col,
            gene_col
        ]
    ].copy()

    map_df = map_df.rename(
        columns={
            cpg_col: "CpG",
            gene_col: "Gene_annotation"
        }
    )

    map_df["CpG"] = (
        map_df["CpG"]
        .astype(str)
        .str.strip()
    )

    map_df["Gene_annotation"] = (
        map_df["Gene_annotation"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    map_df = map_df[
        map_df["CpG"]
        .str.lower()
        .str.startswith("cg")
    ].copy()

    map_df = map_df.drop_duplicates(
        subset=[
            "CpG"
        ],
        keep="first"
    )

    metadata = {
        "CpG_column": cpg_col,
        "Gene_column": gene_col,
        "CpG_fraction": cpg_fraction,
        "Target_overlap": int(
            cpg_overlap
        ),
        "Annotation_rows": int(
            len(
                ann
            )
        ),
        "Annotation_unique_CpGs": int(
            map_df["CpG"]
            .nunique()
        )
    }

    return map_df, metadata


# =====================================================================
# Main methylation analysis
# =====================================================================

def methylation_analysis(
    scores,
    meth_file=METH_FILE,
    annotation_file=ANNOT_FILE,
    tables_dir=TABLES,
    chunk_size=CHUNK_SIZE,
    min_coverage_fraction=MIN_CPG_COVERAGE_FRACTION,
    min_matched_patients=MIN_MATCHED_PATIENTS,
    fdr_threshold=FDR_THRESHOLD,
    effect_size_threshold=EFFECT_SIZE_THRESHOLD,
    discovery_p_threshold=DISCOVERY_P_THRESHOLD
):
    """
    Genome-wide methylation association with the Angio-EMT Interface score.

    Returns
    -------
    pandas.DataFrame
        CpG-level result table.
    """

    global TABLES

    TABLES = Path(
        tables_dir
    )

    TABLES.mkdir(
        parents=True,
        exist_ok=True
    )

    meth_file = Path(
        meth_file
    )

    annotation_file = Path(
        annotation_file
    )

    log.info(
        "=" * 70
    )

    log.info(
        "METHYLATION ANALYSIS"
    )

    log.info(
        "=" * 70
    )

    if not meth_file.exists():
        log.warning(
            "Methylation file not found: %s",
            meth_file
        )
        return None

    if scores is None or scores.empty:
        raise ValueError(
            "Program-score dataframe is empty."
        )

    if "Interface_score" not in scores.columns:
        raise ValueError(
            "Interface_score not found in score dataframe."
        )

    # -----------------------------------------------------------------
    # Read header only — IMPORTANT: methylation.csv is tab-separated.
    # -----------------------------------------------------------------

    header = pd.read_csv(
        meth_file,
        sep="\t",
        nrows=0
    )

    if header.shape[1] < 2:
        raise ValueError(
            "Methylation file parsed into fewer than 2 columns. "
            "Expected a TAB-separated matrix with CpGs in the first column."
        )

    first_column = header.columns[
        0
    ]

    methylation_columns = list(
        header.columns[
            1:
        ]
    )

    log.info(
        "Methylation header: first column=%s, sample columns=%d",
        first_column,
        len(
            methylation_columns
        )
    )

    # -----------------------------------------------------------------
    # Patient matching
    # -----------------------------------------------------------------

    mpatient = build_patient_map(
        methylation_columns
    )

    spatient = build_patient_map(
        scores.index
    )

    common = sorted(
        set(
            mpatient
        )
        &
        set(
            spatient
        )
    )

    log.info(
        "Unique methylation patients: %d",
        len(
            mpatient
        )
    )

    log.info(
        "Unique score patients: %d",
        len(
            spatient
        )
    )

    log.info(
        "Matched methylation-score patients: %d",
        len(
            common
        )
    )

    if len(
        common
    ) < min_matched_patients:
        raise ValueError(
            "Too few matched methylation-score patients: "
            f"{len(common)}"
        )

    min_cpg_samples = max(
        min_matched_patients,
        int(
            math.ceil(
                min_coverage_fraction
                *
                len(
                    common
                )
            )
        )
    )

    log.info(
        "Minimum CpG coverage threshold: %d patients (%.0f%% of matched cohort)",
        min_cpg_samples,
        min_coverage_fraction
        *
        100
    )

    meth_columns = [
        mpatient[
            x
        ]
        for x in common
    ]

    score_rows = [
        spatient[
            x
        ]
        for x in common
    ]

    y = pd.to_numeric(
        scores.loc[
            score_rows,
            "Interface_score"
        ],
        errors="coerce"
    ).to_numpy(
        dtype=float
    )

    if not np.all(
        np.isfinite(
            y
        )
    ):
        raise ValueError(
            "Interface score contains missing/non-finite values "
            "for matched methylation patients."
        )

    if np.unique(
        y
    ).size < 2:
        raise ValueError(
            "Interface score is constant."
        )

    # -----------------------------------------------------------------
    # Stream methylation matrix in chunks
    # -----------------------------------------------------------------

    usecols = [
        first_column
    ] + meth_columns

    results = []

    total_rows_read = 0
    chunks_processed = 0

    reader = pd.read_csv(
        meth_file,
        sep="\t",
        index_col=0,
        usecols=usecols,
        chunksize=chunk_size,
        low_memory=False
    )

    for chunk in reader:
        chunks_processed += 1
        total_rows_read += len(
            chunk
        )

        chunk.index = chunk.index.astype(
            str
        )

        chunk_result = process_chunk(
            chunk,
            meth_columns,
            y,
            min_cpg_samples
        )

        if not chunk_result.empty:
            results.append(
                chunk_result
            )

        if (
            chunks_processed == 1
            or
            chunks_processed % 10 == 0
        ):
            log.info(
                "Processed methylation chunks: %d | CpGs read: %d",
                chunks_processed,
                total_rows_read
            )

    if not results:
        raise ValueError(
            "Methylation analysis produced no testable CpGs."
        )

    out = pd.concat(
        results,
        ignore_index=True
    )

    log.info(
        "Total methylation rows read: %d",
        total_rows_read
    )

    log.info(
        "CpGs retained after coverage/QC: %d",
        len(
            out
        )
    )

    # -----------------------------------------------------------------
    # FDR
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
        "Valid methylation statistical tests: %d",
        n_tests
    )

    if n_tests > 0:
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
    # Classification
    # -----------------------------------------------------------------

    out[
        "Discovery_hit"
    ] = (
        (
            out[
                "pvalue"
            ]
            <
            discovery_p_threshold
        )
        &
        (
            out[
                "Methylation_Interface_rho"
            ].abs()
            >=
            effect_size_threshold
        )
    )

    out[
        "High_confidence"
    ] = (
        (
            out[
                "FDR"
            ]
            <
            fdr_threshold
        )
        &
        (
            out[
                "Methylation_Interface_rho"
            ].abs()
            >=
            effect_size_threshold
        )
    )

    out[
        "Direction"
    ] = np.where(
        out[
            "Methylation_Interface_rho"
        ]
        >
        0,
        "Positive",
        np.where(
            out[
                "Methylation_Interface_rho"
            ]
            <
            0,
            "Negative",
            "Undefined"
        )
    )

    out = (
        out
        .sort_values(
            by=[
                "FDR",
                "pvalue"
            ],
            ascending=[
                True,
                True
            ],
            na_position="last"
        )
        .reset_index(
            drop=True
        )
    )

    # -----------------------------------------------------------------
    # Save primary tables
    # -----------------------------------------------------------------

    out.to_csv(
        TABLES
        /
        "methylation_cpg_correlations.csv",
        index=False
    )

    discovery = (
        out.loc[
            out[
                "Discovery_hit"
            ]
        ]
        .copy()
    )

    discovery.to_csv(
        TABLES
        /
        "significant_methylation_features.csv",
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
        "methylation_high_confidence.csv",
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
        "methylation_cpg_correlations_tested.csv",
        index=False
    )

    # -----------------------------------------------------------------
    # CpG -> gene annotation
    # -----------------------------------------------------------------

    annotation_gene_col = None
    annotation_cpg_col = None
    annotation_target_overlap = 0
    annotated_discovery = None
    annotated_high = None
    n_high_gene_links = 0

    if annotation_file.exists():

        try:

            map_df, ann_meta = build_cpg_annotation_map(
                annotation_file,
                target_cpgs=high["CpG"]
            )

            annotation_gene_col = ann_meta[
                "Gene_column"
            ]

            annotation_cpg_col = ann_meta[
                "CpG_column"
            ]

            annotation_target_overlap = ann_meta[
                "Target_overlap"
            ]

            # ---------------------------------------------------------
            # Direct annotation overlap QC
            # ---------------------------------------------------------

            high_overlap = int(
                high["CpG"]
                .astype(str)
                .isin(
                    set(
                        map_df["CpG"]
                    )
                )
                .sum()
            )

            discovery_overlap = int(
                discovery["CpG"]
                .astype(str)
                .isin(
                    set(
                        map_df["CpG"]
                    )
                )
                .sum()
            )

            log.info(
                "High-confidence CpGs overlapping 450K annotation: %d/%d",
                high_overlap,
                len(
                    high
                )
            )

            log.info(
                "Exploratory CpGs overlapping 450K annotation: %d/%d",
                discovery_overlap,
                len(
                    discovery
                )
            )

            annotated_discovery = discovery.merge(
                map_df,
                on="CpG",
                how="left",
                validate="many_to_one"
            )

            annotated_discovery.to_csv(
                TABLES
                /
                "significant_methylation_features_annotated.csv",
                index=False
            )

            annotated_high = high.merge(
                map_df,
                on="CpG",
                how="left",
                validate="many_to_one"
            )

            annotated_high.to_csv(
                TABLES
                /
                "methylation_high_confidence_annotated.csv",
                index=False
            )

            # ---------------------------------------------------------
            # Exploded CpG -> gene links
            # UCSC_RefGene_Name commonly contains semicolon-separated
            # gene symbols.
            # ---------------------------------------------------------

            links = annotated_high[
                [
                    "CpG",
                    "Gene_annotation",
                    "N",
                    "Coverage_fraction",
                    "Methylation_Interface_rho",
                    "pvalue",
                    "FDR",
                    "Direction"
                ]
            ].copy()

            links[
                "Gene"
            ] = (
                links[
                    "Gene_annotation"
                ]
                .fillna("")
                .astype(str)
                .str.split(";")
            )

            links = links.explode(
                "Gene"
            )

            links[
                "Gene"
            ] = (
                links[
                    "Gene"
                ]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.upper()
            )

            links = links[
                (
                    links[
                        "Gene"
                    ]
                    !=
                    ""
                )
                &
                (
                    links[
                        "Gene"
                    ]
                    !=
                    "NAN"
                )
            ].copy()

            links = links.drop(
                columns=[
                    "Gene_annotation"
                ]
            )

            links = links.drop_duplicates(
                subset=[
                    "CpG",
                    "Gene"
                ]
            )

            n_high_gene_links = int(
                len(
                    links
                )
            )

            links.to_csv(
                TABLES
                /
                "methylation_high_confidence_gene_links.csv",
                index=False
            )

            # ---------------------------------------------------------
            # Gene-level summary for downstream multiomics integration
            # ---------------------------------------------------------

            if not links.empty:

                gene_summary = (
                    links
                    .groupby(
                        "Gene",
                        as_index=False
                    )
                    .agg(
                        Methylation_CpG_count=(
                            "CpG",
                            "nunique"
                        ),
                        Methylation_best_abs_rho=(
                            "Methylation_Interface_rho",
                            lambda s: float(
                                np.nanmax(
                                    np.abs(
                                        pd.to_numeric(
                                            s,
                                            errors="coerce"
                                        )
                                    )
                                )
                            )
                        ),
                        Methylation_min_FDR=(
                            "FDR",
                            "min"
                        ),
                        Methylation_positive_CpGs=(
                            "Direction",
                            lambda s: int(
                                (
                                    s
                                    ==
                                    "Positive"
                                ).sum()
                            )
                        ),
                        Methylation_negative_CpGs=(
                            "Direction",
                            lambda s: int(
                                (
                                    s
                                    ==
                                    "Negative"
                                ).sum()
                            )
                        )
                    )
                    .sort_values(
                        [
                            "Methylation_min_FDR",
                            "Methylation_best_abs_rho"
                        ],
                        ascending=[
                            True,
                            False
                        ]
                    )
                    .reset_index(
                        drop=True
                    )
                )

                gene_summary.to_csv(
                    TABLES
                    /
                    "methylation_gene_level_summary.csv",
                    index=False
                )

            else:

                pd.DataFrame(
                    columns=[
                        "Gene",
                        "Methylation_CpG_count",
                        "Methylation_best_abs_rho",
                        "Methylation_min_FDR",
                        "Methylation_positive_CpGs",
                        "Methylation_negative_CpGs"
                    ]
                ).to_csv(
                    TABLES
                    /
                    "methylation_gene_level_summary.csv",
                    index=False
                )

            log.info(
                "High-confidence CpG-gene links: %d",
                n_high_gene_links
            )

        except Exception as exc:

            log.exception(
                "CpG annotation failed: %s",
                exc
            )

    else:

        log.warning(
            "450K annotation file not found: %s",
            annotation_file
        )

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    summary = pd.DataFrame([
        {
            "Methylation_sample_columns": int(
                len(
                    methylation_columns
                )
            ),
            "Matched_methylation_score_patients": int(
                len(
                    common
                )
            ),
            "Minimum_CpG_samples": int(
                min_cpg_samples
            ),
            "Minimum_CpG_coverage_fraction": float(
                min_coverage_fraction
            ),
            "Total_CpG_rows_read": int(
                total_rows_read
            ),
            "CpGs_retained_after_QC": int(
                len(
                    out
                )
            ),
            "CpGs_tested": int(
                (
                    out[
                        "Status"
                    ]
                    ==
                    "tested"
                ).sum()
            ),
            "Exploratory_discovery_hits": int(
                out[
                    "Discovery_hit"
                ].sum()
            ),
            "High_confidence_CpGs": int(
                out[
                    "High_confidence"
                ].sum()
            ),
            "FDR_threshold": float(
                fdr_threshold
            ),
            "Effect_size_threshold_abs_rho": float(
                effect_size_threshold
            ),
            "Exploratory_p_threshold": float(
                discovery_p_threshold
            ),
            "Annotation_gene_column": (
                annotation_gene_col
                if annotation_gene_col is not None
                else ""
            ),
            "Annotation_CpG_column": (
                annotation_cpg_col
                if annotation_cpg_col is not None
                else ""
            ),
            "Annotation_target_overlap": int(
                annotation_target_overlap
            ),
            "High_confidence_CpG_gene_links": int(
                n_high_gene_links
            ),
            "Chunk_size": int(
                chunk_size
            )
        }
    ])

    summary.to_csv(
        TABLES
        /
        "methylation_analysis_summary.csv",
        index=False
    )

    log.info(
        "CpGs tested: %d",
        int(
            (
                out[
                    "Status"
                ]
                ==
                "tested"
            ).sum()
        )
    )

    log.info(
        "Exploratory methylation hits (p<%.1e, |rho|>=%.2f): %d",
        discovery_p_threshold,
        effect_size_threshold,
        int(
            out[
                "Discovery_hit"
            ].sum()
        )
    )

    log.info(
        "High-confidence methylation CpGs (FDR<%.2f, |rho|>=%.2f): %d",
        fdr_threshold,
        effect_size_threshold,
        int(
            out[
                "High_confidence"
            ].sum()
        )
    )

    log.info(
        "Methylation analysis complete"
    )

    return out


# =====================================================================
# Standalone execution
# =====================================================================

def main():
    scores_file = (
        ROOT
        / "tables"
        / "paper1_nature"
        / "program_scores.csv"
    )

    if not scores_file.exists():
        raise FileNotFoundError(
            f"Program score file not found: {scores_file}"
        )

    scores = pd.read_csv(
        scores_file,
        index_col=0
    )

    result = methylation_analysis(
        scores
    )

    print()

    print(
        "Methylation analysis finished successfully."
    )

    print(
        f"Results written to: {TABLES}"
    )

    print(
        "Output rows:",
        len(
            result
        )
        if result is not None
        else 0
    )


if __name__ == "__main__":
    main()
