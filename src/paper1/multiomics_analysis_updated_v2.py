#!/usr/bin/env python3
"""
Robust gene-level multiomics integration for OSCC Paper 1.

This module integrates:
    1. RNA bridge-gene evidence (required)
    2. CNV-expression evidence
    3. CpG methylation -> gene evidence
    4. miRNA evidence ONLY when an explicit gene-level miRNA mapping exists

Important scientific rule
-------------------------
The current high-confidence miRNA table contains miRNA -> Interface correlations,
not miRNA -> gene target mappings. Therefore this module does NOT fabricate
gene-level miRNA support from that table. It records that the miRNA layer is
available, but gene-level miRNA evidence remains zero unless a separate
gene-level miRNA support table exists.

The module preserves backward-compatible columns needed by the existing master
pipeline, including:
    RNA_evidence
    CNV_evidence
    miRNA_layer_available
    Methylation_layer_available
    Multiomics_score

It also adds richer quantitative columns and an equal-weight percentile-based
Integrated_rank_score.
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd


# =====================================================================
# Project configuration
# =====================================================================

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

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
# Thresholds
# =====================================================================

FDR_THRESHOLD = 0.05
CNV_RHO_THRESHOLD = 0.20
METHYLATION_RHO_THRESHOLD = 0.20


# =====================================================================
# Logging
# =====================================================================

log = logging.getLogger("paper1_multiomics")

if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )


# =====================================================================
# Helpers
# =====================================================================

def clean_gene(x):
    """
    Conservative gene-symbol normalization for cross-omics merging.
    """
    x = str(x).strip()

    if "|" in x:
        x = x.split("|", 1)[0]

    return x.strip().upper()


def numeric(series):
    """
    Convert a pandas Series to numeric safely.
    """
    return pd.to_numeric(
        series,
        errors="coerce"
    )


def percentile_strength(
    series,
    mask=None,
    absolute=False
):
    """
    Convert a quantitative evidence vector to 0-1 percentile strength.

    Values outside mask are assigned 0. Missing values are assigned 0.
    No biological weighting is imposed; this is only a within-layer
    percentile used for transparent rank aggregation.
    """
    s = numeric(
        series
    ).copy()

    if absolute:
        s = s.abs()

    out = pd.Series(
        0.0,
        index=s.index,
        dtype=float
    )

    valid = s.notna() & np.isfinite(
        s
    )

    if mask is not None:
        valid &= pd.Series(
            mask,
            index=s.index
        ).fillna(
            False
        ).astype(
            bool
        )

    if valid.sum() == 0:
        return out

    out.loc[
        valid
    ] = s.loc[
        valid
    ].rank(
        method="average",
        pct=True
    )

    return out


def first_existing_column(
    df,
    candidates
):
    for col in candidates:
        if col in df.columns:
            return col

    return None


def deduplicate_by_best(
    df,
    gene_col="Gene",
    fdr_col=None,
    score_col=None
):
    """
    Deterministically reduce duplicate gene rows.

    Preference:
      1. lowest FDR, if supplied
      2. highest score, if supplied
      3. first row
    """
    x = df.copy()

    sort_cols = []
    ascending = []

    if (
        fdr_col is not None
        and
        fdr_col in x.columns
    ):
        sort_cols.append(
            fdr_col
        )
        ascending.append(
            True
        )

    if (
        score_col is not None
        and
        score_col in x.columns
    ):
        sort_cols.append(
            score_col
        )
        ascending.append(
            False
        )

    if sort_cols:
        x = x.sort_values(
            sort_cols,
            ascending=ascending,
            na_position="last"
        )

    x = x.drop_duplicates(
        subset=[
            gene_col
        ],
        keep="first"
    )

    return x


# =====================================================================
# RNA bridge evidence
# =====================================================================

def prepare_bridges(
    bridges
):
    if bridges is None or bridges.empty:
        raise ValueError(
            "Bridge-gene dataframe is empty."
        )

    if "Gene" not in bridges.columns:
        raise ValueError(
            "Bridge-gene dataframe must contain a 'Gene' column."
        )

    master = bridges.copy()

    master["Gene"] = (
        master["Gene"]
        .map(
            clean_gene
        )
    )

    master = master[
        master["Gene"]
        !=
        ""
    ].copy()

    # Derive Bridge_score only if the existing pipeline did not provide it.
    if "Bridge_score" not in master.columns:

        angio_col = first_existing_column(
            master,
            [
                "Angio_rho",
                "Angiogenesis_rho",
                "Angio_Rho",
                "rho_angio"
            ]
        )

        emt_col = first_existing_column(
            master,
            [
                "EMT_rho",
                "EMT_Rho",
                "rho_emt"
            ]
        )

        if (
            angio_col is not None
            and
            emt_col is not None
        ):
            master["Bridge_score"] = (
                numeric(
                    master[
                        angio_col
                    ]
                ).abs()
                +
                numeric(
                    master[
                        emt_col
                    ]
                ).abs()
            ) / 2.0

        else:
            # Fallback only for compatibility; all bridge genes remain valid.
            master["Bridge_score"] = 1.0

    master["Bridge_score"] = numeric(
        master["Bridge_score"]
    )

    master = deduplicate_by_best(
        master,
        gene_col="Gene",
        score_col="Bridge_score"
    )

    master = master.reset_index(
        drop=True
    )

    master["RNA_evidence"] = 1

    return master


# =====================================================================
# CNV evidence
# =====================================================================

def prepare_cnv(
    cnv
):
    if cnv is None or cnv.empty:
        return None

    if "Gene" not in cnv.columns:
        log.warning(
            "CNV table has no Gene column; CNV gene-level evidence unavailable."
        )
        return None

    x = cnv.copy()

    x["Gene"] = (
        x["Gene"]
        .map(
            clean_gene
        )
    )

    if "CNV_support" not in x.columns:

        if (
            "FDR" in x.columns
            and
            "CNV_expression_rho" in x.columns
        ):
            x["CNV_support"] = (
                (
                    numeric(
                        x["FDR"]
                    )
                    <
                    FDR_THRESHOLD
                )
                &
                (
                    numeric(
                        x[
                            "CNV_expression_rho"
                        ]
                    )
                    >
                    CNV_RHO_THRESHOLD
                )
            )

        else:
            x["CNV_support"] = False

    x["CNV_support"] = (
        x["CNV_support"]
        .fillna(
            False
        )
        .astype(
            bool
        )
    )

    if "FDR" in x.columns:
        x = x.rename(
            columns={
                "FDR": "CNV_FDR"
            }
        )

    keep = [
        c
        for c in [
            "Gene",
            "N",
            "CNV_expression_rho",
            "pvalue",
            "CNV_FDR",
            "Amplification_fraction",
            "Gain_fraction",
            "Deletion_fraction",
            "Deep_deletion_fraction",
            "Status",
            "CNV_support"
        ]
        if c in x.columns
    ]

    x = x[
        keep
    ].copy()

    x = deduplicate_by_best(
        x,
        gene_col="Gene",
        fdr_col=(
            "CNV_FDR"
            if "CNV_FDR" in x.columns
            else None
        ),
        score_col=(
            "CNV_expression_rho"
            if "CNV_expression_rho" in x.columns
            else None
        )
    )

    return x


# =====================================================================
# Methylation gene evidence
# =====================================================================

def derive_methylation_gene_summary_from_links(
    links_file
):
    links = pd.read_csv(
        links_file,
        low_memory=False
    )

    if links.empty or "Gene" not in links.columns:
        return None

    links["Gene"] = (
        links["Gene"]
        .map(
            clean_gene
        )
    )

    links = links[
        links["Gene"]
        !=
        ""
    ].copy()

    if "Methylation_Interface_rho" not in links.columns:
        return None

    if "FDR" not in links.columns:
        return None

    summary = (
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
                            numeric(
                                s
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
                "Methylation_Interface_rho",
                lambda s: int(
                    (
                        numeric(
                            s
                        )
                        >
                        0
                    ).sum()
                )
            ),
            Methylation_negative_CpGs=(
                "Methylation_Interface_rho",
                lambda s: int(
                    (
                        numeric(
                            s
                        )
                        <
                        0
                    ).sum()
                )
            )
        )
    )

    return summary


def prepare_methylation_gene_summary(
    tables_dir
):
    tables_dir = Path(
        tables_dir
    )

    summary_file = (
        tables_dir
        /
        "methylation_gene_level_summary.csv"
    )

    links_file = (
        tables_dir
        /
        "methylation_high_confidence_gene_links.csv"
    )

    if summary_file.exists():

        x = pd.read_csv(
            summary_file,
            low_memory=False
        )

        log.info(
            "Using methylation gene summary: %s",
            summary_file
        )

    elif links_file.exists():

        log.info(
            "Deriving methylation gene summary from: %s",
            links_file
        )

        x = derive_methylation_gene_summary_from_links(
            links_file
        )

        if x is not None:
            x.to_csv(
                summary_file,
                index=False
            )

    else:

        return None

    if (
        x is None
        or
        x.empty
        or
        "Gene" not in x.columns
    ):
        return None

    x["Gene"] = (
        x["Gene"]
        .map(
            clean_gene
        )
    )

    x = x[
        x["Gene"]
        !=
        ""
    ].copy()

    # The summary was created from high-confidence CpGs, but retain an
    # explicit support definition for reproducibility.
    x["Methylation_support"] = (
        (
            numeric(
                x[
                    "Methylation_min_FDR"
                ]
            )
            <
            FDR_THRESHOLD
        )
        &
        (
            numeric(
                x[
                    "Methylation_best_abs_rho"
                ]
            )
            >=
            METHYLATION_RHO_THRESHOLD
        )
        &
        (
            numeric(
                x[
                    "Methylation_CpG_count"
                ]
            )
            >
            0
        )
    )

    x = deduplicate_by_best(
        x,
        gene_col="Gene",
        fdr_col="Methylation_min_FDR",
        score_col="Methylation_best_abs_rho"
    )

    return x


# =====================================================================
# Optional explicit miRNA -> gene evidence
# =====================================================================

def prepare_mirna_gene_support(
    tables_dir
):
    """
    Use gene-level miRNA evidence only if an explicit gene mapping table exists.

    The current mirna_interface_high_confidence.csv is NOT gene-level and is
    intentionally not converted into target-gene support here.
    """
    tables_dir = Path(
        tables_dir
    )

    candidates = [
        tables_dir / "mirna_gene_level_summary.csv",
        tables_dir / "mirna_gene_support.csv",
        tables_dir / "mirna_bridge_gene_support.csv",
        tables_dir / "mirna_target_gene_support.csv"
    ]

    source = next(
        (
            f
            for f in candidates
            if f.exists()
        ),
        None
    )

    if source is None:
        return None, None

    x = pd.read_csv(
        source,
        low_memory=False
    )

    if "Gene" not in x.columns:
        log.warning(
            "Found %s but it has no Gene column; ignoring it.",
            source
        )
        return None, None

    x["Gene"] = (
        x["Gene"]
        .map(
            clean_gene
        )
    )

    count_col = first_existing_column(
        x,
        [
            "miRNA_support_count",
            "miRNA_target_count",
            "miRNA_count",
            "Support_count"
        ]
    )

    rho_col = first_existing_column(
        x,
        [
            "miRNA_best_abs_rho",
            "Best_abs_rho",
            "Interface_abs_rho"
        ]
    )

    fdr_col = first_existing_column(
        x,
        [
            "miRNA_min_FDR",
            "Min_FDR",
            "FDR"
        ]
    )

    keep = [
        "Gene"
    ]

    rename = {}

    if count_col is not None:
        keep.append(
            count_col
        )
        rename[
            count_col
        ] = "miRNA_support_count"

    if rho_col is not None:
        keep.append(
            rho_col
        )
        rename[
            rho_col
        ] = "miRNA_best_abs_rho"

    if fdr_col is not None:
        keep.append(
            fdr_col
        )
        rename[
            fdr_col
        ] = "miRNA_min_FDR"

    x = (
        x[
            list(
                dict.fromkeys(
                    keep
                )
            )
        ]
        .rename(
            columns=rename
        )
        .copy()
    )

    if "miRNA_support_count" not in x.columns:
        x["miRNA_support_count"] = 1

    x["miRNA_gene_support"] = (
        numeric(
            x[
                "miRNA_support_count"
            ]
        )
        >
        0
    )

    x = deduplicate_by_best(
        x,
        gene_col="Gene",
        fdr_col=(
            "miRNA_min_FDR"
            if "miRNA_min_FDR" in x.columns
            else None
        ),
        score_col=(
            "miRNA_best_abs_rho"
            if "miRNA_best_abs_rho" in x.columns
            else "miRNA_support_count"
        )
    )

    log.info(
        "Using explicit miRNA gene-support table: %s",
        source
    )

    return x, source


# =====================================================================
# Main integration
# =====================================================================

def integrate_multiomics(
    bridges,
    mirna,
    cnv,
    methylation,
    tables_dir=TABLES
):
    """
    Integrate validated gene-level evidence across available omics layers.

    Notes
    -----
    * RNA bridge evidence is mandatory and forms the base gene set.
    * CNV evidence is gene-level and directly merged.
    * Methylation evidence is derived from high-confidence CpG -> gene links.
    * miRNA is NOT counted at gene level unless an explicit miRNA -> gene
      support table exists.
    """

    tables_dir = Path(
        tables_dir
    )

    tables_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    log.info(
        "=" * 70
    )

    log.info(
        "MULTIOMICS INTEGRATION"
    )

    log.info(
        "=" * 70
    )

    master = prepare_bridges(
        bridges
    )

    log.info(
        "Bridge genes entering integration: %d",
        len(
            master
        )
    )

    # -----------------------------------------------------------------
    # CNV
    # -----------------------------------------------------------------

    cnv_gene = prepare_cnv(
        cnv
    )

    if cnv_gene is not None:

        master = master.merge(
            cnv_gene,
            on="Gene",
            how="left",
            validate="one_to_one"
        )

        master["CNV_evidence"] = (
            master[
                "CNV_support"
            ]
            .fillna(
                False
            )
            .astype(
                int
            )
        )

    else:

        master["CNV_evidence"] = 0
        master["CNV_support"] = False

    # -----------------------------------------------------------------
    # Methylation
    # -----------------------------------------------------------------

    methylation_gene = prepare_methylation_gene_summary(
        tables_dir
    )

    if methylation_gene is not None:

        master = master.merge(
            methylation_gene,
            on="Gene",
            how="left",
            validate="one_to_one"
        )

        master["Methylation_evidence"] = (
            master[
                "Methylation_support"
            ]
            .fillna(
                False
            )
            .astype(
                int
            )
        )

        methylation_layer_available = 1

    else:

        master["Methylation_evidence"] = 0
        master["Methylation_support"] = False

        methylation_layer_available = int(
            methylation is not None
        )

    # -----------------------------------------------------------------
    # miRNA
    # -----------------------------------------------------------------

    mirna_gene, mirna_gene_source = prepare_mirna_gene_support(
        tables_dir
    )

    master["miRNA_layer_available"] = int(
        mirna is not None
    )

    if mirna_gene is not None:

        master = master.merge(
            mirna_gene,
            on="Gene",
            how="left",
            validate="one_to_one"
        )

        master["miRNA_gene_evidence"] = (
            master[
                "miRNA_gene_support"
            ]
            .fillna(
                False
            )
            .astype(
                int
            )
        )

    else:

        master["miRNA_gene_evidence"] = 0
        master["miRNA_gene_support"] = False

        log.info(
            "miRNA layer is available at program level, but no explicit "
            "miRNA->gene mapping exists; miRNA is NOT counted as gene-level evidence."
        )

    master[
        "Methylation_layer_available"
    ] = int(
        methylation_layer_available
    )

    # -----------------------------------------------------------------
    # Evidence breadth
    # -----------------------------------------------------------------

    master[
        "Evidence_layers"
    ] = (
        master[
            "RNA_evidence"
        ]
        +
        master[
            "CNV_evidence"
        ]
        +
        master[
            "Methylation_evidence"
        ]
        +
        master[
            "miRNA_gene_evidence"
        ]
    )

    # Backward compatibility with the existing integrated figure.
    master[
        "Multiomics_score"
    ] = master[
        "Evidence_layers"
    ]

    # -----------------------------------------------------------------
    # Quantitative within-layer strengths
    # -----------------------------------------------------------------

    master[
        "RNA_strength_percentile"
    ] = percentile_strength(
        master[
            "Bridge_score"
        ]
    )

    if "CNV_expression_rho" in master.columns:

        master[
            "CNV_strength_percentile"
        ] = percentile_strength(
            master[
                "CNV_expression_rho"
            ],
            mask=(
                master[
                    "CNV_evidence"
                ]
                ==
                1
            ),
            absolute=False
        )

    else:

        master[
            "CNV_strength_percentile"
        ] = 0.0

    if (
        "Methylation_best_abs_rho"
        in master.columns
    ):

        master[
            "Methylation_strength_percentile"
        ] = percentile_strength(
            master[
                "Methylation_best_abs_rho"
            ],
            mask=(
                master[
                    "Methylation_evidence"
                ]
                ==
                1
            ),
            absolute=True
        )

    else:

        master[
            "Methylation_strength_percentile"
        ] = 0.0

    # miRNA strength is included only when explicit gene-level evidence exists.
    if (
        "miRNA_best_abs_rho"
        in master.columns
    ):

        master[
            "miRNA_strength_percentile"
        ] = percentile_strength(
            master[
                "miRNA_best_abs_rho"
            ],
            mask=(
                master[
                    "miRNA_gene_evidence"
                ]
                ==
                1
            ),
            absolute=True
        )

    elif mirna_gene is not None:

        master[
            "miRNA_strength_percentile"
        ] = percentile_strength(
            master[
                "miRNA_support_count"
            ],
            mask=(
                master[
                    "miRNA_gene_evidence"
                ]
                ==
                1
            )
        )

    else:

        master[
            "miRNA_strength_percentile"
        ] = 0.0

    # -----------------------------------------------------------------
    # Equal-weight percentile rank aggregation
    # -----------------------------------------------------------------
    #
    # This is deliberately NOT a biological effect-size estimate.
    # It is a transparent prioritization score:
    #   - all currently gene-resolved layers receive equal weight
    #   - absent evidence contributes zero
    #   - RNA is always present because the universe is bridge genes
    #

    strength_columns = [
        "RNA_strength_percentile",
        "CNV_strength_percentile",
        "Methylation_strength_percentile"
    ]

    if mirna_gene is not None:
        strength_columns.append(
            "miRNA_strength_percentile"
        )

    master[
        "Integrated_rank_score"
    ] = master[
        strength_columns
    ].mean(
        axis=1
    )

    master[
        "Integrated_rank"
    ] = (
        master[
            "Integrated_rank_score"
        ]
        .rank(
            method="min",
            ascending=False
        )
        .astype(
            int
        )
    )

    # -----------------------------------------------------------------
    # High-support category
    # -----------------------------------------------------------------

    max_gene_resolved_layers = (
        4
        if mirna_gene is not None
        else 3
    )

    # Require all currently gene-resolved layers.
    master[
        "High_multiomics_support"
    ] = (
        master[
            "Evidence_layers"
        ]
        >=
        max_gene_resolved_layers
    )

    # -----------------------------------------------------------------
    # Sort and save
    # -----------------------------------------------------------------

    sort_cols = [
        "Evidence_layers",
        "Integrated_rank_score",
        "Bridge_score"
    ]

    master = (
        master
        .sort_values(
            sort_cols,
            ascending=[
                False,
                False,
                False
            ],
            na_position="last"
        )
        .reset_index(
            drop=True
        )
    )

    master[
        "Integrated_rank"
    ] = np.arange(
        1,
        len(
            master
        )
        +
        1
    )

    master.to_csv(
        tables_dir
        /
        "multiomics_gene_ranking.csv",
        index=False
    )

    master.loc[
        master[
            "High_multiomics_support"
        ]
    ].to_csv(
        tables_dir
        /
        "multiomics_high_support_genes.csv",
        index=False
    )

    # Evidence-layer counts for QC/reporting.
    evidence_counts = (
        master[
            "Evidence_layers"
        ]
        .value_counts()
        .sort_index(
            ascending=False
        )
        .rename_axis(
            "Evidence_layers"
        )
        .reset_index(
            name="Genes"
        )
    )

    evidence_counts.to_csv(
        tables_dir
        /
        "multiomics_evidence_counts.csv",
        index=False
    )

    summary = pd.DataFrame([
        {
            "Bridge_genes": int(
                len(
                    master
                )
            ),
            "RNA_supported_genes": int(
                master[
                    "RNA_evidence"
                ].sum()
            ),
            "CNV_supported_genes": int(
                master[
                    "CNV_evidence"
                ].sum()
            ),
            "Methylation_supported_genes": int(
                master[
                    "Methylation_evidence"
                ].sum()
            ),
            "miRNA_gene_supported_genes": int(
                master[
                    "miRNA_gene_evidence"
                ].sum()
            ),
            "miRNA_program_layer_available": int(
                master[
                    "miRNA_layer_available"
                ].max()
            ),
            "Methylation_layer_available": int(
                master[
                    "Methylation_layer_available"
                ].max()
            ),
            "Gene_resolved_layers_in_rank": int(
                len(
                    strength_columns
                )
            ),
            "Maximum_possible_gene_evidence_layers": int(
                max_gene_resolved_layers
            ),
            "High_multiomics_support_genes": int(
                master[
                    "High_multiomics_support"
                ].sum()
            ),
            "Explicit_miRNA_gene_mapping_used": int(
                mirna_gene is not None
            ),
            "Explicit_miRNA_gene_mapping_source": (
                str(
                    mirna_gene_source
                )
                if mirna_gene_source is not None
                else ""
            )
        }
    ])

    summary.to_csv(
        tables_dir
        /
        "multiomics_analysis_summary.csv",
        index=False
    )

    log.info(
        "RNA-supported bridge genes: %d",
        int(
            master[
                "RNA_evidence"
            ].sum()
        )
    )

    log.info(
        "CNV-supported bridge genes: %d",
        int(
            master[
                "CNV_evidence"
            ].sum()
        )
    )

    log.info(
        "Methylation-supported bridge genes: %d",
        int(
            master[
                "Methylation_evidence"
            ].sum()
        )
    )

    log.info(
        "miRNA gene-supported bridge genes: %d",
        int(
            master[
                "miRNA_gene_evidence"
            ].sum()
        )
    )

    log.info(
        "High multiomics-support genes: %d",
        int(
            master[
                "High_multiomics_support"
            ].sum()
        )
    )

    log.info(
        "Multiomics integration complete"
    )

    return master
