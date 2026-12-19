#!/usr/bin/env python3
"""
Paper 1 final candidate freeze
==============================

Purpose
-------
Freeze the final OSCC Angiogenesis–EMT candidate tables after completion of:

1. RNA bridge discovery
2. CNV integration
3. methylation integration
4. TME sensitivity analysis
5. stringent GSE30784 external validation
6. gene-resolved miRNA regulatory integration

This script does NOT introduce new biological thresholds.
It preserves the already-frozen definitions:

Primary external replication:
    Dual_FDR05_rho020 == True

Stringent external sensitivity subset:
    Exact_bridge_replication_rho030 == True

Gene-level miRNA support:
    miRNA_gene_support == True

Strong experimental miRNA support:
    miRNA_gene_support_strong_evidence == True

The existing Integrated_rank from the RNA+CNV+methylation analysis is
preserved and is NOT recalculated here.

Outputs
-------
results/paper1_frozen/final_candidates/
    paper1_final_candidate_freeze_146.csv
    paper1_four_layer_supported_128.csv
    paper1_strong_mirna_evidence_15.csv
    paper1_exact_external_replication_91.csv
    paper1_final_freeze_summary.csv
    FREEZE_README.txt
    SHA256SUMS.txt

tables/paper1_nature/
    paper1_final_candidate_freeze_146.csv
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"

GEO_FILE = TABLES / "GSE30784_stringent_candidate_validation.csv"
MIRNA_FILE = TABLES / "mirna_gene_level_summary.csv"
MULTIOMICS_FILE = TABLES / "multiomics_gene_ranking.csv"
TME_FILE = TABLES / "bridge_genes_after_tme_adjustment.csv"
TME_MULTIOMICS_FILE = TABLES / "multiomics_TME_robust_candidates.csv"

FROZEN.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("paper1_final_freeze")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def clean_gene(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().upper()
    return x if x else np.nan


def as_bool(series):
    """Robustly convert common CSV bool encodings to bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    s = series.astype(str).str.strip().str.lower()
    return s.isin({"true", "1", "yes", "y", "t"})


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file missing:\n{path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required file is empty:\n{path}")


def read_gene_table(path: Path):
    require_file(path)
    d = pd.read_csv(path, low_memory=False)

    if "Gene" not in d.columns:
        raise ValueError(f"{path.name} does not contain a Gene column.")

    d["Gene"] = d["Gene"].map(clean_gene)
    d = d.dropna(subset=["Gene"]).drop_duplicates("Gene")

    return d


def merge_missing_columns(base, extra, columns):
    """
    Add columns from extra only when absent in base.
    This avoids _x/_y duplicate-column clutter.
    """
    wanted = ["Gene"] + [
        c for c in columns
        if c in extra.columns and c not in base.columns
    ]

    if len(wanted) == 1:
        return base

    return base.merge(
        extra[wanted].drop_duplicates("Gene"),
        on="Gene",
        how="left"
    )


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    log.info("=" * 72)
    log.info("PAPER 1 FINAL CANDIDATE FREEZE")
    log.info("=" * 72)

    # -------------------------------------------------------------
    # 1. Primary candidate universe = externally replicated rho>=.20
    # -------------------------------------------------------------

    geo = read_gene_table(GEO_FILE)

    if "Dual_FDR05_rho020" not in geo.columns:
        raise ValueError(
            "GSE30784 table lacks Dual_FDR05_rho020."
        )

    geo["Dual_FDR05_rho020"] = as_bool(
        geo["Dual_FDR05_rho020"]
    )

    if "Exact_bridge_replication_rho030" in geo.columns:
        geo["Exact_bridge_replication_rho030"] = as_bool(
            geo["Exact_bridge_replication_rho030"]
        )
    else:
        geo["Exact_bridge_replication_rho030"] = False

    final = geo.loc[
        geo["Dual_FDR05_rho020"]
    ].copy()

    log.info(
        "Primary externally replicated candidate universe: %d",
        len(final)
    )

    # -------------------------------------------------------------
    # 2. Merge miRNA regulatory support
    # -------------------------------------------------------------

    mirna = read_gene_table(MIRNA_FILE)

    mirna_cols = [
        "miRNA_targeted_in_miRTarBase",
        "miRTarBase_HC_miRNA_target_count",
        "miRNA_RNA_pairs_testable",
        "Inverse_FDR05_pair_count",
        "Primary_regulatory_pair_count",
        "Strong_evidence_regulatory_pair_count",
        "miRNA_gene_support",
        "miRNA_gene_support_strong_evidence",
        "Best_inverse_rho",
        "Best_inverse_FDR",
        "Best_supporting_miRNA",
        "Supporting_mature_miRNAs",
        "Supporting_MIMATs",
    ]

    # Force replacement of possible old miRNA placeholder columns.
    for c in mirna_cols:
        if c in final.columns:
            final = final.drop(columns=[c])

    final = final.merge(
        mirna[
            ["Gene"] + [c for c in mirna_cols if c in mirna.columns]
        ],
        on="Gene",
        how="left"
    )

    if "miRNA_gene_support" not in final.columns:
        raise ValueError(
            "miRNA_gene_level_summary.csv lacks miRNA_gene_support."
        )

    final["miRNA_gene_support"] = as_bool(
        final["miRNA_gene_support"]
    )

    if "miRNA_gene_support_strong_evidence" in final.columns:
        final["miRNA_gene_support_strong_evidence"] = as_bool(
            final["miRNA_gene_support_strong_evidence"]
        )
    else:
        final["miRNA_gene_support_strong_evidence"] = False

    # -------------------------------------------------------------
    # 3. Merge original multiomics columns
    # -------------------------------------------------------------

    multi = read_gene_table(MULTIOMICS_FILE)

    multi_cols = [
        "Bridge_score",
        "Angio_rho",
        "EMT_rho",
        "Angio_FDR",
        "EMT_FDR",
        "RNA_evidence",
        "CNV_evidence",
        "CNV_support",
        "CNV_expression_rho",
        "CNV_FDR",
        "Methylation_evidence",
        "Methylation_support",
        "Methylation_CpG_count",
        "Methylation_best_abs_rho",
        "Methylation_min_FDR",
        "Methylation_positive_CpGs",
        "Methylation_negative_CpGs",
        "Evidence_layers",
        "High_multiomics_support",
        "Integrated_rank_score",
        "Integrated_rank",
    ]

    final = merge_missing_columns(
        final,
        multi,
        multi_cols
    )

    # -------------------------------------------------------------
    # 4. Merge TME robustness metadata
    # -------------------------------------------------------------

    if TME_MULTIOMICS_FILE.exists():
        tme_multi = read_gene_table(TME_MULTIOMICS_FILE)

        final = merge_missing_columns(
            final,
            tme_multi,
            [
                "Residual_Interface_rho",
                "Residual_support",
                "FDR",
                "Integrated_rank",
                "Integrated_rank_score",
            ]
        )

    if TME_FILE.exists():
        tme = read_gene_table(TME_FILE)

        # Rename generic FDR so its meaning is explicit.
        if "FDR" in tme.columns and "Residual_Interface_FDR" not in tme.columns:
            tme = tme.rename(
                columns={"FDR": "Residual_Interface_FDR"}
            )

        final = merge_missing_columns(
            final,
            tme,
            [
                "Residual_Interface_rho",
                "Residual_Interface_FDR",
                "Residual_support",
            ]
        )

    if "Residual_support" in final.columns:
        final["Residual_support"] = as_bool(
            final["Residual_support"]
        )

    # -------------------------------------------------------------
    # 5. Freeze explicit evidence flags
    # -------------------------------------------------------------

    # Every gene in this final universe already passed RNA bridge
    # discovery and entered the multiomics/TME/GEO funnel.
    final["RNA_bridge_evidence"] = True

    # Use the original multiomics support flags when available.
    if "CNV_support" in final.columns:
        final["CNV_support"] = as_bool(final["CNV_support"])
    elif "CNV_evidence" in final.columns:
        final["CNV_support"] = (
            pd.to_numeric(
                final["CNV_evidence"],
                errors="coerce"
            ).fillna(0) > 0
        )
    else:
        final["CNV_support"] = False

    if "Methylation_support" in final.columns:
        final["Methylation_support"] = as_bool(
            final["Methylation_support"]
        )
    elif "Methylation_evidence" in final.columns:
        final["Methylation_support"] = (
            pd.to_numeric(
                final["Methylation_evidence"],
                errors="coerce"
            ).fillna(0) > 0
        )
    else:
        final["Methylation_support"] = False

    # Four gene-resolved molecular/regulatory layers:
    # RNA + CNV + methylation + miRNA.
    final["Final_evidence_count_4layer"] = (
        final["RNA_bridge_evidence"].astype(int)
        + final["CNV_support"].astype(int)
        + final["Methylation_support"].astype(int)
        + final["miRNA_gene_support"].astype(int)
    )

    final["Four_layer_supported"] = (
        final["Final_evidence_count_4layer"] == 4
    )

    # Keep externally validated tiers separate rather than creating
    # a new composite threshold.
    final["Primary_external_replication_rho020"] = True
    final["Stringent_external_replication_rho030"] = (
        final["Exact_bridge_replication_rho030"]
    )

    # -------------------------------------------------------------
    # 6. Sanity checks
    # -------------------------------------------------------------

    n_primary = len(final)
    n_four = int(final["Four_layer_supported"].sum())
    n_strong_mirna = int(
        final["miRNA_gene_support_strong_evidence"].sum()
    )
    n_exact = int(
        final["Stringent_external_replication_rho030"].sum()
    )

    log.info("Four-layer supported genes: %d/%d", n_four, n_primary)
    log.info("Strong experimental miRNA support: %d", n_strong_mirna)
    log.info("Exact external rho>=0.30 subset: %d", n_exact)

    # Expected counts from the validated pipeline. Fail loudly if the
    # frozen inputs have changed unexpectedly.
    expected = {
        "primary": 146,
        "four_layer": 128,
        "strong_mirna": 15,
        "exact_external": 91,
    }

    observed = {
        "primary": n_primary,
        "four_layer": n_four,
        "strong_mirna": n_strong_mirna,
        "exact_external": n_exact,
    }

    mismatches = {
        k: (expected[k], observed[k])
        for k in expected
        if expected[k] != observed[k]
    }

    if mismatches:
        raise RuntimeError(
            "Freeze count mismatch. Do NOT freeze until investigated:\n"
            + json.dumps(mismatches, indent=2)
        )

    # -------------------------------------------------------------
    # 7. Publication-friendly column order
    # -------------------------------------------------------------

    preferred = [
        "Gene",

        # Discovery
        "Bridge_score",
        "Angio_rho",
        "EMT_rho",
        "Angio_FDR",
        "EMT_FDR",

        # CNV
        "CNV_support",
        "CNV_expression_rho",
        "CNV_FDR",

        # Methylation
        "Methylation_support",
        "Methylation_CpG_count",
        "Methylation_best_abs_rho",
        "Methylation_min_FDR",

        # TME
        "Residual_Interface_rho",
        "Residual_Interface_FDR",
        "Residual_support",

        # External GEO
        "rho_Angio",
        "FDR_Angio",
        "rho_EMT",
        "FDR_EMT",
        "Min_dual_rho",
        "rho_Interface_LOO_safe",
        "FDR_Interface_LOO_safe",
        "Primary_external_replication_rho020",
        "Stringent_external_replication_rho030",

        # miRNA
        "miRNA_gene_support",
        "miRNA_gene_support_strong_evidence",
        "miRTarBase_HC_miRNA_target_count",
        "miRNA_RNA_pairs_testable",
        "Inverse_FDR05_pair_count",
        "Primary_regulatory_pair_count",
        "Strong_evidence_regulatory_pair_count",
        "Best_inverse_rho",
        "Best_inverse_FDR",
        "Best_supporting_miRNA",
        "Supporting_mature_miRNAs",
        "Supporting_MIMATs",

        # Existing integrated ranking
        "Evidence_layers",
        "Integrated_rank_score",
        "Integrated_rank",

        # Freeze flags
        "RNA_bridge_evidence",
        "Final_evidence_count_4layer",
        "Four_layer_supported",
    ]

    ordered = [c for c in preferred if c in final.columns]
    remainder = [c for c in final.columns if c not in ordered]

    final = final[ordered + remainder]

    # Preserve the existing integrated ranking as the primary ordering.
    if "Integrated_rank" in final.columns:
        final = final.sort_values(
            ["Integrated_rank", "Gene"],
            ascending=[True, True],
            na_position="last"
        )
    else:
        final = final.sort_values("Gene")

    # -------------------------------------------------------------
    # 8. Write frozen tables
    # -------------------------------------------------------------

    out_primary = FROZEN / "paper1_final_candidate_freeze_146.csv"
    out_four = FROZEN / "paper1_four_layer_supported_128.csv"
    out_strong = FROZEN / "paper1_strong_mirna_evidence_15.csv"
    out_exact = FROZEN / "paper1_exact_external_replication_91.csv"
    out_summary = FROZEN / "paper1_final_freeze_summary.csv"

    final.to_csv(out_primary, index=False)

    final.loc[
        final["Four_layer_supported"]
    ].to_csv(out_four, index=False)

    final.loc[
        final["miRNA_gene_support_strong_evidence"]
    ].to_csv(out_strong, index=False)

    final.loc[
        final["Stringent_external_replication_rho030"]
    ].to_csv(out_exact, index=False)

    # Working copy for manuscript/figures.
    final.to_csv(
        TABLES / "paper1_final_candidate_freeze_146.csv",
        index=False
    )

    summary = pd.DataFrame([
        {
            "Metric": "Primary externally replicated genes",
            "Count": n_primary,
            "Definition": (
                "GSE30784 dual-program FDR<0.05 and "
                "min(rho_Angio,rho_EMT)>=0.20"
            )
        },
        {
            "Metric": "Four-layer supported genes",
            "Count": n_four,
            "Definition": (
                "RNA bridge + CNV + methylation + gene-resolved "
                "miRNA regulatory support"
            )
        },
        {
            "Metric": "Strong experimental miRNA-support genes",
            "Count": n_strong_mirna,
            "Definition": (
                "Primary miRNA regulatory support plus strong "
                "miRTarBase experimental evidence"
            )
        },
        {
            "Metric": "Exact external replication subset",
            "Count": n_exact,
            "Definition": (
                "GSE30784 dual-program FDR<0.05 and "
                "both program rho>=0.30"
            )
        },
    ])

    summary.to_csv(out_summary, index=False)

    # -------------------------------------------------------------
    # 9. Freeze README
    # -------------------------------------------------------------

    readme = FROZEN / "FREEZE_README.txt"

    readme.write_text(
        f"""PAPER 1 FINAL CANDIDATE FREEZE
================================

This directory freezes the final candidate universe after completion of
RNA, CNV, methylation, TME sensitivity, external GEO validation, and
gene-resolved miRNA regulatory integration.

FROZEN COUNTS
-------------
Primary externally replicated candidate set: {n_primary}
Four-layer RNA+CNV+methylation+miRNA supported set: {n_four}
Strong experimental miRNA-support set: {n_strong_mirna}
Exact external rho>=0.30 sensitivity subset: {n_exact}

IMPORTANT INTERPRETATION
------------------------
The 146-gene set is the primary externally replicated candidate universe.

The 128-gene set adds gene-resolved miRNA regulatory support and should
be described as four-layer regulatory/multiomics-supported candidates.

The 15-gene set is a strong experimental miRNA-evidence subset. It is
NOT the only biologically relevant final set.

The 91-gene rho>=0.30 set remains a stringent external-validation
sensitivity subset and is not substituted for the primary 146-gene set.

Integrated_rank and Integrated_rank_score are preserved from the earlier
RNA+CNV+methylation equal-weight rank aggregation. They are not
recalculated here and should not be described as causal or predictive
scores.

No new biological thresholds were introduced by this freeze script.
""",
        encoding="utf-8"
    )

    # -------------------------------------------------------------
    # 10. SHA256
    # -------------------------------------------------------------

    frozen_files = [
        out_primary,
        out_four,
        out_strong,
        out_exact,
        out_summary,
        readme,
    ]

    checksum_file = FROZEN / "SHA256SUMS.txt"

    with checksum_file.open("w", encoding="utf-8") as fh:
        for p in frozen_files:
            fh.write(f"{sha256(p)}  {p.name}\n")

    # -------------------------------------------------------------
    # Final printout
    # -------------------------------------------------------------

    log.info("=" * 72)
    log.info("FINAL FREEZE COMPLETE")
    log.info("=" * 72)
    log.info("Primary externally replicated: %d", n_primary)
    log.info("Four-layer supported: %d", n_four)
    log.info("Strong experimental miRNA support: %d", n_strong_mirna)
    log.info("Exact rho>=0.30 external subset: %d", n_exact)
    log.info("Frozen directory: %s", FROZEN)
    log.info("Primary table: %s", out_primary)
    log.info("Checksums: %s", checksum_file)


if __name__ == "__main__":
    main()
