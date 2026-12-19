#!/usr/bin/env python3
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
CNV_FILE = ROOT / "data_raw" / "xena" / "TCGA_HNSC_GISTIC2.tsv"
TABLES = ROOT / "tables" / "paper1_nature"
TABLES.mkdir(parents=True, exist_ok=True)

FDR_THRESHOLD = 0.05
CNV_RHO_THRESHOLD = 0.20
MIN_PAIRED_SAMPLES = 20

log = logging.getLogger("paper1_cnv")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

def clean_gene(x):
    x = str(x).strip()
    if "|" in x:
        x = x.split("|", 1)[0]
    return x.strip().upper()

def tcga_patient(x):
    x = str(x).strip().replace(".", "-").upper()
    parts = x.split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return x

def bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return np.array([], dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("bh() requires finite p-values only.")
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = ranked * n / np.arange(1, n + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted_ranked = np.clip(adjusted_ranked, 0.0, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_ranked
    return adjusted

def duplicate_symbol_qc(matrix, source_name):
    dup_mask = matrix.index.duplicated(keep=False)
    duplicated = matrix.index[dup_mask]

    rows = []
    for gene in pd.unique(duplicated):
        block = matrix.loc[gene]
        if isinstance(block, pd.Series):
            n_rows = 1
            n_unique = 1
        else:
            n_rows = int(block.shape[0])
            n_unique = int(block.drop_duplicates().shape[0])

        rows.append({
            "Gene": gene,
            "Rows": n_rows,
            "Unique_rows": n_unique
        })

    qc = pd.DataFrame(rows)

    if not qc.empty:
        qc = qc.sort_values(
            ["Rows", "Gene"],
            ascending=[False, True]
        ).reset_index(drop=True)

    qc.to_csv(
        TABLES / f"{source_name.lower()}_duplicate_cleaned_symbols_qc.csv",
        index=False
    )

    log.info(
        "%s duplicated cleaned symbols: %d",
        source_name,
        len(qc)
    )
    return qc

def build_patient_map(columns):
    mapping = {}

    for col in columns:
        patient = tcga_patient(col)
        col_text = str(col).replace(".", "-").upper()

        if patient not in mapping:
            mapping[patient] = col
            continue

        old_text = str(mapping[patient]).replace(".", "-").upper()

        new_parts = col_text.split("-")
        old_parts = old_text.split("-")

        new_primary = (
            len(new_parts) >= 4
            and new_parts[3].startswith("01")
        )
        old_primary = (
            len(old_parts) >= 4
            and old_parts[3].startswith("01")
        )

        if new_primary and not old_primary:
            mapping[patient] = col

    return mapping

def extract_gene_vector(matrix, gene, columns, source_name, qc_rows):
    obj = matrix.loc[gene, columns]

    if isinstance(obj, pd.Series):
        return pd.to_numeric(
            obj,
            errors="coerce"
        ).to_numpy(dtype=float)

    if isinstance(obj, pd.DataFrame):
        unique_rows = obj.drop_duplicates()

        if unique_rows.shape[0] == 1:
            qc_rows.append({
                "Gene": gene,
                "Source": source_name,
                "Reason": "duplicate_identical_rows_collapsed",
                "Rows": int(obj.shape[0])
            })
            return pd.to_numeric(
                unique_rows.iloc[0],
                errors="coerce"
            ).to_numpy(dtype=float)

        qc_rows.append({
            "Gene": gene,
            "Source": source_name,
            "Reason": "ambiguous_nonidentical_duplicate_rows",
            "Rows": int(obj.shape[0])
        })

        log.warning(
            "Skipping ambiguous %s gene %s: %d non-identical rows.",
            source_name,
            gene,
            obj.shape[0]
        )
        return None

    return None

def cnv_analysis(
    bridges,
    rna,
    cnv_file=CNV_FILE,
    tables_dir=TABLES,
    fdr_threshold=FDR_THRESHOLD,
    rho_threshold=CNV_RHO_THRESHOLD,
    min_paired_samples=MIN_PAIRED_SAMPLES
):
    global TABLES
    TABLES = Path(tables_dir)
    TABLES.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info("CNV ANALYSIS")
    log.info("=" * 70)

    cnv_file = Path(cnv_file)

    if not cnv_file.exists():
        log.warning("CNV file not found: %s", cnv_file)
        return None

    if bridges is None or bridges.empty:
        raise ValueError("Bridge-gene dataframe is empty.")

    if "Gene" not in bridges.columns:
        raise ValueError("Bridge-gene dataframe must contain 'Gene'.")

    if rna is None or rna.empty:
        raise ValueError("RNA dataframe is empty.")

    cnv = pd.read_csv(
        cnv_file,
        sep="\t",
        index_col=0,
        low_memory=False
    )

    log.info(
        "Raw CNV matrix: %d rows x %d columns",
        cnv.shape[0],
        cnv.shape[1]
    )

    cnv.index = pd.Index([
        clean_gene(x)
        for x in cnv.index
    ])

    rna = rna.copy()
    rna.index = pd.Index([
        clean_gene(x)
        for x in rna.index
    ])

    row_overlap = len(set(cnv.index) & set(rna.index))
    col_overlap = len(
        set(clean_gene(x) for x in cnv.columns)
        &
        set(rna.index)
    )

    log.info(
        "CNV orientation overlap: rows=%d, columns=%d",
        row_overlap,
        col_overlap
    )

    if col_overlap > row_overlap:
        log.info("Transposing CNV matrix.")
        cnv = cnv.T
        cnv.index = pd.Index([
            clean_gene(x)
            for x in cnv.index
        ])

    cnv = cnv.apply(pd.to_numeric, errors="coerce")
    rna = rna.apply(pd.to_numeric, errors="coerce")

    cnv_dup_qc = duplicate_symbol_qc(cnv, "CNV")
    rna_dup_qc = duplicate_symbol_qc(rna, "RNA")

    cpatient = build_patient_map(cnv.columns)
    rpatient = build_patient_map(rna.columns)

    common = sorted(set(cpatient) & set(rpatient))

    log.info("Unique CNV patients: %d", len(cpatient))
    log.info("Unique RNA patients: %d", len(rpatient))
    log.info("Matched CNV-RNA patients: %d", len(common))

    if len(common) < min_paired_samples:
        raise ValueError(
            f"Insufficient matched CNV/RNA patients: {len(common)}"
        )

    cnv_cols = [cpatient[x] for x in common]
    rna_cols = [rpatient[x] for x in common]

    rows = []
    qc_rows = []

    bridge_genes = []
    for g in bridges["Gene"]:
        cg = clean_gene(g)
        if cg and cg not in bridge_genes:
            bridge_genes.append(cg)

    log.info(
        "Unique bridge genes supplied: %d",
        len(bridge_genes)
    )

    for gene in bridge_genes:
        if gene not in cnv.index:
            qc_rows.append({
                "Gene": gene,
                "Source": "CNV",
                "Reason": "gene_absent",
                "Rows": 0
            })
            continue

        if gene not in rna.index:
            qc_rows.append({
                "Gene": gene,
                "Source": "RNA",
                "Reason": "gene_absent",
                "Rows": 0
            })
            continue

        cv = extract_gene_vector(
            cnv,
            gene,
            cnv_cols,
            "CNV",
            qc_rows
        )

        ex = extract_gene_vector(
            rna,
            gene,
            rna_cols,
            "RNA",
            qc_rows
        )

        if cv is None or ex is None:
            continue

        cv = np.asarray(cv, dtype=float).reshape(-1)
        ex = np.asarray(ex, dtype=float).reshape(-1)

        if len(cv) != len(ex):
            qc_rows.append({
                "Gene": gene,
                "Source": "CNV/RNA",
                "Reason": f"vector_length_mismatch_{len(cv)}_vs_{len(ex)}",
                "Rows": 0
            })
            continue

        valid = np.isfinite(cv) & np.isfinite(ex)
        n_valid = int(valid.sum())

        rho = np.nan
        p = np.nan
        status = "not_tested"

        if n_valid < min_paired_samples:
            status = "insufficient_samples"
        else:
            cv_valid = cv[valid]
            ex_valid = ex[valid]

            if (
                np.unique(cv_valid).size < 2
                or np.unique(ex_valid).size < 2
            ):
                status = "constant_vector"
            else:
                try:
                    rho, p = spearmanr(cv_valid, ex_valid)
                    rho = float(rho)
                    p = float(p)

                    if np.isfinite(rho) and np.isfinite(p):
                        status = "tested"
                    else:
                        rho = np.nan
                        p = np.nan
                        status = "invalid_result"
                except Exception as exc:
                    log.warning(
                        "CNV Spearman failed for %s: %s",
                        gene,
                        exc
                    )
                    status = "spearman_error"

        finite_cnv = cv[np.isfinite(cv)]

        if len(finite_cnv):
            amplification_fraction = float(
                np.mean(finite_cnv >= 2)
            )
            gain_fraction = float(
                np.mean(finite_cnv >= 1)
            )
            deletion_fraction = float(
                np.mean(finite_cnv <= -1)
            )
            deep_deletion_fraction = float(
                np.mean(finite_cnv <= -2)
            )
        else:
            amplification_fraction = np.nan
            gain_fraction = np.nan
            deletion_fraction = np.nan
            deep_deletion_fraction = np.nan

        rows.append({
            "Gene": gene,
            "N": n_valid,
            "CNV_expression_rho": rho,
            "pvalue": p,
            "Amplification_fraction": amplification_fraction,
            "Gain_fraction": gain_fraction,
            "Deletion_fraction": deletion_fraction,
            "Deep_deletion_fraction": deep_deletion_fraction,
            "Status": status
        })

    out = pd.DataFrame(rows)
    qc = pd.DataFrame(qc_rows)

    if qc.empty:
        qc = pd.DataFrame(
            columns=["Gene", "Source", "Reason", "Rows"]
        )

    qc.to_csv(
        TABLES / "cnv_skipped_gene_qc.csv",
        index=False
    )

    if out.empty:
        log.warning("CNV analysis produced no usable results.")
        out.to_csv(
            TABLES / "cnv_expression_associations.csv",
            index=False
        )
        return out

    out["FDR"] = np.nan

    valid_p = (
        out["pvalue"].notna()
        &
        np.isfinite(out["pvalue"])
    )

    n_tests = int(valid_p.sum())

    log.info(
        "Valid CNV-expression statistical tests: %d",
        n_tests
    )

    if n_tests > 0:
        out.loc[valid_p, "FDR"] = bh(
            out.loc[valid_p, "pvalue"].to_numpy(dtype=float)
        )

    out["CNV_support"] = (
        (out["Status"] == "tested")
        &
        (out["FDR"] < fdr_threshold)
        &
        (out["CNV_expression_rho"] > rho_threshold)
    )

    out = out.sort_values(
        by=["FDR", "CNV_expression_rho"],
        ascending=[True, False],
        na_position="last"
    ).reset_index(drop=True)

    out.to_csv(
        TABLES / "cnv_expression_associations.csv",
        index=False
    )

    supported = out.loc[
        out["CNV_support"]
    ].copy()

    supported.to_csv(
        TABLES / "cnv_supported_bridge_genes.csv",
        index=False
    )

    summary = pd.DataFrame([{
        "CNV_rows_after_orientation": int(cnv.shape[0]),
        "CNV_samples": int(cnv.shape[1]),
        "Matched_CNV_RNA_patients": int(len(common)),
        "Bridge_genes_supplied": int(len(bridge_genes)),
        "Genes_with_output_rows": int(len(out)),
        "Genes_tested": int((out["Status"] == "tested").sum()),
        "CNV_supported_genes": int(out["CNV_support"].sum()),
        "Duplicated_cleaned_CNV_symbols": int(len(cnv_dup_qc)),
        "Duplicated_cleaned_RNA_symbols": int(len(rna_dup_qc)),
        "QC_records": int(len(qc)),
        "FDR_threshold": float(fdr_threshold),
        "CNV_expression_rho_threshold": float(rho_threshold),
        "Minimum_paired_samples": int(min_paired_samples)
    }])

    summary.to_csv(
        TABLES / "cnv_analysis_summary.csv",
        index=False
    )

    log.info(
        "CNV genes with output rows: %d",
        len(out)
    )
    log.info(
        "CNV genes successfully tested: %d",
        int((out["Status"] == "tested").sum())
    )
    log.info(
        "CNV-supported bridge genes: %d",
        int(out["CNV_support"].sum())
    )
    log.info("CNV analysis complete")

    return out
