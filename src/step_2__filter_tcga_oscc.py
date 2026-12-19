#!/usr/bin/env python3
"""
Step 2 — Filter TCGA cohort to OSCC only (FINAL)

Fixes:
- Robust OSCC anatomical filtering
- Robust TCGA patient ID detection
- Correct sample → patient barcode harmonization
"""

import os
import pandas as pd


# ---------------------------
# OSCC definition (TCGA-standard)
# ---------------------------
OSCC_SITES = [
    "Oral Tongue",
    "Oral Cavity",
    "Floor of mouth",
    "Buccal Mucosa",
    "Alveolar Ridge",
    "Hard Palate",
    "Lip"
]


# ---------------------------
# Detect TCGA patient ID column
# ---------------------------
def detect_id_column(df):
    for c in df.columns:
        cname = c.lower()
        if cname in [
            "submitter_id",
            "case_id",
            "patient_id",
            "bcr_patient_barcode",
            "barcode",
            "sample_id"
        ]:
            return c
    raise RuntimeError(
        f"Could not detect patient ID column. Found: {list(df.columns)}"
    )


# ---------------------------
# Main
# ---------------------------
def main():

    in_dir = "data_processed"
    out_dir = "data_processed_new"
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------
    # Load TCGA tables
    # ---------------------------
    clinical = pd.read_csv(f"{in_dir}/tcga_clinical.csv")
    rna = pd.read_csv(f"{in_dir}/tcga_rna.csv", index_col=0)
    mirna = pd.read_csv(f"{in_dir}/tcga_mirna.csv", index_col=0)

    # ---------------------------
    # Detect patient ID column
    # ---------------------------
    id_col = detect_id_column(clinical)

    # ---------------------------
    # OSCC filtering (clinical)
    # ---------------------------
    if "anatomic_neoplasm_subdivision" not in clinical.columns:
        raise RuntimeError(
            "Column 'anatomic_neoplasm_subdivision' not found in clinical file"
        )

    oscc_clinical = clinical[
        clinical["anatomic_neoplasm_subdivision"].isin(OSCC_SITES)
    ].copy()

    oscc_patient_ids = (
        oscc_clinical[id_col]
        .astype(str)
        .str.slice(0, 12)
        .unique()
    )

    # ---------------------------
    # Harmonize RNA sample IDs → patient IDs
    # ---------------------------
    rna_patient_ids = rna.index.astype(str).str.slice(0, 12)
    mirna_patient_ids = mirna.index.astype(str).str.slice(0, 12)

    rna["patient_id"] = rna_patient_ids
    mirna["patient_id"] = mirna_patient_ids

    oscc_rna = (
        rna[rna["patient_id"].isin(oscc_patient_ids)]
        .drop(columns="patient_id")
    )

    oscc_mirna = (
        mirna[mirna["patient_id"].isin(oscc_patient_ids)]
        .drop(columns="patient_id")
    )

    # ---------------------------
    # Save outputs
    # ---------------------------
    oscc_clinical.to_csv(
        f"{out_dir}/tcga_clinical_oscc.csv",
        index=False
    )

    oscc_rna.to_csv(
        f"{out_dir}/tcga_rna_oscc.csv"
    )

    oscc_mirna.to_csv(
        f"{out_dir}/tcga_mirna_oscc.csv"
    )

    # ---------------------------
    # Reporting
    # ---------------------------
    print("Step 2 complete — OSCC cohort created")
    print(f"Patient ID column used : {id_col}")
    print(f"OSCC patients          : {oscc_clinical.shape[0]}")
    print(f"OSCC RNA samples       : {oscc_rna.shape[0]}")
    print(f"OSCC miRNA samples     : {oscc_mirna.shape[0]}")
    print("\nOSCC site breakdown:")
    print(oscc_clinical["anatomic_neoplasm_subdivision"].value_counts())


if __name__ == "__main__":
    main()

