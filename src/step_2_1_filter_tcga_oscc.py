#!/usr/bin/env python3
"""
Step 2 — Filter TCGA cohort to OSCC only (FINAL, RNA-COLUMN-AWARE)

Handles:
- Clinical OSCC filtering
- TCGA barcode harmonization
- RNA/miRNA matrices where SAMPLES ARE COLUMNS
"""

import os
import pandas as pd


# ---------------------------
# OSCC anatomical definition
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


def detect_id_column(df):
    for c in df.columns:
        if c.lower() in [
            "submitter_id",
            "case_id",
            "patient_id",
            "bcr_patient_barcode",
            "barcode",
            "sample_id"
        ]:
            return c
    raise RuntimeError("Could not detect patient ID column")


def main():

    in_dir = "data_processed"
    out_dir = "data_processed_new"
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------
    # Load data
    # ---------------------------
    clinical = pd.read_csv(f"{in_dir}/tcga_clinical.csv")
    rna = pd.read_csv(f"{in_dir}/tcga_rna.csv")
    mirna = pd.read_csv(f"{in_dir}/tcga_mirna.csv")

    # ---------------------------
    # Clinical OSCC filtering
    # ---------------------------
    id_col = detect_id_column(clinical)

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
    # Clean RNA matrix
    # ---------------------------
    rna = rna.drop(columns=[c for c in rna.columns if c.lower().startswith("unnamed")], errors="ignore")

    if "sample" in rna.columns:
        rna = rna.drop(columns=["sample"])

    # Extract sample barcodes from columns
    rna_sample_ids = pd.Series(rna.columns).astype(str)
    rna_patient_ids = rna_sample_ids.str.slice(0, 12)

    oscc_rna_cols = rna_sample_ids[rna_patient_ids.isin(oscc_patient_ids)]
    oscc_rna = rna[oscc_rna_cols]

    # ---------------------------
    # Clean miRNA matrix (same logic)
    # ---------------------------
    mirna = mirna.drop(columns=[c for c in mirna.columns if c.lower().startswith("unnamed")], errors="ignore")

    if "sample" in mirna.columns:
        mirna = mirna.drop(columns=["sample"])

    mirna_sample_ids = pd.Series(mirna.columns).astype(str)
    mirna_patient_ids = mirna_sample_ids.str.slice(0, 12)

    oscc_mirna_cols = mirna_sample_ids[mirna_patient_ids.isin(oscc_patient_ids)]
    oscc_mirna = mirna[oscc_mirna_cols]

    # ---------------------------
    # Save outputs
    # ---------------------------
    oscc_clinical.to_csv(f"{out_dir}/tcga_clinical_oscc.csv", index=False)
    oscc_rna.to_csv(f"{out_dir}/tcga_rna_oscc.csv", index=False)
    oscc_mirna.to_csv(f"{out_dir}/tcga_mirna_oscc.csv", index=False)

    # ---------------------------
    # Report
    # ---------------------------
    print("Step 2 complete — OSCC cohort created")
    print(f"OSCC patients (clinical): {oscc_clinical.shape[0]}")
    print(f"OSCC RNA samples        : {oscc_rna.shape[1]}")
    print(f"OSCC miRNA samples      : {oscc_mirna.shape[1]}")
    print("\nOSCC site breakdown:")
    print(oscc_clinical["anatomic_neoplasm_subdivision"].value_counts())


if __name__ == "__main__":
    main()
