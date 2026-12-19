#!/usr/bin/env python3
"""
Step 2 — Filter TCGA cohort to OSCC only

Uses anatomic_neoplasm_subdivision to define OSCC
Creates OSCC-only RNA, miRNA, and clinical tables
"""

import os
import pandas as pd


# ---------------------------
# Configuration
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
# Main
# ---------------------------
def main():
    in_dir = "data_processed"
    out_dir = "data_processed_new"
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    clinical = pd.read_csv(f"{in_dir}/tcga_clinical.csv")
    rna = pd.read_csv(f"{in_dir}/tcga_rna.csv", index_col=0)
    mirna = pd.read_csv(f"{in_dir}/tcga_mirna.csv", index_col=0)

    # ---------------------------
    # OSCC filtering
    # ---------------------------
    if "anatomic_neoplasm_subdivision" not in clinical.columns:
        raise RuntimeError(
            "Column 'anatomic_neoplasm_subdivision' not found in clinical data"
        )

    oscc_clinical = clinical[
        clinical["anatomic_neoplasm_subdivision"].isin(OSCC_SITES)
    ].copy()

    # Patient/sample IDs
    oscc_samples = set(oscc_clinical["submitter_id"])

    # ---------------------------
    # Subset RNA & miRNA
    # ---------------------------
    oscc_rna = rna.loc[rna.index.intersection(oscc_samples)]
    oscc_mirna = mirna.loc[mirna.index.intersection(oscc_samples)]

    # ---------------------------
    # Save outputs
    # ---------------------------
    oscc_clinical.to_csv(f"{out_dir}/tcga_clinical_oscc.csv", index=False)
    oscc_rna.to_csv(f"{out_dir}/tcga_rna_oscc.csv")
    oscc_mirna.to_csv(f"{out_dir}/tcga_mirna_oscc.csv")

    # ---------------------------
    # Report
    # ---------------------------
    print("Step 2 complete — OSCC cohort created")
    print(f"OSCC patients (clinical): {oscc_clinical.shape[0]}")
    print(f"OSCC RNA samples        : {oscc_rna.shape[0]}")
    print(f"OSCC miRNA samples      : {oscc_mirna.shape[0]}")
    print("OSCC site breakdown:")
    print(oscc_clinical["anatomic_neoplasm_subdivision"].value_counts())


if __name__ == "__main__":
    main()
