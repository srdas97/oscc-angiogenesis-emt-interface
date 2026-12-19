#!/usr/bin/env python3

import pandas as pd

RAW_RNA = "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv"
OSCC_CLINICAL = "data_processed_new/tcga_clinical_oscc.csv"
OUTFILE = "data_processed_new/tcga_rna_oscc_clean.csv"

def main():
    print("Loading raw Xena RNA...")
    rna = pd.read_csv(RAW_RNA, sep="\t", index_col=0)

    print("Original shape:", rna.shape)

    # Clean gene names
    rna.index = rna.index.astype(str)
    rna.index = rna.index.str.split("|").str[0]
    rna.index = rna.index.str.upper()

    # Remove weird gene names
    rna = rna[~rna.index.str.startswith("?")]

    print("After cleaning genes:", rna.shape)

    # Load OSCC clinical
    print("Loading OSCC clinical...")
    clin = pd.read_csv(OSCC_CLINICAL)

    # TCGA sample IDs are first 15 characters
    oscc_patients = clin["bcr_patient_barcode"].str[:12].unique()

    # Keep tumor samples only (01)
    tumor_samples = [
        col for col in rna.columns
        if col[:12] in oscc_patients and col[13:15] == "01"
    ]

    rna_oscc = rna[tumor_samples]

    print("OSCC RNA shape:", rna_oscc.shape)

    rna_oscc.to_csv(OUTFILE)

    print("Saved clean OSCC RNA →", OUTFILE)

if __name__ == "__main__":
    main()
