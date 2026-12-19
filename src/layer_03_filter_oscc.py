#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
import re
import matplotlib.pyplot as plt

def apply_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.size": 12,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def save_figure(path):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

CLINICAL_FILE = "data_processed_new/tcga_clinical_all.csv"
RNA_FILE = "data_processed_new/tcga_rna_all.csv"
MIRNA_FILE = "data_processed_new/tcga_mirna_all.csv"

OUTDIR = Path("data_processed_new")
OUTDIR.mkdir(parents=True, exist_ok=True)

OSCC_KEYWORDS = [
    "oral cavity",
    "oral tongue",
    "tongue",
    "floor of mouth",
    "buccal mucosa",
    "alveolar ridge",
    "hard palate",
    "lip",
    "gingiva"
]

def normalize_tcga_id(x: str) -> str:
    x = str(x).strip().upper().replace(".", "-")
    m = re.match(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", x)
    return m.group(1) if m else x[:12]

def sample_type_code(x: str):
    x = str(x).strip().upper().replace(".", "-")
    parts = x.split("-")
    if len(parts) >= 4 and len(parts[3]) >= 2:
        return parts[3][:2]
    return None

def is_primary_tumor(x: str) -> bool:
    return sample_type_code(x) == "01"

def main():
    clinical = pd.read_csv(CLINICAL_FILE)
    rna = pd.read_csv(RNA_FILE, index_col=0)
    mirna = pd.read_csv(MIRNA_FILE, index_col=0)

    print("Clinical shape:", clinical.shape)
    print("RNA shape:", rna.shape)
    print("miRNA shape:", mirna.shape)

    # force better column choices
    id_candidates = ["bcr_patient_barcode", "patient_id", "submitter_id", "case_submitter_id"]
    site_candidates = [
        "anatomic_neoplasm_subdivision",
        "site_of_resection_or_biopsy",
        "tumor_site",
        "_anatomic_neoplasm_subdivision",
        "_site_of_resection_or_biopsy"
    ]

    id_col = next((c for c in id_candidates if c in clinical.columns), None)
    site_col = next((c for c in site_candidates if c in clinical.columns), None)

    if id_col is None:
        raise ValueError("Could not find patient barcode column.")
    if site_col is None:
        raise ValueError("Could not find OSCC subsite column.")

    print("Using clinical ID column:", id_col)
    print("Using clinical site column:", site_col)

    site_series = clinical[site_col].astype(str).str.lower()
    oscc_mask = site_series.apply(lambda s: any(k in s for k in OSCC_KEYWORDS))
    keep = clinical[oscc_mask].copy()

    keep["PATIENT12"] = keep[id_col].astype(str).map(normalize_tcga_id)
    keep.to_csv(OUTDIR / "tcga_clinical_oscc.csv", index=False)

    keep_patients = set(keep["PATIENT12"])
    print("OSCC clinical rows:", len(keep))
    print("Unique OSCC patients:", len(keep_patients))

    rna_keep = [
        c for c in rna.columns
        if normalize_tcga_id(c) in keep_patients and is_primary_tumor(c)
    ]
    mirna_keep = [
        c for c in mirna.columns
        if normalize_tcga_id(c) in keep_patients and is_primary_tumor(c)
    ]

    print("Matched RNA primary tumor samples:", len(rna_keep))
    print("Matched miRNA primary tumor samples:", len(mirna_keep))

    if len(rna_keep) == 0:
        print("\nNo RNA samples matched.")
        print("First 5 clinical normalized IDs:", list(sorted(keep_patients))[:5])
        print("First 5 RNA sample IDs:", list(rna.columns[:5]))
        print("First 5 RNA normalized IDs:", [normalize_tcga_id(c) for c in list(rna.columns[:5])])
        raise ValueError("OSCC filtering produced zero RNA samples.")

    rna[rna_keep].to_csv(OUTDIR / "tcga_rna_oscc.csv")
    mirna[mirna_keep].to_csv(OUTDIR / "tcga_mirna_oscc.csv")

    print("Saved:", OUTDIR / "tcga_clinical_oscc.csv")
    print("Saved:", OUTDIR / "tcga_rna_oscc.csv")
    print("Saved:", OUTDIR / "tcga_mirna_oscc.csv")

if __name__ == "__main__":
    main()
