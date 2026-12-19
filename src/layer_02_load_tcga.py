#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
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

OUTDIR = Path("data_processed_new")
OUTDIR.mkdir(parents=True, exist_ok=True)

RNA_RAW = "data_raw/xena/TCGA_HNSC_HiSeqV2.tsv"
MIRNA_RAW = "data_raw/tcga/mirna.tsv"
CLINICAL_RAW = "data_raw/tcga/clinical.tsv"

def main():
    rna = pd.read_csv(RNA_RAW, sep="\t", index_col=0)
    rna.index = rna.index.astype(str).str.split("|").str[0].str.upper()
    rna = rna[~rna.index.str.startswith("?")]
    rna.to_csv(OUTDIR / "tcga_rna_all.csv")

    mirna = pd.read_csv(MIRNA_RAW, sep="\t", index_col=0)
    mirna.to_csv(OUTDIR / "tcga_mirna_all.csv")

    clinical = pd.read_csv(CLINICAL_RAW, sep="\t")
    clinical.to_csv(OUTDIR / "tcga_clinical_all.csv", index=False)

    print("Saved processed TCGA files.")

if __name__ == "__main__":
    main()
