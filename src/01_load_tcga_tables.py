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

INFILE = "Master_Candidate_List (1).xlsx"
OUTDIR = Path("candidate_db")
OUTDIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_excel(INFILE)
    df.columns = [str(c).strip() for c in df.columns]

    gene_col = next((c for c in df.columns if "gene" in c.lower()), df.columns[0])

    out = df[[gene_col]].copy()
    out.columns = ["Gene"]
    out["Gene"] = out["Gene"].astype(str).str.strip().str.upper()
    out = out.drop_duplicates()

    out.to_csv(OUTDIR / "tier1_candidates.csv", index=False)
    print("Saved:", OUTDIR / "tier1_candidates.csv")

if __name__ == "__main__":
    main()
