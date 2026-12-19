#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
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

RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
SCORE_FILE = "results/step_3_program_scores/program_scores.csv"
OUTDIR = Path("results/step_5_bridge_genes")
OUTDIR.mkdir(parents=True, exist_ok=True)

def main():
    rna = pd.read_csv(RNA_FILE, index_col=0)

    # genes should be rows, samples should be columns
    if rna.shape[0] < rna.shape[1]:
        rna = rna.T

    rna.index = rna.index.astype(str).str.upper()

    scores = pd.read_csv(SCORE_FILE, index_col=0)

    common = rna.columns.intersection(scores.index)
    rna = rna[common]
    scores = scores.loc[common]

    print("RNA shape after matching:", rna.shape)
    print("Scores shape after matching:", scores.shape)

    rows = []
    total_genes = len(rna.index)

    for i, gene in enumerate(rna.index, start=1):
        x = rna.loc[gene]

        # skip nearly constant genes
        if x.nunique() < 5:
            continue

        ra, pa = spearmanr(x, scores["Angiogenesis_score"])
        re, pe = spearmanr(x, scores["EMT_score"])

        same_direction = (ra > 0 and re > 0) or (ra < 0 and re < 0)

        rows.append([
            gene,
            ra, pa,
            re, pe,
            same_direction
        ])

        if i % 2000 == 0:
            print(f"Processed {i}/{total_genes} genes")

    out = pd.DataFrame(rows, columns=[
        "Gene",
        "Angio_r", "Angio_p",
        "EMT_r", "EMT_p",
        "Same_direction"
    ])

    out.to_csv(OUTDIR / "gene_program_correlations_full.csv", index=False)
    print("Saved:", OUTDIR / "gene_program_correlations_full.csv")
    print("Final output shape:", out.shape)

if __name__ == "__main__":
    main()
