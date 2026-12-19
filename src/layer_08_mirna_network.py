#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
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
MIRNA_FILE = "data_processed_new/tcga_mirna_oscc.csv"
RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
BRIDGE_FILE = "results/step_5_bridge_genes/top_300_bridge_genes.csv"
SCORE_FILE = "results/step_3_program_scores/program_scores.csv"
OUTDIR = Path("results/step_8_mirna")
OUTDIR.mkdir(parents=True, exist_ok=True)

def main():
    mir = pd.read_csv(MIRNA_FILE, index_col=0)
    if mir.index.duplicated().any():
        mir = mir.groupby(mir.index).mean()
    rna = pd.read_csv(RNA_FILE, index_col=0)
    if rna.shape[0] < rna.shape[1]:
        rna = rna.T
    rna.index = rna.index.astype(str).str.upper()
    bridge = pd.read_csv(BRIDGE_FILE)
    genes = [g for g in bridge["Gene"].astype(str).str.upper() if g in rna.index]
    rna = rna.loc[genes]
    common = mir.columns.intersection(rna.columns)
    mir = mir[common]; rna = rna[common]
    rows=[]
    for mi in mir.index:
        x=mir.loc[mi]
        if x.nunique()<5: continue
        for gene in rna.index:
            y=rna.loc[gene]
            if y.nunique()<5: continue
            r,p=spearmanr(x,y)
            rows.append([mi,gene,r,p])
    corr=pd.DataFrame(rows, columns=["miRNA","Gene","Spearman_r","pvalue"])
    corr["FDR"]=multipletests(corr["pvalue"], method="fdr_bh")[1]
    corr.to_csv(OUTDIR/"mirna_bridge_correlations.csv", index=False)
    scores=pd.read_csv(SCORE_FILE, index_col=0)
    common2=mir.columns.intersection(scores.index)
    rows2=[]
    for mi in mir.index:
        x=mir.loc[mi, common2]
        if x.nunique()<5: continue
        ra,pa=spearmanr(x, scores.loc[common2, "Angiogenesis_score"])
        re,pe=spearmanr(x, scores.loc[common2, "EMT_score"])
        rows2.append([mi,ra,pa,re,pe])
    mp=pd.DataFrame(rows2, columns=["miRNA","Angio_r","Angio_p","EMT_r","EMT_p"])
    mp["Angio_FDR"]=multipletests(mp["Angio_p"], method="fdr_bh")[1]
    mp["EMT_FDR"]=multipletests(mp["EMT_p"], method="fdr_bh")[1]
    mp.to_csv(OUTDIR/"mirna_program_correlations.csv", index=False)
    print('Saved miRNA outputs')
if __name__ == '__main__':
    main()
