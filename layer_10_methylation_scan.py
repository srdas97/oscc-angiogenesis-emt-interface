#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
METH_FILE = "data_raw/xena/TCGA_HNSC_methylation_450K.tsv"
RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
BRIDGE_FILE = "results/step_5_bridge_genes/top_300_bridge_genes.csv"
OUTDIR = Path("results/step_10_methylation")
OUTDIR.mkdir(parents=True, exist_ok=True)
def main():
    meth=pd.read_csv(METH_FILE, sep="	", index_col=0)
    rna=pd.read_csv(RNA_FILE, index_col=0)
    if rna.shape[0] < rna.shape[1]: rna=rna.T
    rna.index=rna.index.astype(str).str.upper()
    bridge=pd.read_csv(BRIDGE_FILE)
    genes=set(bridge["Gene"].astype(str).str.upper())
    if not genes.intersection(meth.index): meth=meth.T
    meth.index=meth.index.astype(str).str.upper(); meth=meth.loc[meth.index.intersection(genes)]
    common=meth.columns.intersection(rna.columns); meth=meth[common]; rna=rna[common]
    rows=[]
    for gene in meth.index:
        if gene not in rna.index: continue
        x=meth.loc[gene]; y=rna.loc[gene]
        if x.nunique()<3 or y.nunique()<3: continue
        r,p=spearmanr(x,y); rows.append([gene,r,p,x.mean()])
    df=pd.DataFrame(rows, columns=["Gene","Methylation_expression_rho","pvalue","Mean_methylation"])
    df["FDR"]=multipletests(df["pvalue"], method="fdr_bh")[1]
    df.sort_values("FDR").to_csv(OUTDIR/"methylation_expression_associations.csv", index=False)
    df[(df["FDR"]<0.05)&(df["Methylation_expression_rho"]<-0.3)].to_csv(OUTDIR/"significant_methylation_suppressors.csv", index=False)
    print('Saved methylation outputs')
if __name__ == '__main__': main()
