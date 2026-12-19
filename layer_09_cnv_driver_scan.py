import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
CNV_FILE = "data_raw/xena/TCGA_HNSC_GISTIC2.tsv"
RNA_FILE = "data_processed_new/tcga_rna_oscc.csv"
BRIDGE_FILE = "results/step_5_bridge_genes/top_300_bridge_genes.csv"
OUTDIR = Path("results/step_9_cnv")
OUTDIR.mkdir(parents=True, exist_ok=True)
def main():
    cnv = pd.read_csv(CNV_FILE, sep="	", index_col=0)
    rna = pd.read_csv(RNA_FILE, index_col=0)
    if rna.shape[0] < rna.shape[1]: rna = rna.T
    rna.index = rna.index.astype(str).str.upper()
    bridge = pd.read_csv(BRIDGE_FILE)
    genes = set(bridge["Gene"].astype(str).str.upper())
    if not genes.intersection(cnv.index): cnv = cnv.T
    cnv.index = cnv.index.astype(str).str.upper(); cnv = cnv.loc[cnv.index.intersection(genes)]
    common = cnv.columns.intersection(rna.columns); cnv = cnv[common]; rna = rna[common]
    rows=[]
    for gene in cnv.index:
        if gene not in rna.index: continue
        x=cnv.loc[gene]; y=rna.loc[gene]
        if x.nunique()<2 or y.nunique()<3: continue
        r,p=spearmanr(x,y)
        rows.append([gene,r,p,(x>=1).mean(),(x<=-1).mean()])
    df=pd.DataFrame(rows, columns=["Gene","CNV_expression_rho","pvalue","Amplification_frequency","Deletion_frequency"])
    df["FDR"]=multipletests(df["pvalue"], method="fdr_bh")[1]
    df.sort_values("FDR").to_csv(OUTDIR/"cnv_expression_associations.csv", index=False)
    df[(df["FDR"]<0.05)&(df["CNV_expression_rho"].abs()>0.3)].to_csv(OUTDIR/"significant_cnv_drivers.csv", index=False)
    print('Saved CNV outputs')
if __name__ == '__main__': main()
