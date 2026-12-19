import argparse
import pandas as pd
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirna", required=True)
    ap.add_argument("--expr", required=True)
    ap.add_argument("--bridge", required=True, help="results/gene_program_correlations.csv")
    ap.add_argument("--mirna_rank", required=True, help="results/mirna_program_correlations.csv")
    ap.add_argument("--top_genes", type=int, default=30)
    ap.add_argument("--top_mirna", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    M = pd.read_csv(args.mirna, index_col=0)
    X = pd.read_csv(args.expr, index_col=0)
    bg = pd.read_csv(args.bridge).head(args.top_genes)["Gene_Symbol"].astype(str).str.upper().tolist()
    mr = pd.read_csv(args.mirna_rank).head(args.top_mirna)["miRNA"].astype(str).tolist()

    # Align samples
    common = sorted(set(M.columns).intersection(X.columns))
    M = M[common].astype(float)
    X.columns = X.columns.astype(str)
    X.index = X.index.astype(str).str.upper()
    X = X[common].astype(float)

    rows=[]
    for mir in mr:
        if mir not in M.index: 
            continue
        mv = M.loc[mir].values
        for g in bg:
            if g not in X.index:
                continue
            gv = X.loc[g].values
            if np.nanstd(mv)==0 or np.nanstd(gv)==0:
                continue
            r = float(np.corrcoef(mv, gv)[0,1])
            rows.append([mir, g, r])
    out = pd.DataFrame(rows, columns=["miRNA","Gene_Symbol","Corr_miRNA_vs_Gene"])
    out = out.sort_values("Corr_miRNA_vs_Gene")  # most negative first
    out.to_csv(args.out, index=False)
    print("Saved:", args.out)
    print(out.head(20).to_string(index=False))

if __name__ == "__main__":
    main()
