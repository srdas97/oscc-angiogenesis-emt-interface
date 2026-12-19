
import argparse
import pandas as pd
import numpy as np

def zscore_cols(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0).replace(0, np.nan)
    return (X - mu) / sd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="tcga_rna.csv (genes x samples)")
    ap.add_argument("--genes", required=True, help="candidate_db/genes.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    expr = pd.read_csv(args.expr, index_col=0)
    meta = pd.read_csv(args.genes)
    meta["Gene_Symbol"] = meta["Gene_Symbol"].astype(str).str.strip()

    X = expr.T  # samples x genes
    present = [g for g in meta["Gene_Symbol"].tolist() if g in X.columns]
    Z = zscore_cols(X[present])

    def score(keyword):
        subset = meta[meta["Category"].astype(str).str.lower().str.contains(keyword, na=False)]["Gene_Symbol"].tolist()
        subset = [g for g in subset if g in Z.columns]
        if len(subset) == 0:
            return pd.Series(np.nan, index=Z.index)
        return Z[subset].mean(axis=1)

    out = pd.DataFrame(index=Z.index)
    out["AngiogenesisScore_proxy"] = score("angio")
    out["EMT_MetastasisScore_proxy"] = score("metast")
    out["HypoxiaScore_proxy"] = score("hypox")
    out.to_csv(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
