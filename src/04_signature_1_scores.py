import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# --- minimal signature sets (edit/expand later) ---
ANGIO = ["VEGFA","KDR","FLT1","ANGPT2","TEK","PGF","HIF1A","PECAM1","VWF","ESM1"]
EMT   = ["VIM","CDH2","SNAI1","SNAI2","TWIST1","ZEB1","ZEB2","FN1","ITGA5","MMP9"]
HYPOX = ["HIF1A","CA9","SLC2A1","LDHA","ENO1","ALDOA","PGK1","HK2","VEGFA","ADM"]

def score_signature(expr_gxs: pd.DataFrame, genes: list[str]) -> pd.Series:
    """Mean z-scored expression across genes per sample."""
    genes = [g for g in genes if g in expr_gxs.index]
    if len(genes) == 0:
        return pd.Series(index=expr_gxs.columns, dtype=float)

    sub = expr_gxs.loc[genes]
    # zscore per gene across samples
    z = (sub - sub.mean(axis=1).values[:,None]) / (sub.std(axis=1).replace(0, np.nan).values[:,None])
    return z.mean(axis=0, skipna=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="data_processed/tcga_rna.csv")
    ap.add_argument("--genes", required=True, help="candidate_db/genes.csv (optional; not required for scoring)")
    ap.add_argument("--out", required=True, help="results/program_scores.csv")
    args = ap.parse_args()

    expr = pd.read_csv(args.expr, index_col=0)

    # Auto-fix orientation:
    # We want genes x samples with TCGA sample IDs as columns.
    # If the index looks like TCGA sample IDs, transpose.
    if expr.index.astype(str).str.startswith("TCGA-").mean() > 0.5:
        expr = expr.T

    # Force string labels
    expr.index = expr.index.astype(str).str.strip()
    expr.columns = expr.columns.astype(str).str.strip()

    outdir = Path(args.out).parent
    outdir.mkdir(parents=True, exist_ok=True)

    ang = score_signature(expr, ANGIO)
    emt = score_signature(expr, EMT)
    hyp = score_signature(expr, HYPOX)

    out = pd.DataFrame({
        "AngiogenesisScore_proxy": ang,
        "EMT_MetastasisScore_proxy": emt,
        "HypoxiaScore_proxy": hyp,
    })
    out.index.name = "sample"
    out.to_csv(args.out)

    # Print match stats so you can see it's working
    print("Saved:", args.out)
    print("Matched genes:")
    print("  Angio:", sum(g in expr.index for g in ANGIO), "/", len(ANGIO))
    print("  EMT  :", sum(g in expr.index for g in EMT), "/", len(EMT))
    print("  Hypox:", sum(g in expr.index for g in HYPOX), "/", len(HYPOX))

if __name__ == "__main__":
    main()
