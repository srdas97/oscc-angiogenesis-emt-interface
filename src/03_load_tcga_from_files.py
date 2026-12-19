import argparse
import pandas as pd
from pathlib import Path

def read_table(path):
    p = str(path)
    if p.endswith(".csv"):
        return pd.read_csv(p, low_memory=False)
    return pd.read_csv(p, sep="\t", low_memory=False)

def looks_like_samples(labels):
    labels = list(labels)
    s = sum(str(x).startswith("TCGA-") for x in labels)
    return s >= max(3, int(0.3 * len(labels)))

def set_index_if_present(df, candidates):
    for c in candidates:
        if c in df.columns:
            return df.set_index(c)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rna", required=True)
    ap.add_argument("--mirna", required=True)
    ap.add_argument("--clinical", default=None)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rna = read_table(args.rna)
    mir = read_table(args.mirna)

    rna = set_index_if_present(rna, ["Gene_Symbol","gene_symbol","gene","Gene","symbol","id","Ensembl_ID","Ensembl"])
    mir = set_index_if_present(mir, ["miRNA","mirna","Name","name","id","ID"])

    if not looks_like_samples(rna.columns) and looks_like_samples(rna.index):
        rna = rna.T
    if not looks_like_samples(mir.columns) and looks_like_samples(mir.index):
        mir = mir.T

    rna = rna.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="all")
    mir = mir.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="all")

    rna.to_csv(outdir / "tcga_rna.csv")
    mir.to_csv(outdir / "tcga_mirna.csv")
    print("Saved:", outdir / "tcga_rna.csv")
    print("Saved:", outdir / "tcga_mirna.csv")

    if args.clinical:
        clin = read_table(args.clinical)
        clin.to_csv(outdir / "tcga_clinical.csv", index=False)
        print("Saved:", outdir / "tcga_clinical.csv")

if __name__ == "__main__":
    main()
