import argparse
import pandas as pd
from pathlib import Path

def load_xena_matrix(path: str) -> pd.DataFrame:
    """
    Load UCSC Xena sampleMap matrix.
    Typical format:
      sample <tab> TCGA-.. <tab> TCGA-..
      VEGFA <tab>  3.2    <tab>  1.1
    So the first column (often named 'sample') is the row identifier (gene/miRNA/feature).
    """
    df = pd.read_csv(path, sep="\t", dtype=str)

    # First column is the row ID (gene/miRNA/feature)
    first_col = df.columns[0]
    df = df.set_index(first_col)

    # Convert all values to numeric when possible
    df = df.apply(pd.to_numeric, errors="coerce")

    # Clean labels
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    return df

def load_clinical_matrix(path: str) -> pd.DataFrame:
    """
    Clinical matrix may be wide or long; we keep as-is.
    Often first column is 'sample' or 'participant'.
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    # If there's a 'sample' column, set it as index
    if "sample" in df.columns:
        df = df.set_index("sample")
    else:
        df = df.set_index(df.columns[0])
    df.index = df.index.astype(str).str.strip()
    return df

def main():
    ap = argparse.ArgumentParser(description="Load TCGA RNA, miRNA and clinical from UCSC Xena files")
    ap.add_argument("--rna", required=True)
    ap.add_argument("--mirna", required=True)
    ap.add_argument("--clinical", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading RNA:", args.rna)
    rna = load_xena_matrix(args.rna)
    rna.to_csv(outdir / "tcga_rna.csv")
    print("Saved:", outdir / "tcga_rna.csv", "shape:", rna.shape)

    print("Loading miRNA:", args.mirna)
    mirna = load_xena_matrix(args.mirna)
    mirna.to_csv(outdir / "tcga_mirna.csv")
    print("Saved:", outdir / "tcga_mirna.csv", "shape:", mirna.shape)

    print("Loading clinical:", args.clinical)
    clin = load_clinical_matrix(args.clinical)
    clin.to_csv(outdir / "tcga_clinical.csv")
    print("Saved:", outdir / "tcga_clinical.csv", "shape:", clin.shape)

if __name__ == "__main__":
    main()
