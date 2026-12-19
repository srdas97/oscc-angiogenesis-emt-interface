import argparse
import pandas as pd
import re

def parse_gtf(gtf_path):
    """
    Extract Ensembl gene_id -> gene_name mapping from GTF
    """
    mapping = {}

    with open(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            if "\tgene\t" not in line:
                continue

            fields = line.strip().split("\t")
            attrs = fields[8]

            gene_id = re.search(r'gene_id "([^"]+)"', attrs)
            gene_name = re.search(r'gene_name "([^"]+)"', attrs)

            if gene_id and gene_name:
                gid = gene_id.group(1).split(".")[0]  # remove version
                gname = gene_name.group(1)
                mapping[gid] = gname

    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True, help="Expression CSV with Ensembl IDs as rows")
    ap.add_argument("--gtf", required=True, help="Gencode GTF file")
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()

    print("Loading expression matrix...")
    expr = pd.read_csv(args.expr, index_col=0)

    print("Parsing GTF...")
    mapping = parse_gtf(args.gtf)

    print("Mapping Ensembl IDs → Gene Symbols...")
    new_index = []

    for gid in expr.index:
        gid_clean = gid.split(".")[0]
        new_index.append(mapping.get(gid_clean, None))

    expr["Gene_Symbol"] = new_index
    expr = expr.dropna(subset=["Gene_Symbol"])

    expr = (
        expr
        .groupby("Gene_Symbol")
        .mean()
    )

    expr.to_csv(args.out)
    print(f"✅ Saved gene-symbol expression matrix: {args.out}")
    print("Final shape:", expr.shape)


if __name__ == "__main__":
    main()

