import argparse
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Parse master candidate Excel file")
    parser.add_argument("--xlsx", required=True, help="Master_Candidate_List_v1_filled.xlsx")
    parser.add_argument("--outdir", required=True, help="Output directory (candidate_db)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load Excel
    xls = pd.ExcelFile(args.xlsx)

    # Expecting sheets: Genes, miRNA, Pathways
    genes = pd.read_excel(xls, "Genes")
    mirna = pd.read_excel(xls, "miRNA")
    pathways = pd.read_excel(xls, "Pathways")

    # ---------- Clean GENES ----------
    genes["Gene_Symbol"] = genes["Gene_Symbol"].astype(str).str.strip()
    genes = genes.dropna(subset=["Gene_Symbol"])
    genes = genes[genes["Gene_Symbol"] != ""]
    genes = genes.drop_duplicates(subset=["Gene_Symbol"])

    # ---------- Clean miRNA ----------
    mirna["miRNA"] = mirna["miRNA"].astype(str).str.strip()
    mirna = mirna.dropna(subset=["miRNA"])
    mirna = mirna[mirna["miRNA"] != ""]
    mirna = mirna.drop_duplicates(subset=["miRNA"])

    # ---------- Clean Pathways ----------
    pathways["Pathway"] = pathways["Pathway"].astype(str).str.strip()
    pathways = pathways.dropna(subset=["Pathway"])
    pathways = pathways[pathways["Pathway"] != ""]
    pathways = pathways.drop_duplicates(subset=["Pathway"])

    # Save
    genes.to_csv(outdir / "genes.csv", index=False)
    mirna.to_csv(outdir / "mirna.csv", index=False)
    pathways.to_csv(outdir / "pathways.csv", index=False)

    print("✅ Parsed master candidate list successfully")
    print("Saved:")
    print(" -", outdir / "genes.csv")
    print(" -", outdir / "mirna.csv")
    print(" -", outdir / "pathways.csv")

if __name__ == "__main__":
    main()
