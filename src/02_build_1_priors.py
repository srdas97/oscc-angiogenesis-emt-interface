import argparse
import pandas as pd

def map_evidence(x):
    """
    Converts evidence text into a numeric score.

    Supports:
    - Qualitative tags: Strong/Moderate/Weak (or High/Medium/Low)
    - Source-based evidence: TCGA/GEO/CPTAC/ICGC/single-cell/proteomics/bulk, etc.
      (mapped to a default "moderate" score so it counts in PriorScore)
    """
    if pd.isna(x):
        return 0

    s = str(x).strip().lower()
    if not s or s == "nan":
        return 0

    # Qualitative evidence
    if "strong" in s or "high" in s:
        return 3
    if "moderate" in s or "medium" in s:
        return 2
    if "weak" in s or "low" in s:
        return 1

    # Source-based evidence (your sheet uses things like "TCGA/GEO")
    sources = [
        "tcga", "geo", "cptac", "icgc",
        "singlecell", "single-cell", "scrna", "sc rna",
        "proteom", "proteomics", "bulk", "rnaseq", "rna-seq"
    ]
    if any(src in s for src in sources):
        return 2  # treat presence in a major public dataset as moderate evidence

    return 0

def category_bonus(x):
    """
    Small bonus for explicit 'bridge' genes (e.g., Angio↔EMT bridge).
    """
    if pd.isna(x):
        return 0
    s = str(x).strip().lower()
    return 1 if "bridge" in s else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", required=True, help="candidate_db/genes.csv")
    ap.add_argument("--out", required=True, help="candidate_db/gene_prior_table.csv")
    args = ap.parse_args()

    g = pd.read_csv(args.genes)

    # Ensure required columns exist even if the sheet formatting changes
    for col in ["Evidence_Literature", "Evidence_Dataset", "Category", "Pathway", "Notes"]:
        if col not in g.columns:
            g[col] = ""

    g["Gene_Symbol"] = g["Gene_Symbol"].astype(str).str.strip()

    g["LiteratureScore"] = g["Evidence_Literature"].apply(map_evidence)
    g["DatasetScore"] = g["Evidence_Dataset"].apply(map_evidence)
    g["CategoryBonus"] = g["Category"].apply(category_bonus)

    g["PriorScore"] = g["LiteratureScore"] + g["DatasetScore"] + g["CategoryBonus"]

    keep = [
        "Gene_Symbol", "Category", "Evidence_Literature", "Evidence_Dataset", "Pathway", "Notes",
        "LiteratureScore", "DatasetScore", "CategoryBonus", "PriorScore"
    ]
    g[keep].to_csv(args.out, index=False)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
