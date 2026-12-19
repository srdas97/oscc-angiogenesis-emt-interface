import argparse
import pandas as pd

def map_evidence(x):
    if pd.isna(x):
        return 0
    s = str(x).strip().lower()
    if "strong" in s or "high" in s:
        return 3
    if "moderate" in s or "medium" in s:
        return 2
    if "weak" in s or "low" in s:
        return 1
    return 0

def category_bonus(x):
    if pd.isna(x):
        return 0
    s = str(x).strip().lower()
    return 1 if "bridge" in s else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    g = pd.read_csv(args.genes)

    # Ensure required columns exist
    for col in ["Evidence_Literature", "Evidence_Dataset", "Category", "Pathway", "Notes"]:
        if col not in g.columns:
            g[col] = ""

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
