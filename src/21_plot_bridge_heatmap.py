import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr", required=True)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.corr).head(args.top)
    mat = df[["Corr_Angiogenesis","Corr_EMT","Corr_Hypoxia"]].copy()
    mat.index = df["Gene_Symbol"].astype(str)

    plt.figure(figsize=(4, 0.25*args.top + 2))
    plt.imshow(mat.values, aspect="auto")
    plt.yticks(range(len(mat.index)), mat.index)
    plt.xticks(range(3), ["Angio","EMT","Hypoxia"])
    plt.colorbar(label="Pearson r")
    plt.title(f"Top {args.top} Angio↔EMT bridge genes")
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
