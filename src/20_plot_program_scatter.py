import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.program).set_index("sample")
    x = df["AngiogenesisScore_proxy"]
    y = df["EMT_MetastasisScore_proxy"]

    plt.figure(figsize=(6,6))
    plt.scatter(x, y, s=10)
    plt.axhline(y.median(), linewidth=1)
    plt.axvline(x.median(), linewidth=1)
    plt.xlabel("Angiogenesis score (z-mean)")
    plt.ylabel("EMT/Metastasis score (z-mean)")
    plt.title("TCGA-HNSC: Angiogenesis vs EMT programs")
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
