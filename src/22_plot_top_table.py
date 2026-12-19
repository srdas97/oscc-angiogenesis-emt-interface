import argparse
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.ranked).head(args.top)
    cols = [c for c in ["Gene_Symbol","Category","PriorScore","BridgeScore_Angio_EMT","FinalScore"] if c in df.columns]
    df = df[cols]

    fig, ax = plt.subplots(figsize=(10, 0.35*args.top + 2))
    ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
