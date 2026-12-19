import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", required=True)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.ranked).head(args.top)
    df[["Gene_Symbol","FinalScore"]].to_csv(args.out, index=False)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
