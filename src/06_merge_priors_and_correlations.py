import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", required=True)
    ap.add_argument("--corr", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pri = pd.read_csv(args.priors)
    cor = pd.read_csv(args.corr)

    pri["Gene_Symbol"] = pri["Gene_Symbol"].astype(str).str.upper()
    cor["Gene_Symbol"] = cor["Gene_Symbol"].astype(str).str.upper()

    df = pri.merge(cor, on="Gene_Symbol", how="inner")

    # Interpretable integrated score (tune weights later)
    df["FinalScore"] = (
        df["PriorScore"].fillna(0) +
        2.0 * df["BridgeScore_Angio_EMT"].fillna(0) +
        0.5 * df["Corr_Hypoxia"].abs().fillna(0)
    )

    df = df.sort_values("FinalScore", ascending=False)
    df.to_csv(args.out, index=False)
    print("Saved:", args.out)
    print(df.head(15)[["Gene_Symbol","Category","PriorScore","BridgeScore_Angio_EMT","FinalScore"]].to_string(index=False))

if __name__ == "__main__":
    main()

