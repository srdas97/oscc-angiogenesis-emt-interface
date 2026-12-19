import argparse
import pandas as pd
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirna", required=True, help="data_processed_new/tcga_mirna.csv")
    ap.add_argument("--program", required=True, help="results/program_scores.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=200)
    args = ap.parse_args()

    M = pd.read_csv(args.mirna, index_col=0)
    P = pd.read_csv(args.program).set_index("sample")

    common = sorted(set(M.columns).intersection(P.index))
    M = M[common].astype(float)
    P = P.loc[common]

    ang = P["AngiogenesisScore_proxy"].astype(float).values
    emt = P["EMT_MetastasisScore_proxy"].astype(float).values
    hyp = P["HypoxiaScore_proxy"].astype(float).values

    rows=[]
    for mir in M.index:
        v = M.loc[mir].values
        if np.nanstd(v)==0: 
            continue
        rows.append([
            mir,
            float(np.corrcoef(v, ang)[0,1]),
            float(np.corrcoef(v, emt)[0,1]),
            float(np.corrcoef(v, hyp)[0,1])
        ])
    out = pd.DataFrame(rows, columns=["miRNA","Corr_Angiogenesis","Corr_EMT","Corr_Hypoxia"])
    out["BridgeScore_Angio_EMT"] = out["Corr_Angiogenesis"].abs() + out["Corr_EMT"].abs()
    out = out.sort_values("BridgeScore_Angio_EMT", ascending=False)
    out.to_csv(args.out, index=False)
    print("Saved:", args.out)
    print(out.head(15).to_string(index=False))

if __name__ == "__main__":
    main()
