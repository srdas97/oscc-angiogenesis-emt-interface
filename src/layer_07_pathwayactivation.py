import pandas as pd
from pathlib import Path
import gseapy as gp
import matplotlib.pyplot as plt

def apply_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.size": 12,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def save_figure(path):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

INFILE = "results/step_5_bridge_genes/top_300_bridge_genes.csv"
OUTDIR = Path("results/step_6_pathways")
OUTDIR.mkdir(parents=True, exist_ok=True)

def main():
    apply_plot_style()

    df = pd.read_csv(INFILE)
    genes = df["Gene"].tolist()

    print("Running enrichment for", len(genes), "genes")

    enr = gp.enrichr(
        gene_list=genes,
        gene_sets=[
            "MSigDB_Hallmark_2020",
            "Reactome_2022"
        ],
        organism="hsapiens",
        outdir=None
    )

    res = enr.results
    res = res.sort_values("Adjusted P-value")

    res.to_csv(OUTDIR / "pathway_enrichment_results.csv", index=False)

    # Top pathways plot
    top = res.head(15)

    plt.figure(figsize=(6,6))
    plt.barh(top["Term"], -top["Adjusted P-value"].apply(lambda x: -1 * (0 if x==0 else __import__('math').log10(x))))
    plt.xlabel("-log10(adj p-value)")
    plt.title("Top Enriched Pathways")
    plt.gca().invert_yaxis()

    save_figure(OUTDIR / "top_pathways_barplot.png")

    print("Saved pathway results")
    print("Top pathways:")
    print(top[["Term","Adjusted P-value"]].head(10))

if __name__ == "__main__":
    main()
