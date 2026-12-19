import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

infile = "results/step_9_cnv/cnv_expression_associations.csv"
outdir = Path("results/final_figures/layer_09_clean")
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(infile)
df = df.dropna(subset=["CNV_expression_rho", "FDR"]).copy()

df["minus_log10_FDR"] = -np.log10(df["FDR"].clip(lower=1e-300))
drivers = df[df["FDR"] < 0.05].copy()

# Label only the clearest top genes to avoid crowding
label_genes = ["SCARF2", "FKBP7", "MICAL2", "STARD13", "ARSB", "CHSY1", "LOXL3", "DIXDC1"]
label_df = df[df["Gene"].isin(label_genes)].copy()

fig, ax = plt.subplots(figsize=(5.8, 4.8))

# background genes
ax.scatter(
    df["CNV_expression_rho"],
    df["minus_log10_FDR"],
    s=24,
    alpha=0.45,
    linewidth=0,
    label=f"Tested bridge genes, n = {len(df)}"
)

# significant genes
ax.scatter(
    drivers["CNV_expression_rho"],
    drivers["minus_log10_FDR"],
    s=42,
    alpha=0.90,
    edgecolor="black",
    linewidth=0.3,
    label=f"FDR < 0.05, n = {len(drivers)}"
)

ax.axvline(0, color="black", linewidth=0.8)
ax.axhline(-np.log10(0.05), color="black", linewidth=0.8, linestyle="--")

# Manual label offsets to prevent overlap
offsets = {
    "SCARF2":  (0.002, 0.05),
    "FKBP7":   (0.002, 0.05),
    "MICAL2":  (0.006, 0.12),
    "STARD13": (0.006, -0.04),
    "ARSB":    (0.002, 0.05),
    "CHSY1":   (0.006, 0.07),
    "LOXL3":   (0.006, -0.06),
    "DIXDC1":  (0.006, -0.18),
}

for _, row in label_df.iterrows():
    gene = row["Gene"]
    dx, dy = offsets.get(gene, (0.003, 0.05))
    ax.text(
        row["CNV_expression_rho"] + dx,
        row["minus_log10_FDR"] + dy,
        gene,
        fontsize=8,
        ha="left",
        va="center"
    )

ax.set_xlabel("CNV–expression Spearman correlation")
ax.set_ylabel("-log10 FDR")
ax.set_title("CNV-associated bridge genes")

ax.legend(frameon=False, loc="upper left")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.15, 1.05, "A",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()

fig.savefig(outdir / "Fig_09A_cnv_expression_association_landscape_CLEAN.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_09A_cnv_expression_association_landscape_CLEAN.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_09A_cnv_expression_association_landscape_CLEAN.svg", bbox_inches="tight")

plt.close(fig)

print("Saved clean Fig 09A in:", outdir)
print("Significant CNV-associated bridge genes:", len(drivers))
print(label_df[["Gene", "CNV_expression_rho", "FDR"]].to_string(index=False))
