import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =============================
# Publication style
# =============================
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

# =============================
# Input / output
# =============================
infile = "results/step_5_bridge_genes/bridge_genes_filtered_strict.csv"
topfile = "results/step_5_bridge_genes/top_300_bridge_genes.csv"

outdir = Path("results/final_figures/layer_06")
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(infile)
top = pd.read_csv(topfile)

print("Strict bridge genes:", df.shape)
print("Top bridge genes:", top.shape)

# Make sure Mean_abs_r exists
if "Mean_abs_r" not in df.columns:
    df["Mean_abs_r"] = df[["Angio_r", "EMT_r"]].abs().mean(axis=1)

if "Mean_abs_r" not in top.columns:
    top["Mean_abs_r"] = top[["Angio_r", "EMT_r"]].abs().mean(axis=1)

# =============================
# Fig 06A: Strict bridge-gene landscape
# =============================
fig, ax = plt.subplots(figsize=(5.2, 4.4))

ax.scatter(
    df["Angio_r"],
    df["EMT_r"],
    s=14,
    alpha=0.55,
    linewidth=0,
    label=f"Strict bridge genes, n = {len(df)}"
)

# Highlight top 100
top100 = top.head(100)
ax.scatter(
    top100["Angio_r"],
    top100["EMT_r"],
    s=22,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.25,
    label="Top 100"
)

ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Correlation with angiogenesis score")
ax.set_ylabel("Correlation with EMT score")
ax.set_title("Strict angiogenesis–EMT bridge genes")
ax.legend(frameon=False, loc="lower right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.05, "A",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_06A_strict_bridge_gene_landscape.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06A_strict_bridge_gene_landscape.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06A_strict_bridge_gene_landscape.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 06B: Top 25 strict bridge genes
# =============================
top25 = top.head(25).copy()
top25 = top25.sort_values("Mean_abs_r", ascending=True)

fig, ax = plt.subplots(figsize=(5.6, 6.2))

ax.barh(
    top25["Gene"],
    top25["Mean_abs_r"]
)

ax.set_xlabel("Mean absolute correlation")
ax.set_ylabel("")
ax.set_title("Top strict bridge genes")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.03, "B",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_06B_top25_strict_bridge_genes.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06B_top25_strict_bridge_genes.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06B_top25_strict_bridge_genes.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 06C: Angio_r and EMT_r side-by-side for top 20
# =============================
top20 = top.head(20).copy()
top20 = top20.sort_values("Mean_abs_r", ascending=True)

y = range(len(top20))
height = 0.38

fig, ax = plt.subplots(figsize=(6.2, 5.8))

ax.barh(
    [i - height/2 for i in y],
    top20["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax.barh(
    [i + height/2 for i in y],
    top20["EMT_r"],
    height=height,
    label="EMT"
)

ax.set_yticks(list(y))
ax.set_yticklabels(top20["Gene"])

ax.set_xlabel("Spearman correlation")
ax.set_ylabel("")
ax.set_title("Top bridge genes correlate with both programs")
ax.legend(frameon=False, loc="lower right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.03, "C",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_06C_top20_angio_emt_correlations.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06C_top20_angio_emt_correlations.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06C_top20_angio_emt_correlations.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Save top table for manuscript/PPT
# =============================
top.head(50).to_csv(outdir / "Fig_06_top50_strict_bridge_genes_table.csv", index=False)

print("Saved Layer 6 figures in:", outdir)
print("Files:")
for f in sorted(outdir.glob("*")):
    print(" -", f)
