import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# ============================================================
# Publication style
# ============================================================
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

# ============================================================
# Input/output
# ============================================================
strict_file = Path("results/step_5_bridge_genes/bridge_genes_filtered_strict.csv")
top_file = Path("results/step_5_bridge_genes/top_300_bridge_genes.csv")

outdir = Path("results/final_figures/layer_06_best")
outdir.mkdir(parents=True, exist_ok=True)

strict = pd.read_csv(strict_file)
top = pd.read_csv(top_file)

# Make sure Mean_abs_r exists
for df in [strict, top]:
    if "Mean_abs_r" not in df.columns:
        df["Mean_abs_r"] = df[["Angio_r", "EMT_r"]].abs().mean(axis=1)

top100 = top.head(100).copy()
top20 = top.head(20).copy()
top20 = top20.sort_values("Mean_abs_r", ascending=True)

print("Strict bridge genes:", strict.shape)
print("Top table:", top.shape)
print("Top 20 genes:")
print(top.head(20)[["Gene", "Angio_r", "EMT_r", "Mean_abs_r"]].to_string(index=False))

# ============================================================
# Fig 06A: strict bridge-gene landscape, improved
# ============================================================
fig, ax = plt.subplots(figsize=(5.6, 4.8))

# Background strict genes
ax.scatter(
    strict["Angio_r"],
    strict["EMT_r"],
    s=14,
    alpha=0.45,
    linewidth=0,
    label=f"Strict bridge genes, n = {len(strict)}"
)

# Highlight top 100
ax.scatter(
    top100["Angio_r"],
    top100["EMT_r"],
    s=26,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.25,
    label="Top 100 ranked genes"
)

# Zero lines
ax.axhline(0, color="black", linewidth=0.7)
ax.axvline(0, color="black", linewidth=0.7)

# Label selected top genes
label_genes = [
    "LAMA4", "NID2", "COL6A3", "PDGFRB",
    "GPR124", "COL3A1", "ITGA1", "FBN1",
    "DDR2", "VCAN", "SPARC"
]

label_df = top[top["Gene"].isin(label_genes)].copy()

# Manual offsets to reduce overlap
offsets = {
    "LAMA4":  (0.008, 0.020),
    "NID2":   (0.008, -0.020),
    "COL6A3": (0.008, 0.020),
    "PDGFRB": (0.008, -0.018),
    "GPR124": (0.008, 0.020),
    "COL3A1": (0.008, -0.020),
    "ITGA1":  (0.008, 0.020),
    "FBN1":   (0.008, -0.020),
    "DDR2":   (0.008, 0.018),
    "VCAN":   (0.008, -0.018),
    "SPARC":  (0.008, -0.020),
}

for _, row in label_df.iterrows():
    dx, dy = offsets.get(row["Gene"], (0.008, 0.01))
    ax.text(
        row["Angio_r"] + dx,
        row["EMT_r"] + dy,
        row["Gene"],
        fontsize=7.5,
        ha="left",
        va="center"
    )

ax.set_xlabel("Correlation with angiogenesis score")
ax.set_ylabel("Correlation with EMT score")
ax.set_title("Strict angiogenesis–EMT bridge genes")

# Better zoom while retaining negative cluster
ax.set_xlim(-0.65, 1.00)
ax.set_ylim(-0.65, 0.95)

ax.legend(frameon=False, loc="lower right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.05, "A",
    transform=ax.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_06A_strict_bridge_gene_landscape_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06A_strict_bridge_gene_landscape_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06A_strict_bridge_gene_landscape_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Fig 06B: top bridge genes, signed Angio and EMT correlations
# ============================================================
y = np.arange(len(top20))
height = 0.38

fig, ax = plt.subplots(figsize=(6.3, 5.8))

ax.barh(
    y - height/2,
    top20["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax.barh(
    y + height/2,
    top20["EMT_r"],
    height=height,
    label="EMT"
)

ax.set_yticks(y)
ax.set_yticklabels(top20["Gene"])

ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Spearman correlation")
ax.set_ylabel("")
ax.set_title("Top bridge genes correlate with both programs")

# Move legend outside to avoid overlap
ax.legend(
    frameon=False,
    loc="lower right",
    bbox_to_anchor=(1.0, 0.02)
)

ax.set_xlim(0, max(top20["Angio_r"].max(), top20["EMT_r"].max()) * 1.10)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.03, "B",
    transform=ax.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_06B_top_bridge_genes_angio_emt_correlations_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06B_top_bridge_genes_angio_emt_correlations_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06B_top_bridge_genes_angio_emt_correlations_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Combined Figure 6
# ============================================================
fig = plt.figure(figsize=(12.5, 5.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.35)

# Panel A combined
ax1 = fig.add_subplot(gs[0, 0])

ax1.scatter(
    strict["Angio_r"],
    strict["EMT_r"],
    s=12,
    alpha=0.42,
    linewidth=0,
    label=f"Strict bridge genes, n = {len(strict)}"
)

ax1.scatter(
    top100["Angio_r"],
    top100["EMT_r"],
    s=24,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.25,
    label="Top 100 ranked genes"
)

ax1.axhline(0, color="black", linewidth=0.7)
ax1.axvline(0, color="black", linewidth=0.7)

for _, row in label_df.iterrows():
    dx, dy = offsets.get(row["Gene"], (0.008, 0.01))
    ax1.text(
        row["Angio_r"] + dx,
        row["EMT_r"] + dy,
        row["Gene"],
        fontsize=7,
        ha="left",
        va="center"
    )

ax1.set_xlabel("Correlation with angiogenesis score")
ax1.set_ylabel("Correlation with EMT score")
ax1.set_title("Strict angiogenesis–EMT bridge genes")
ax1.set_xlim(-0.65, 1.00)
ax1.set_ylim(-0.65, 0.95)
ax1.legend(frameon=False, loc="lower right")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.text(
    -0.16, 1.05, "A",
    transform=ax1.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

# Panel B combined
ax2 = fig.add_subplot(gs[0, 1])

ax2.barh(
    y - height/2,
    top20["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax2.barh(
    y + height/2,
    top20["EMT_r"],
    height=height,
    label="EMT"
)

ax2.set_yticks(y)
ax2.set_yticklabels(top20["Gene"])
ax2.axvline(0, color="black", linewidth=0.8)

ax2.set_xlabel("Spearman correlation")
ax2.set_ylabel("")
ax2.set_title("Top bridge genes correlate with both programs")
ax2.set_xlim(0, max(top20["Angio_r"].max(), top20["EMT_r"].max()) * 1.10)

ax2.legend(frameon=False, loc="lower right")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

ax2.text(
    -0.16, 1.05, "B",
    transform=ax2.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

fig.savefig(outdir / "Fig_06_combined_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06_combined_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06_combined_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Save table
# ============================================================
top.head(100).to_csv(outdir / "Fig_06_top100_bridge_genes_table.csv", index=False)
top20.sort_values("Mean_abs_r", ascending=False).to_csv(
    outdir / "Fig_06_top20_bridge_genes_table.csv",
    index=False
)

print("Saved BEST Figure 6 files in:", outdir)
print("Use this for manuscript/PPT:")
print(outdir / "Fig_06_combined_BEST.png")
print("\nTop 20 bridge genes:")
print(
    top20.sort_values("Mean_abs_r", ascending=False)
    [["Gene", "Angio_r", "EMT_r", "Mean_abs_r"]]
    .to_string(index=False)
)
