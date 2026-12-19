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
    "legend.fontsize": 8.5,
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

outdir = Path("results/final_figures/layer_06_final")
outdir.mkdir(parents=True, exist_ok=True)

strict = pd.read_csv(strict_file)
top = pd.read_csv(top_file)

for df in [strict, top]:
    if "Mean_abs_r" not in df.columns:
        df["Mean_abs_r"] = df[["Angio_r", "EMT_r"]].abs().mean(axis=1)

top100 = top.head(100).copy()

# Use top 15 for clean Panel B
topN = top.head(15).copy()
topN = topN.sort_values("Mean_abs_r", ascending=True)

print("Strict bridge genes:", strict.shape)
print("Top table:", top.shape)
print("Top 15 genes:")
print(top.head(15)[["Gene", "Angio_r", "EMT_r", "Mean_abs_r"]].to_string(index=False))

# ============================================================
# Panel A: clean strict bridge-gene landscape
# ============================================================
fig, ax = plt.subplots(figsize=(5.7, 4.8))

ax.scatter(
    strict["Angio_r"],
    strict["EMT_r"],
    s=13,
    alpha=0.35,
    linewidth=0,
    label=f"Strict bridge genes"
)

ax.scatter(
    top100["Angio_r"],
    top100["EMT_r"],
    s=24,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.25,
    label="Top 100 ranked genes"
)

ax.axhline(0, color="black", linewidth=0.7)
ax.axvline(0, color="black", linewidth=0.7)

# Add clean information box instead of gene labels
ax.text(
    0.04, 0.96,
    f"Strict genes = {len(strict)}\nTop ranked = 100",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor="white",
        edgecolor="black",
        linewidth=0.6
    )
)

ax.set_xlabel("Correlation with angiogenesis score")
ax.set_ylabel("Correlation with EMT score")
ax.set_title("Strict Angio–EMT bridge-gene landscape")

# Cleaner limits: retains negative cluster and main positive cluster
ax.set_xlim(-0.65, 0.98)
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
fig.savefig(outdir / "Fig_06A_bridge_gene_landscape_FINAL.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06A_bridge_gene_landscape_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06A_bridge_gene_landscape_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Panel B: clean top bridge-gene signed correlations
# ============================================================
y = np.arange(len(topN))
height = 0.36

fig, ax = plt.subplots(figsize=(6.6, 5.2))

ax.barh(
    y - height/2,
    topN["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax.barh(
    y + height/2,
    topN["EMT_r"],
    height=height,
    label="EMT"
)

ax.set_yticks(y)
ax.set_yticklabels(topN["Gene"])

ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Spearman correlation")
ax.set_ylabel("")
ax.set_title("Top bridge genes correlate with both programs")

ax.set_xlim(0.65, 0.96)

# Legend outside, not covering bars
ax.legend(
    frameon=False,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    borderaxespad=0
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.04, "B",
    transform=ax.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_06B_top_bridge_genes_FINAL.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06B_top_bridge_genes_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06B_top_bridge_genes_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Combined final Figure 6
# ============================================================
fig = plt.figure(figsize=(12.8, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.38)

# ----------------------------
# Combined Panel A
# ----------------------------
ax1 = fig.add_subplot(gs[0, 0])

ax1.scatter(
    strict["Angio_r"],
    strict["EMT_r"],
    s=11,
    alpha=0.32,
    linewidth=0,
    label="Strict bridge genes"
)

ax1.scatter(
    top100["Angio_r"],
    top100["EMT_r"],
    s=22,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.25,
    label="Top 100 ranked genes"
)

ax1.axhline(0, color="black", linewidth=0.7)
ax1.axvline(0, color="black", linewidth=0.7)

ax1.text(
    0.04, 0.96,
    f"Strict genes = {len(strict)}\nTop ranked = 100",
    transform=ax1.transAxes,
    ha="left",
    va="top",
    fontsize=8,
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor="white",
        edgecolor="black",
        linewidth=0.6
    )
)

ax1.set_xlabel("Correlation with angiogenesis score")
ax1.set_ylabel("Correlation with EMT score")
ax1.set_title("Strict Angio–EMT bridge-gene landscape")
ax1.set_xlim(-0.65, 0.98)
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

# ----------------------------
# Combined Panel B
# ----------------------------
ax2 = fig.add_subplot(gs[0, 1])

ax2.barh(
    y - height/2,
    topN["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax2.barh(
    y + height/2,
    topN["EMT_r"],
    height=height,
    label="EMT"
)

ax2.set_yticks(y)
ax2.set_yticklabels(topN["Gene"])

ax2.axvline(0, color="black", linewidth=0.8)

ax2.set_xlabel("Spearman correlation")
ax2.set_ylabel("")
ax2.set_title("Top bridge genes correlate with both programs")

# Zoom to make differences visible
ax2.set_xlim(0.65, 0.96)

ax2.legend(
    frameon=False,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    borderaxespad=0
)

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

fig.savefig(outdir / "Fig_06_combined_FINAL.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_06_combined_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_06_combined_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Save tables
# ============================================================
top100.to_csv(outdir / "Fig_06_top100_bridge_genes_table.csv", index=False)
top.head(15).to_csv(outdir / "Fig_06_top15_bridge_genes_table.csv", index=False)

print("Saved FINAL Figure 6 files in:", outdir)
print("Use this file:")
print(outdir / "Fig_06_combined_FINAL.png")

print("\nTop 15 bridge genes:")
print(
    top.head(15)[["Gene", "Angio_r", "EMT_r", "Mean_abs_r"]]
    .to_string(index=False)
)
