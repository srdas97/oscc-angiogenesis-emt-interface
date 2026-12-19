import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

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

outdir4 = Path("results/final_figures/layer_04_final")
outdir5 = Path("results/final_figures/layer_05_final")
outdir4.mkdir(parents=True, exist_ok=True)
outdir5.mkdir(parents=True, exist_ok=True)

# ============================================================
# FIGURE 4: Angio–EMT program coupling
# ============================================================
scores = pd.read_csv("results/step_3_program_scores/program_scores.csv", index_col=0)

rho, pval = spearmanr(scores["Angiogenesis_score"], scores["EMT_score"])
n = scores[["Angiogenesis_score", "EMT_score"]].dropna().shape[0]

fig, ax = plt.subplots(figsize=(5.2, 4.5))

ax.scatter(
    scores["Angiogenesis_score"],
    scores["EMT_score"],
    s=28,
    alpha=0.72,
    edgecolor="black",
    linewidth=0.25
)

ax.axhline(0, color="black", linewidth=0.7)
ax.axvline(0, color="black", linewidth=0.7)

ax.text(
    0.04, 0.96,
    f"Spearman ρ = {rho:.2f}\np = {pval:.2e}\nn = {n}",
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

ax.set_xlabel("Angiogenesis score")
ax.set_ylabel("EMT score")
ax.set_title("Angiogenesis–EMT program coupling")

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
fig.savefig(outdir4 / "Fig_04A_angio_emt_coupling_FINAL.png", bbox_inches="tight")
fig.savefig(outdir4 / "Fig_04A_angio_emt_coupling_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir4 / "Fig_04A_angio_emt_coupling_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Load Layer 5 gene-program correlations
# ============================================================
df = pd.read_csv("results/step_5_bridge_genes/gene_program_correlations_full.csv")

df = df.dropna(subset=["Angio_r", "EMT_r"]).copy()
df["Mean_abs_r"] = df[["Angio_r", "EMT_r"]].abs().mean(axis=1)

# Global bridge definition for Figure 5:
# same-direction and at least moderate correlation with both programs
bridge = df[
    (df["Same_direction"] == True) &
    (df["Angio_r"].abs() >= 0.10) &
    (df["EMT_r"].abs() >= 0.10)
].copy()

# Strong bridge subset for highlighting
strong_bridge = df[
    (df["Same_direction"] == True) &
    (df["Angio_r"].abs() >= 0.40) &
    (df["EMT_r"].abs() >= 0.40)
].copy()

top20 = (
    bridge.sort_values("Mean_abs_r", ascending=False)
    .head(20)
    .copy()
)

top15 = (
    bridge.sort_values("Mean_abs_r", ascending=False)
    .head(15)
    .copy()
)

print("All tested genes:", len(df))
print("Bridge genes:", len(bridge))
print("Strong bridge genes:", len(strong_bridge))
print("Top bridge genes:")
print(top20[["Gene", "Angio_r", "EMT_r", "Mean_abs_r"]].to_string(index=False))

# ============================================================
# FIGURE 5A: cleaner global gene-program landscape
# ============================================================
fig, ax = plt.subplots(figsize=(5.7, 4.8))

# all genes background
ax.scatter(
    df["Angio_r"],
    df["EMT_r"],
    s=8,
    alpha=0.18,
    linewidth=0,
    label=f"All genes, n = {len(df)}"
)

# strong bridge genes only highlighted to avoid overcrowding
ax.scatter(
    strong_bridge["Angio_r"],
    strong_bridge["EMT_r"],
    s=18,
    alpha=0.75,
    edgecolor="black",
    linewidth=0.25,
    label=f"Strong bridge genes, n = {len(strong_bridge)}"
)

ax.axhline(0, color="black", linewidth=0.7)
ax.axvline(0, color="black", linewidth=0.7)

ax.text(
    0.04, 0.96,
    f"All genes = {len(df)}\nBridge genes = {len(bridge)}\nStrong bridge = {len(strong_bridge)}",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=8.3,
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor="white",
        edgecolor="black",
        linewidth=0.6
    )
)

ax.set_xlabel("Correlation with angiogenesis score")
ax.set_ylabel("Correlation with EMT score")
ax.set_title("Gene–program correlation landscape")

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
fig.savefig(outdir5 / "Fig_05A_gene_program_landscape_FINAL.png", bbox_inches="tight")
fig.savefig(outdir5 / "Fig_05A_gene_program_landscape_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir5 / "Fig_05A_gene_program_landscape_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# FIGURE 5B: signed correlations for top global bridge genes
# ============================================================
top15_plot = top15.sort_values("Mean_abs_r", ascending=True)
y = np.arange(len(top15_plot))
height = 0.36

fig, ax = plt.subplots(figsize=(6.5, 5.2))

ax.barh(
    y - height/2,
    top15_plot["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax.barh(
    y + height/2,
    top15_plot["EMT_r"],
    height=height,
    label="EMT"
)

ax.axvline(0, color="black", linewidth=0.8)

ax.set_yticks(y)
ax.set_yticklabels(top15_plot["Gene"])

ax.set_xlabel("Spearman correlation")
ax.set_ylabel("")
ax.set_title("Top Angio–EMT bridge genes")

ax.set_xlim(0.65, 0.96)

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
fig.savefig(outdir5 / "Fig_05B_top_bridge_genes_FINAL.png", bbox_inches="tight")
fig.savefig(outdir5 / "Fig_05B_top_bridge_genes_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir5 / "Fig_05B_top_bridge_genes_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Combined Figure 5
# ============================================================
fig = plt.figure(figsize=(12.8, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.38)

# Panel A combined
ax1 = fig.add_subplot(gs[0, 0])

ax1.scatter(
    df["Angio_r"],
    df["EMT_r"],
    s=7,
    alpha=0.16,
    linewidth=0,
    label=f"All genes, n = {len(df)}"
)

ax1.scatter(
    strong_bridge["Angio_r"],
    strong_bridge["EMT_r"],
    s=16,
    alpha=0.75,
    edgecolor="black",
    linewidth=0.25,
    label=f"Strong bridge genes, n = {len(strong_bridge)}"
)

ax1.axhline(0, color="black", linewidth=0.7)
ax1.axvline(0, color="black", linewidth=0.7)

ax1.text(
    0.04, 0.96,
    f"All genes = {len(df)}\nBridge genes = {len(bridge)}\nStrong bridge = {len(strong_bridge)}",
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
ax1.set_title("Gene–program correlation landscape")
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
    top15_plot["Angio_r"],
    height=height,
    label="Angiogenesis"
)

ax2.barh(
    y + height/2,
    top15_plot["EMT_r"],
    height=height,
    label="EMT"
)

ax2.axvline(0, color="black", linewidth=0.8)
ax2.set_yticks(y)
ax2.set_yticklabels(top15_plot["Gene"])
ax2.set_xlabel("Spearman correlation")
ax2.set_ylabel("")
ax2.set_title("Top Angio–EMT bridge genes")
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

fig.savefig(outdir5 / "Fig_05_combined_FINAL.png", bbox_inches="tight")
fig.savefig(outdir5 / "Fig_05_combined_FINAL.pdf", bbox_inches="tight")
fig.savefig(outdir5 / "Fig_05_combined_FINAL.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Save tables
# ============================================================
bridge.sort_values("Mean_abs_r", ascending=False).to_csv(
    outdir5 / "Fig_05_bridge_genes_global_table.csv",
    index=False
)

strong_bridge.sort_values("Mean_abs_r", ascending=False).to_csv(
    outdir5 / "Fig_05_strong_bridge_genes_table.csv",
    index=False
)

top15.sort_values("Mean_abs_r", ascending=False).to_csv(
    outdir5 / "Fig_05_top15_bridge_genes_table.csv",
    index=False
)

print("\nSaved Figure 4 FINAL in:", outdir4)
print("Use:", outdir4 / "Fig_04A_angio_emt_coupling_FINAL.png")

print("\nSaved Figure 5 FINAL in:", outdir5)
print("Use:", outdir5 / "Fig_05_combined_FINAL.png")
