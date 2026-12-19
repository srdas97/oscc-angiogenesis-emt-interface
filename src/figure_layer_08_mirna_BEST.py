import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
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

indir = Path("results/step_8_mirna")
outdir = Path("results/final_figures/layer_08_best")
outdir.mkdir(parents=True, exist_ok=True)

named_program = indir / "mirna_program_correlations_FDR_fixed_named.csv"
named_bridge = indir / "mirna_bridge_correlations_FDR_fixed_named.csv"

if named_program.exists() and named_bridge.exists():
    program_file = named_program
    bridge_file = named_bridge
    use_names = True
else:
    program_file = indir / "mirna_program_correlations_FDR_fixed.csv"
    bridge_file = indir / "mirna_bridge_correlations_FDR_fixed.csv"
    use_names = False

program = pd.read_csv(program_file)
bridge = pd.read_csv(bridge_file)

p = program.dropna(subset=["Angio_r", "EMT_r"]).copy()
p["Mean_abs_r"] = p[["Angio_r", "EMT_r"]].abs().mean(axis=1)
p["Same_direction"] = np.sign(p["Angio_r"]) == np.sign(p["EMT_r"])

if use_names and "miRNA_name" in p.columns:
    p["label"] = p["miRNA_name"].fillna(p["miRNA"])
else:
    p["label"] = p["miRNA"]

b = bridge.dropna(subset=["Spearman_r", "FDR"]).copy()
b["abs_r"] = b["Spearman_r"].abs()

if use_names and "miRNA_name" in b.columns:
    b["label"] = b["miRNA_name"].fillna(b["miRNA"])
else:
    b["label"] = b["miRNA"]

sig_edges = b[b["FDR"] < 0.05].copy()

print("Using miRNA names:", use_names)
print("Program-associated miRNAs:", len(p))
print("Significant miRNA-bridge gene edges:", len(sig_edges))

# ============================================================
# Fig 08A
# ============================================================

rho, pval = spearmanr(p["Angio_r"], p["EMT_r"])

fig, ax = plt.subplots(figsize=(5.2, 4.6))

same = p[p["Same_direction"] == True]
opp = p[p["Same_direction"] == False]

ax.scatter(
    opp["Angio_r"],
    opp["EMT_r"],
    s=28,
    alpha=0.55,
    linewidth=0,
    label=f"Opposite direction, n = {len(opp)}"
)

ax.scatter(
    same["Angio_r"],
    same["EMT_r"],
    s=32,
    alpha=0.75,
    edgecolor="black",
    linewidth=0.25,
    label=f"Same direction, n = {len(same)}"
)

ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Correlation with angiogenesis score")
ax.set_ylabel("Correlation with EMT score")
ax.set_title("miRNA–program correlation landscape")

ax.text(
    0.04, 0.96,
    f"Spearman ρ = {rho:.2f}\np = {pval:.1e}\nmiRNAs = {len(p)}",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.6)
)

ax.legend(frameon=False, loc="lower right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.05, "A", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_08A_mirna_program_landscape_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_08A_mirna_program_landscape_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_08A_mirna_program_landscape_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Fig 08B
# ============================================================

top_program = p.sort_values("Mean_abs_r", ascending=False).head(18).copy()
top_program = top_program.sort_values("Mean_abs_r", ascending=True)

y = np.arange(len(top_program))
height = 0.38

fig, ax = plt.subplots(figsize=(6.0, 5.8))

ax.barh(y - height/2, top_program["Angio_r"], height=height, label="Angiogenesis")
ax.barh(y + height/2, top_program["EMT_r"], height=height, label="EMT")

ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels(top_program["label"])

ax.set_xlabel("Spearman correlation")
ax.set_ylabel("")
ax.set_title("Top miRNAs associated with both programs")
ax.legend(frameon=False, loc="lower right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.03, "B", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_08B_top_mirnas_signed_program_correlations_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_08B_top_mirnas_signed_program_correlations_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_08B_top_mirnas_signed_program_correlations_BEST.svg", bbox_inches="tight")
plt.close(fig)

top_program.sort_values("Mean_abs_r", ascending=False).to_csv(
    outdir / "Fig_08B_top_mirnas_signed_program_correlations_table.csv",
    index=False
)

# ============================================================
# Fig 08C
# ============================================================

if len(sig_edges) > 0:
    edge_source = sig_edges.copy()
else:
    edge_source = b.copy()

top_mirnas = (
    p.sort_values("Mean_abs_r", ascending=False)
    .head(10)["miRNA"]
    .tolist()
)

candidate_edges = edge_source[edge_source["miRNA"].isin(top_mirnas)].copy()

if candidate_edges.empty or candidate_edges["Gene"].nunique() < 5:
    top_mirnas = (
        edge_source.groupby("miRNA")["abs_r"]
        .max()
        .sort_values(ascending=False)
        .head(10)
        .index
        .tolist()
    )
    candidate_edges = edge_source[edge_source["miRNA"].isin(top_mirnas)].copy()

top_genes = (
    candidate_edges.groupby("Gene")["abs_r"]
    .max()
    .sort_values(ascending=False)
    .head(14)
    .index
    .tolist()
)

heat = candidate_edges[
    candidate_edges["miRNA"].isin(top_mirnas) &
    candidate_edges["Gene"].isin(top_genes)
].copy()

heat = heat.sort_values("abs_r", ascending=False).drop_duplicates(["miRNA", "Gene"])

label_lookup = (
    p.drop_duplicates("miRNA")
    .set_index("miRNA")["label"]
    .to_dict()
)

heat["miRNA_label"] = heat["miRNA"].map(label_lookup).fillna(heat["label"])

mirna_order = top_mirnas[::-1]
mirna_label_order = [label_lookup.get(m, m) for m in mirna_order]
gene_order = top_genes

x_map = {g: i for i, g in enumerate(gene_order)}
y_map = {m: i for i, m in enumerate(mirna_order)}

heat["x"] = heat["Gene"].map(x_map)
heat["y"] = heat["miRNA"].map(y_map)

fig, ax = plt.subplots(figsize=(8.2, 5.0))

max_abs = heat["abs_r"].max()

sc = ax.scatter(
    heat["x"],
    heat["y"],
    s=600 * heat["abs_r"],
    c=heat["Spearman_r"],
    cmap="coolwarm",
    vmin=-max_abs,
    vmax=max_abs,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.35
)

ax.set_xticks(range(len(gene_order)))
ax.set_xticklabels(gene_order, rotation=45, ha="right")

ax.set_yticks(range(len(mirna_order)))
ax.set_yticklabels(mirna_label_order)

ax.set_xlabel("Bridge genes")
ax.set_ylabel("miRNAs")
ax.set_title("Top miRNA–bridge gene associations")

ax.set_xlim(-0.6, len(gene_order) - 0.4)
ax.set_ylim(-0.6, len(mirna_order) - 0.4)
ax.grid(True, linewidth=0.4, alpha=0.35)
ax.set_axisbelow(True)

cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
cbar.set_label("Spearman correlation")

for size_r in [0.3, 0.5, 0.7]:
    ax.scatter([], [], s=600 * size_r, c="gray", alpha=0.5,
               edgecolor="black", linewidth=0.3, label=f"|ρ| = {size_r}")

ax.legend(
    title="Association strength",
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(1.05, 1.0)
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.10, 1.05, "C", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_08C_mirna_bridge_gene_bubble_heatmap_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_08C_mirna_bridge_gene_bubble_heatmap_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_08C_mirna_bridge_gene_bubble_heatmap_BEST.svg", bbox_inches="tight")
plt.close(fig)

heat.sort_values("abs_r", ascending=False).to_csv(
    outdir / "Fig_08C_mirna_bridge_gene_bubble_heatmap_table.csv",
    index=False
)

# ============================================================
# Combined figure
# ============================================================

fig = plt.figure(figsize=(13.5, 10.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1], hspace=0.38, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(opp["Angio_r"], opp["EMT_r"], s=24, alpha=0.50, linewidth=0, label=f"Opposite direction, n = {len(opp)}")
ax1.scatter(same["Angio_r"], same["EMT_r"], s=28, alpha=0.75, edgecolor="black", linewidth=0.25, label=f"Same direction, n = {len(same)}")
ax1.axhline(0, color="black", linewidth=0.8)
ax1.axvline(0, color="black", linewidth=0.8)
ax1.set_xlabel("Correlation with angiogenesis score")
ax1.set_ylabel("Correlation with EMT score")
ax1.set_title("miRNA–program correlation landscape")
ax1.text(0.04, 0.96, f"Spearman ρ = {rho:.2f}\np = {pval:.1e}\nmiRNAs = {len(p)}",
         transform=ax1.transAxes, ha="left", va="top", fontsize=8,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.6))
ax1.legend(frameon=False, loc="lower right")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.text(-0.16, 1.05, "A", transform=ax1.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")

ax2 = fig.add_subplot(gs[0, 1])
ax2.barh(y - height/2, top_program["Angio_r"], height=height, label="Angiogenesis")
ax2.barh(y + height/2, top_program["EMT_r"], height=height, label="EMT")
ax2.axvline(0, color="black", linewidth=0.8)
ax2.set_yticks(y)
ax2.set_yticklabels(top_program["label"])
ax2.set_xlabel("Spearman correlation")
ax2.set_ylabel("")
ax2.set_title("Top miRNAs associated with both programs")
ax2.legend(frameon=False, loc="lower right")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.text(-0.16, 1.05, "B", transform=ax2.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")

ax3 = fig.add_subplot(gs[1, :])

sc = ax3.scatter(
    heat["x"],
    heat["y"],
    s=520 * heat["abs_r"],
    c=heat["Spearman_r"],
    cmap="coolwarm",
    vmin=-max_abs,
    vmax=max_abs,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.35
)

ax3.set_xticks(range(len(gene_order)))
ax3.set_xticklabels(gene_order, rotation=45, ha="right")
ax3.set_yticks(range(len(mirna_order)))
ax3.set_yticklabels(mirna_label_order)
ax3.set_xlabel("Bridge genes")
ax3.set_ylabel("miRNAs")
ax3.set_title("Top miRNA–bridge gene associations")
ax3.set_xlim(-0.6, len(gene_order) - 0.4)
ax3.set_ylim(-0.6, len(mirna_order) - 0.4)
ax3.grid(True, linewidth=0.4, alpha=0.35)
ax3.set_axisbelow(True)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.text(-0.06, 1.05, "C", transform=ax3.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")

cbar = plt.colorbar(sc, ax=ax3, fraction=0.022, pad=0.015)
cbar.set_label("Spearman correlation")

fig.savefig(outdir / "Fig_08_combined_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_08_combined_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_08_combined_BEST.svg", bbox_inches="tight")
plt.close(fig)

print("Saved BEST Figure 8 files in:", outdir)
print("Panel A rho:", rho)
print("Panel A p:", pval)
print("Top miRNAs:")
print(top_program.sort_values("Mean_abs_r", ascending=False)[["miRNA", "label", "Angio_r", "EMT_r", "Mean_abs_r"]].to_string(index=False))
