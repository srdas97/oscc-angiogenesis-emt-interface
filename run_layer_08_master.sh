#!/bin/bash
#SBATCH --job-name=layer_08_mirna
#SBATCH --output=logs/layer_08_master_%j.out
#SBATCH --error=logs/layer_08_master_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

set -euo pipefail

cd /blue/rcstudents/sr.das/oscc_project

mkdir -p logs
mkdir -p results/step_8_mirna
mkdir -p results/final_figures/layer_08_best

module load python/3.12 || true

echo "============================================================"
echo "Layer 8 miRNA master pipeline started"
echo "Date: $(date)"
echo "Project: $(pwd)"
echo "Python: $(which python)"
python --version
echo "============================================================"

echo ""
echo "Step 1: Run Layer 8 miRNA network"
echo "------------------------------------------------------------"

python src/layer_08_mirna_network.py 2>&1 | tee logs/layer_08.log

echo ""
echo "Layer 8 raw outputs:"
ls -lh results/step_8_mirna

echo ""
echo "Step 2: Fix FDR values"
echo "------------------------------------------------------------"

python - << 'PY'
import pandas as pd
from statsmodels.stats.multitest import multipletests
from pathlib import Path

indir = Path("results/step_8_mirna")

bridge_file = indir / "mirna_bridge_correlations.csv"
program_file = indir / "mirna_program_correlations.csv"

bridge = pd.read_csv(bridge_file)
program = pd.read_csv(program_file)

print("Raw bridge shape:", bridge.shape)
print("Raw program shape:", program.shape)

# Fix bridge FDR
bridge["FDR"] = pd.NA
mask = bridge["pvalue"].notna()

if mask.sum() > 0:
    bridge.loc[mask, "FDR"] = multipletests(
        bridge.loc[mask, "pvalue"],
        method="fdr_bh"
    )[1]

bridge.to_csv(indir / "mirna_bridge_correlations_FDR_fixed.csv", index=False)

# Fix program FDR
program["Angio_FDR"] = pd.NA
program["EMT_FDR"] = pd.NA

mask_a = program["Angio_p"].notna()
mask_e = program["EMT_p"].notna()

if mask_a.sum() > 0:
    program.loc[mask_a, "Angio_FDR"] = multipletests(
        program.loc[mask_a, "Angio_p"],
        method="fdr_bh"
    )[1]

if mask_e.sum() > 0:
    program.loc[mask_e, "EMT_FDR"] = multipletests(
        program.loc[mask_e, "EMT_p"],
        method="fdr_bh"
    )[1]

program.to_csv(indir / "mirna_program_correlations_FDR_fixed.csv", index=False)

print("Saved:", indir / "mirna_bridge_correlations_FDR_fixed.csv")
print("Saved:", indir / "mirna_program_correlations_FDR_fixed.csv")
print("Program miRNAs with Angio_r:", program["Angio_r"].notna().sum())
print("Program miRNAs with EMT_r:", program["EMT_r"].notna().sum())
print("Bridge rows with Spearman_r:", bridge["Spearman_r"].notna().sum())
print("Bridge rows with FDR:", bridge["FDR"].notna().sum())
print("Bridge edges with FDR < 0.05:", (bridge["FDR"].dropna() < 0.05).sum())
PY

echo ""
echo "Step 3: Add miRNA names if mapping exists"
echo "------------------------------------------------------------"

if [ -f annotation/mirbase/mimat_to_mirna_name_hsa.csv ]; then
    echo "Found miRNA mapping file."
    python - << 'PY'
import pandas as pd
from pathlib import Path

indir = Path("results/step_8_mirna")
mapping = pd.read_csv("annotation/mirbase/mimat_to_mirna_name_hsa.csv")

program = pd.read_csv(indir / "mirna_program_correlations_FDR_fixed.csv")
bridge = pd.read_csv(indir / "mirna_bridge_correlations_FDR_fixed.csv")

program_named = program.merge(mapping, on="miRNA", how="left")
bridge_named = bridge.merge(mapping, on="miRNA", how="left")

program_cols = ["miRNA", "miRNA_name"] + [
    c for c in program_named.columns if c not in ["miRNA", "miRNA_name"]
]
bridge_cols = ["miRNA", "miRNA_name"] + [
    c for c in bridge_named.columns if c not in ["miRNA", "miRNA_name"]
]

program_named = program_named[program_cols]
bridge_named = bridge_named[bridge_cols]

program_named.to_csv(indir / "mirna_program_correlations_FDR_fixed_named.csv", index=False)
bridge_named.to_csv(indir / "mirna_bridge_correlations_FDR_fixed_named.csv", index=False)

print("Saved named program table:", indir / "mirna_program_correlations_FDR_fixed_named.csv")
print("Saved named bridge table:", indir / "mirna_bridge_correlations_FDR_fixed_named.csv")
print("Mapped miRNAs in program table:", program_named["miRNA_name"].notna().sum())
print("Mapped miRNAs in bridge table:", bridge_named["miRNA_name"].notna().sum())
PY
else
    echo "No miRNA mapping file found."
    echo "Using MIMAT IDs in figures."
fi

echo ""
echo "Step 4: Generate BEST Layer 8 figures"
echo "------------------------------------------------------------"

cat > src/figure_layer_08_mirna_BEST.py << 'PY'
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
PY

python src/figure_layer_08_mirna_BEST.py 2>&1 | tee logs/figure_layer_08_best.log

echo ""
echo "Final Layer 8 figure files:"
ls -lh results/final_figures/layer_08_best

echo ""
echo "Layer 8 master pipeline complete."
echo "Date: $(date)"
