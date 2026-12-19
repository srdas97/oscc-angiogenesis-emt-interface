#!/usr/bin/env python3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

# ============================================================
# Input / output
# ============================================================

IN = Path("results/step_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT")
OUT = Path("results/final_figures/layer_11_MINIMAL_FINAL")
OUT.mkdir(parents=True, exist_ok=True)

RANK_FILE = IN / "layer11_ULTRA_STRICT_orthogonal_multiomics_ranking.csv"
ENRICH_FILE = IN / "ULTRA_STRICT_orthogonal_evidence_enrichment_tests.csv"
PERM_FILE = IN / "ULTRA_STRICT_orthogonal_count_permutation_summary.csv"

df = pd.read_csv(RANK_FILE)
enrich = pd.read_csv(ENRICH_FILE)
perm = pd.read_csv(PERM_FILE)

# ============================================================
# Style
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

COL = {
    "bridge": "#2B2B2B",
    "mirna": "#7E57C2",
    "pathway": "#59A14F",
    "network": "#2C7FB8",
    "cnv": "#F28E2B",
    "red": "#D62728",
    "gray": "#BDBDBD",
    "light": "#F3F3F3",
    "text": "#222222"
}

CAT_COLORS = {
    "ECM/collagen": "#4E79A7",
    "Receptor/signaling": "#E15759",
    "Adhesion/basement membrane": "#59A14F",
    "Matrix remodeling": "#F28E2B",
    "Other": "#9C755F"
}

def ptxt(p):
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}"

def get_fdr(test_contains):
    hit = enrich[enrich["Test"].astype(str).str.contains(test_contains, case=False, regex=False)]
    if len(hit) == 0:
        return np.nan
    return hit.iloc[0]["FDR"]

# ============================================================
# Select Tier 1 genes
# ============================================================

tier1 = df[df["Priority_tier"].astype(str).str.contains("Tier 1", case=False, na=False)].copy()

if tier1.empty:
    raise SystemExit("No Tier 1 targets found.")

tier1 = tier1.sort_values("Final_priority_score", ascending=True).reset_index(drop=True)

# Evidence values for matrix
evidence_cols = [
    ("Bridge", "Bridge_score", COL["bridge"]),
    ("miRNA repression", "miRNA_score", COL["mirna"]),
    ("Pathway", "Pathway_score", COL["pathway"]),
    ("Network", "Network_score", COL["network"])
]

# Statistics
obs = perm["Observed_top_mean_ultra_strict_orthogonal_count"].iloc[0]
null = perm["Null_mean"].iloc[0]
emp = perm["Empirical_pvalue"].iloc[0]

fdr_tier = get_fdr("Ultra-strict Tier 1")
fdr_mirna = get_fdr("Ultra-strict negative miRNA")
fdr_context = get_fdr("Ultra-strict + full context")

# ============================================================
# Figure
# ============================================================

fig = plt.figure(figsize=(11.5, 6.2))
gs = fig.add_gridspec(
    2, 2,
    height_ratios=[5.0, 0.9],
    width_ratios=[1.25, 1.0],
    wspace=0.28,
    hspace=0.30
)

# ============================================================
# A. Final Tier 1 target ranking
# ============================================================

ax1 = fig.add_subplot(gs[0, 0])

y = np.arange(len(tier1))

bar_colors = [
    CAT_COLORS.get(x, "#999999")
    for x in tier1["Functional_category"]
]

ax1.barh(
    y,
    tier1["Final_priority_score"],
    color=bar_colors,
    edgecolor="black",
    linewidth=0.4,
    height=0.68
)

for i, (_, row) in enumerate(tier1.iterrows()):
    ax1.text(
        row["Final_priority_score"] + 0.008,
        i,
        f"{row['Final_priority_score']:.2f}",
        va="center",
        ha="left",
        fontsize=8
    )

ax1.set_yticks(y)
ax1.set_yticklabels(tier1["Gene"], fontweight="bold")

ax1.set_xlabel("Final ultra-strict priority score")
ax1.set_title("Focused Tier 1 Angio–EMT bridge targets")

ax1.set_xlim(0, max(tier1["Final_priority_score"]) * 1.18)

ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Functional class legend
handles = []
for cat, color in CAT_COLORS.items():
    if cat in set(tier1["Functional_category"]):
        handles.append(Line2D([0], [0], marker="s", linestyle="None",
                              markersize=7, markerfacecolor=color,
                              markeredgecolor="black", markeredgewidth=0.3,
                              label=cat.replace("Adhesion/basement membrane", "Adhesion/BM")))

ax1.legend(
    handles=handles,
    frameon=False,
    loc="lower right",
    fontsize=7.5
)

ax1.text(-0.16, 1.04, "A", transform=ax1.transAxes,
         fontsize=15, fontweight="bold", va="top")

# ============================================================
# B. Evidence strength matrix
# ============================================================

ax2 = fig.add_subplot(gs[0, 1])

for yi, (_, row) in enumerate(tier1.iterrows()):
    for xi, (label, col, color) in enumerate(evidence_cols):
        val = float(row[col])
        size = 70 + 260 * val

        ax2.scatter(
            xi,
            yi,
            s=size,
            color=color,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.4
        )

# Use hollow gray dots for CNV as a small side note only
cnv_x = len(evidence_cols)
for yi, (_, row) in enumerate(tier1.iterrows()):
    if int(row["CNV_evidence"]) == 1:
        ax2.scatter(cnv_x, yi, s=90, color=COL["cnv"], edgecolor="black", linewidth=0.4)
    else:
        ax2.scatter(cnv_x, yi, s=50, color="#EFEFEF", edgecolor="#C7C7C7", linewidth=0.4)

ax2.set_yticks(y)
ax2.set_yticklabels([])

ax2.set_xticks(np.arange(len(evidence_cols) + 1))
ax2.set_xticklabels(
    [x[0] for x in evidence_cols] + ["CNV"],
    rotation=30,
    ha="right"
)

ax2.set_xlim(-0.6, len(evidence_cols) + 0.6)
ax2.set_ylim(-0.8, len(tier1) - 0.2)

ax2.set_title("Evidence profile")

for x in range(len(evidence_cols) + 1):
    ax2.axvline(x, color="#F0F0F0", linewidth=0.8, zorder=0)

ax2.text(
    0.0,
    -0.16,
    "Dot size = scaled evidence strength; CNV is optional and absent for Tier 1 genes.",
    transform=ax2.transAxes,
    ha="left",
    va="top",
    fontsize=7.8
)

ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.spines["left"].set_visible(False)

ax2.text(-0.16, 1.04, "B", transform=ax2.transAxes,
         fontsize=15, fontweight="bold", va="top")

# ============================================================
# C. Statistical support strip
# ============================================================

ax3 = fig.add_subplot(gs[1, :])
ax3.set_axis_off()

stats = [
    ("Tier 1 enrichment", f"FDR = {ptxt(fdr_tier)}", COL["red"]),
    ("Strong negative miRNA", f"FDR = {ptxt(fdr_mirna)}", COL["mirna"]),
    ("miRNA + pathway + network", f"FDR = {ptxt(fdr_context)}", COL["network"]),
    ("Permutation", f"observed = {obs:.2f}; null = {null:.2f}; p = {ptxt(emp)}", COL["bridge"]),
]

x0 = 0.02
w = 0.235
gap = 0.012

for i, (title, value, color) in enumerate(stats):
    x = x0 + i * (w + gap)

    ax3.add_patch(
        plt.Rectangle(
            (x, 0.22),
            w,
            0.56,
            transform=ax3.transAxes,
            facecolor=color,
            edgecolor="none",
            alpha=0.92
        )
    )

    ax3.text(
        x + 0.015,
        0.60,
        title,
        transform=ax3.transAxes,
        ha="left",
        va="center",
        color="white",
        fontsize=8.5,
        fontweight="bold"
    )

    ax3.text(
        x + 0.015,
        0.38,
        value,
        transform=ax3.transAxes,
        ha="left",
        va="center",
        color="white",
        fontsize=8.3
    )

ax3.text(-0.005, 0.92, "C", transform=ax3.transAxes,
         fontsize=15, fontweight="bold", va="top")

# ============================================================
# Overall title
# ============================================================

fig.suptitle(
    "Ultra-strict orthogonal prioritization identifies 10 Angio–EMT bridge targets",
    y=0.995,
    fontsize=14,
    fontweight="bold"
)

fig.text(
    0.5,
    0.955,
    "Tier 1 targets combine bridge strength, strong negative miRNA regulatory support, pathway context, and network centrality.",
    ha="center",
    va="center",
    fontsize=9.5
)

# ============================================================
# Save
# ============================================================

fig.savefig(OUT / "Fig_11_MINIMAL_FINAL_ultra_strict_targets.png", bbox_inches="tight")
fig.savefig(OUT / "Fig_11_MINIMAL_FINAL_ultra_strict_targets.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig_11_MINIMAL_FINAL_ultra_strict_targets.svg", bbox_inches="tight")
plt.close(fig)

tier1.to_csv(OUT / "Fig_11_MINIMAL_FINAL_Tier1_targets.csv", index=False)

print("DONE: minimal final Layer 11 figure")
print("Main figure:")
print(OUT / "Fig_11_MINIMAL_FINAL_ultra_strict_targets.png")
print("\nTier 1 targets:")
print(tier1[[
    "Gene",
    "Final_priority_score",
    "Functional_category",
    "Bridge_score",
    "miRNA_score",
    "Pathway_score",
    "Network_score",
    "CNV_evidence",
    "miRNA_ultra_negative_edge_count",
    "miRNA_strongest_negative_r"
]].sort_values("Final_priority_score", ascending=False).to_string(index=False))
