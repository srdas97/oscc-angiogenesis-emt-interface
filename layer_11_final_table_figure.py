#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Rectangle, FancyBboxPatch

# ============================================================
# Input / output
# ============================================================

IN = Path("results/step_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT")
OUT = Path("results/final_figures/layer_11_FINAL_TABLE")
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
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

COL = {
    "bridge": "#2B2B2B",
    "mirna": "#7E57C2",
    "pathway": "#59A14F",
    "network": "#2C7FB8",
    "cnv": "#F28E2B",
    "tier": "#D62728",
    "light": "#F5F5F5",
    "mid": "#D9D9D9",
    "text": "#222222",
    "white": "#FFFFFF"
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

def find_test(name):
    hit = enrich[enrich["Test"].astype(str).str.contains(name, case=False, regex=False)]
    if len(hit) == 0:
        return np.nan, np.nan
    return hit.iloc[0]["Odds_ratio"], hit.iloc[0]["FDR"]

def draw_scale_bar(ax, x, y, w, h, value, color, label=None):
    value = float(value)
    value = max(0, min(1, value))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#ECECEC", edgecolor="none"))
    ax.add_patch(Rectangle((x, y), w * value, h, facecolor=color, edgecolor="none"))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#B0B0B0", linewidth=0.4))
    if label is not None:
        ax.text(x + w + 0.015, y + h/2, label, va="center", ha="left", fontsize=8)

def draw_check(ax, x, y, present, color):
    if present:
        ax.scatter(x, y, s=115, marker="o", color=color, edgecolor="black", linewidth=0.45, zorder=3)
        ax.text(x, y, "✓", ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=4)
    else:
        ax.scatter(x, y, s=70, marker="o", color="#EFEFEF", edgecolor="#C8C8C8", linewidth=0.45, zorder=3)

# ============================================================
# Tier 1 genes
# ============================================================

tier1 = df[df["Priority_tier"].astype(str).str.contains("Tier 1", case=False, na=False)].copy()

if tier1.empty:
    raise SystemExit("No Tier 1 genes found.")

tier1 = tier1.sort_values("Final_priority_score", ascending=False).reset_index(drop=True)

# Useful stats
obs = perm["Observed_top_mean_ultra_strict_orthogonal_count"].iloc[0]
null = perm["Null_mean"].iloc[0]
emp = perm["Empirical_pvalue"].iloc[0]

or_tier, fdr_tier = find_test("Ultra-strict Tier 1")
or_mirna, fdr_mirna = find_test("Ultra-strict negative miRNA")
or_context, fdr_context = find_test("Ultra-strict + full context")

# ============================================================
# Canvas
# ============================================================

fig, ax = plt.subplots(figsize=(13.5, 7.2))
ax.set_axis_off()

# Title
ax.text(
    0.02, 0.96,
    "Ultra-strict orthogonal prioritization nominates a focused Angio–EMT bridge target set",
    ha="left", va="top", fontsize=15, fontweight="bold"
)

ax.text(
    0.02, 0.915,
    "Tier 1 genes require strong bridge-program association, strong negative miRNA regulatory support, pathway coherence, and network centrality.",
    ha="left", va="top", fontsize=10
)

# ============================================================
# Main table coordinates
# ============================================================

x0 = 0.02
y0 = 0.82
row_h = 0.055

cols = {
    "rank": 0.02,
    "gene": 0.07,
    "class": 0.17,
    "score": 0.34,
    "bridge": 0.46,
    "mirna": 0.57,
    "path": 0.68,
    "net": 0.77,
    "cnv": 0.85,
    "edges": 0.92
}

# Header background
ax.add_patch(Rectangle((0.015, y0 + 0.012), 0.96, 0.04, facecolor="#F0F0F0", edgecolor="none"))

headers = [
    ("Rank", cols["rank"]),
    ("Gene", cols["gene"]),
    ("Functional class", cols["class"]),
    ("Final score", cols["score"]),
    ("Bridge", cols["bridge"]),
    ("Neg. miRNA", cols["mirna"]),
    ("Pathway", cols["path"]),
    ("Network", cols["net"]),
    ("CNV", cols["cnv"]),
    ("miRNA edges", cols["edges"])
]

for h, x in headers:
    ax.text(x, y0 + 0.033, h, ha="left", va="center", fontsize=8.8, fontweight="bold")

# Rows
for i, row in tier1.iterrows():
    y = y0 - (i + 1) * row_h

    # Alternating row background
    if i % 2 == 0:
        ax.add_patch(Rectangle((0.015, y - 0.018), 0.96, row_h * 0.82, facecolor="#FAFAFA", edgecolor="none"))

    # Rank
    ax.text(cols["rank"], y, str(i + 1), ha="left", va="center", fontsize=9)

    # Gene
    ax.text(cols["gene"], y, row["Gene"], ha="left", va="center", fontsize=10, fontweight="bold")

    # Functional class colored badge
    cat = row["Functional_category"]
    cat_color = CAT_COLORS.get(cat, "#999999")
    badge = FancyBboxPatch(
        (cols["class"], y - 0.014),
        0.145,
        0.028,
        boxstyle="round,pad=0.004,rounding_size=0.006",
        facecolor=cat_color,
        edgecolor="none",
        alpha=0.90
    )
    ax.add_patch(badge)

    cat_label = cat.replace("Adhesion/basement membrane", "Adhesion/BM")
    ax.text(cols["class"] + 0.006, y, cat_label, ha="left", va="center", fontsize=7.5, color="white")

    # Final score bar
    draw_scale_bar(
        ax,
        cols["score"],
        y - 0.010,
        0.085,
        0.020,
        row["Final_priority_score"],
        COL["tier"],
        f"{row['Final_priority_score']:.2f}"
    )

    # Evidence bars/checks
    draw_scale_bar(ax, cols["bridge"], y - 0.010, 0.075, 0.020, row["Bridge_score"], COL["bridge"])
    draw_scale_bar(ax, cols["mirna"], y - 0.010, 0.075, 0.020, row["miRNA_score"], COL["mirna"])

    draw_check(ax, cols["path"] + 0.026, y, row["Pathway_evidence"] == 1, COL["pathway"])
    draw_check(ax, cols["net"] + 0.026, y, row["Network_evidence"] == 1, COL["network"])
    draw_check(ax, cols["cnv"] + 0.026, y, row["CNV_evidence"] == 1, COL["cnv"])

    # miRNA edges
    ax.text(
        cols["edges"],
        y,
        f"{int(row['miRNA_ultra_negative_edge_count'])} edges; ρ={row['miRNA_strongest_negative_r']:.2f}",
        ha="left",
        va="center",
        fontsize=8
    )

# Table border lines
ax.plot([0.015, 0.975], [y0 + 0.012, y0 + 0.012], color="#BBBBBB", lw=0.8)
ax.plot([0.015, 0.975], [y0 - len(tier1) * row_h - 0.035, y0 - len(tier1) * row_h - 0.035], color="#BBBBBB", lw=0.8)

# ============================================================
# Statistical strip
# ============================================================

strip_y = 0.16
ax.text(
    0.02,
    strip_y + 0.10,
    "Statistical support",
    ha="left",
    va="center",
    fontsize=12,
    fontweight="bold"
)

stat_boxes = [
    ("Tier 1 enrichment", f"FDR = {ptxt(fdr_tier)}", COL["tier"]),
    ("Strong negative miRNA", f"FDR = {ptxt(fdr_mirna)}", COL["mirna"]),
    ("miRNA + pathway + network", f"FDR = {ptxt(fdr_context)}", COL["network"]),
    ("Permutation test", f"obs = {obs:.2f}, null = {null:.2f}, p = {ptxt(emp)}", COL["bridge"])
]

sx = 0.02
for title, value, color in stat_boxes:
    box = FancyBboxPatch(
        (sx, strip_y),
        0.22,
        0.075,
        boxstyle="round,pad=0.01,rounding_size=0.012",
        facecolor=color,
        edgecolor="none",
        alpha=0.90
    )
    ax.add_patch(box)
    ax.text(sx + 0.012, strip_y + 0.047, title, ha="left", va="center", fontsize=8.5, color="white", fontweight="bold")
    ax.text(sx + 0.012, strip_y + 0.023, value, ha="left", va="center", fontsize=8.3, color="white")
    sx += 0.235

# ============================================================
# Figure note
# ============================================================

ax.text(
    0.02,
    0.055,
    "CNV is shown as an optional bonus layer; the Tier 1 set is primarily supported by bridge strength, negative miRNA regulation, pathway context, and network centrality.",
    ha="left",
    va="center",
    fontsize=8.5,
    color="#444444"
)

# Save
fig.savefig(OUT / "Fig_11_FINAL_TABLE_ultra_strict_targets.png", bbox_inches="tight")
fig.savefig(OUT / "Fig_11_FINAL_TABLE_ultra_strict_targets.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig_11_FINAL_TABLE_ultra_strict_targets.svg", bbox_inches="tight")
plt.close(fig)

tier1.to_csv(OUT / "Fig_11_FINAL_TABLE_Tier1_targets.csv", index=False)

print("DONE: final table-style Layer 11 figure")
print("Main figure:")
print(OUT / "Fig_11_FINAL_TABLE_ultra_strict_targets.png")
print("\nTier 1 genes:")
print(tier1[[
    "Gene",
    "Final_priority_score",
    "Functional_category",
    "Bridge_score",
    "miRNA_score",
    "Pathway_evidence",
    "Network_evidence",
    "CNV_evidence",
    "miRNA_ultra_negative_edge_count",
    "miRNA_strongest_negative_r"
]].to_string(index=False))
