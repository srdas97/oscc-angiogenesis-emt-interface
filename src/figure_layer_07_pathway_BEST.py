import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import textwrap
import re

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
# Input / output
# ============================================================
infile = Path("results/step_6_pathways/pathway_enrichment_results.csv")
outdir = Path("results/final_figures/layer_07_best")
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(infile)

# ============================================================
# Clean pathway table
# ============================================================
df = df.dropna(subset=["Term", "Adjusted P-value", "Combined Score", "Overlap"]).copy()
df = df[df["Adjusted P-value"] > 0].copy()

df["minus_log10_FDR"] = -np.log10(df["Adjusted P-value"].clip(lower=1e-300))

# Parse overlap numerator
def overlap_count(x):
    try:
        return int(str(x).split("/")[0])
    except Exception:
        return np.nan

df["Overlap_count"] = df["Overlap"].apply(overlap_count)

# Clean pathway names
def clean_term(term):
    term = str(term)

    # remove Reactome IDs from visible label
    term = re.sub(r"R-HSA-\d+", "", term)

    # simplify capitalization/long phrases
    replacements = {
        "Epithelial Mesenchymal Transition": "Epithelial–mesenchymal transition",
        "Extracellular Matrix Organization": "Extracellular matrix organization",
        "Collagen Formation": "Collagen formation",
        "Assembly Of Collagen Fibrils And Other Multimeric Structures": "Collagen fibril assembly",
        "Collagen Biosynthesis And Modifying Enzymes": "Collagen biosynthesis/modification",
        "Collagen Chain Trimerization": "Collagen chain trimerization",
        "ECM Proteoglycans": "ECM proteoglycans",
        "Integrin Cell Surface Interactions": "Integrin cell-surface interactions",
        "Degradation Of Extracellular Matrix": "Extracellular matrix degradation",
        "Binding And Uptake Of Ligands By Scavenger Receptors": "Scavenger receptor ligand uptake",
        "Diseases Of Glycosylation": "Glycosylation-related pathways",
        "Diseases Of Metabolism": "Metabolism-related pathways",
        "O-glycosylation Of TSR Domain-Containing Proteins": "TSR-domain O-glycosylation",
        "Defective B3GALTL Causes PpS": "B3GALTL-related glycosylation",
        "UV Response Dn": "UV response downregulated"
    }

    term = term.strip()
    term = re.sub(r"\s+", " ", term)

    for old, new in replacements.items():
        if old.lower() in term.lower():
            return new

    return term

df["Term_clean"] = df["Term"].apply(clean_term)

# Pathway category assignment
def assign_category(term):
    t = str(term).lower()

    if "epithelial" in t or "mesenchymal" in t or "emt" in t:
        return "EMT"
    if "matrix" in t or "ecm" in t or "collagen" in t or "proteoglycan" in t:
        return "ECM/collagen"
    if "integrin" in t or "cell surface" in t:
        return "Cell adhesion"
    if "glycosylation" in t or "b3galtl" in t or "tsr" in t:
        return "Glycosylation"
    if "metabolism" in t:
        return "Metabolism"
    if "uv response" in t:
        return "Stress response"
    if "scavenger" in t:
        return "Receptor/uptake"
    return "Other"

df["Category"] = df["Term_clean"].apply(assign_category)

# Top pathways
top = df.sort_values("Adjusted P-value", ascending=True).head(15).copy()
top["Term_wrapped"] = top["Term_clean"].apply(
    lambda x: "\n".join(textwrap.wrap(str(x), width=36))
)

# Reverse for horizontal bar plot
plot_df = top.sort_values("minus_log10_FDR", ascending=True)

# ============================================================
# Figure 07A: clean top pathway enrichment barplot
# ============================================================
fig, ax = plt.subplots(figsize=(7.2, 6.2))

ax.barh(
    plot_df["Term_wrapped"],
    plot_df["minus_log10_FDR"]
)

ax.set_xlabel("-log10 adjusted p-value")
ax.set_ylabel("")
ax.set_title("Pathway enrichment of strict bridge genes")

# Add overlap counts at bar ends
for i, (_, row) in enumerate(plot_df.iterrows()):
    ax.text(
        row["minus_log10_FDR"] + 0.6,
        i,
        f"{int(row['Overlap_count'])} genes",
        va="center",
        ha="left",
        fontsize=8
    )

ax.set_xlim(0, plot_df["minus_log10_FDR"].max() * 1.18)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.15, 1.03, "A",
    transform=ax.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_07A_top_pathway_enrichment_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_07A_top_pathway_enrichment_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_07A_top_pathway_enrichment_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Figure 07B: pathway category summary
# ============================================================
cat = (
    df[df["Adjusted P-value"] < 0.05]
    .groupby("Category")
    .agg(
        Pathway_count=("Term", "count"),
        Best_FDR=("Adjusted P-value", "min"),
        Max_score=("minus_log10_FDR", "max")
    )
    .reset_index()
)

cat = cat.sort_values("Max_score", ascending=True)

fig, ax = plt.subplots(figsize=(5.8, 4.6))

ax.barh(
    cat["Category"],
    cat["Pathway_count"]
)

ax.set_xlabel("Number of enriched pathways")
ax.set_ylabel("")
ax.set_title("Functional classes among enriched pathways")

# Add best FDR information
for i, (_, row) in enumerate(cat.iterrows()):
    ax.text(
        row["Pathway_count"] + 0.3,
        i,
        f"best FDR={row['Best_FDR']:.1e}",
        va="center",
        ha="left",
        fontsize=8
    )

ax.set_xlim(0, cat["Pathway_count"].max() * 1.55)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.18, 1.05, "B",
    transform=ax.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_07B_pathway_category_summary_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_07B_pathway_category_summary_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_07B_pathway_category_summary_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Combined Figure 7: A + B
# ============================================================
fig = plt.figure(figsize=(13.0, 6.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.35)

# Panel A
ax1 = fig.add_subplot(gs[0, 0])

ax1.barh(
    plot_df["Term_wrapped"],
    plot_df["minus_log10_FDR"]
)

for i, (_, row) in enumerate(plot_df.iterrows()):
    ax1.text(
        row["minus_log10_FDR"] + 0.6,
        i,
        f"{int(row['Overlap_count'])}",
        va="center",
        ha="left",
        fontsize=8
    )

ax1.set_xlim(0, plot_df["minus_log10_FDR"].max() * 1.18)
ax1.set_xlabel("-log10 adjusted p-value")
ax1.set_ylabel("")
ax1.set_title("Pathway enrichment of strict bridge genes")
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

# Panel B
ax2 = fig.add_subplot(gs[0, 1])

ax2.barh(
    cat["Category"],
    cat["Pathway_count"]
)

for i, (_, row) in enumerate(cat.iterrows()):
    ax2.text(
        row["Pathway_count"] + 0.3,
        i,
        f"{int(row['Pathway_count'])}",
        va="center",
        ha="left",
        fontsize=8
    )

ax2.set_xlim(0, cat["Pathway_count"].max() * 1.25)
ax2.set_xlabel("Number of enriched pathways")
ax2.set_ylabel("")
ax2.set_title("Enriched pathway classes")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.text(
    -0.18, 1.05, "B",
    transform=ax2.transAxes,
    fontsize=14,
    fontweight="bold",
    va="top",
    ha="left"
)

fig.savefig(outdir / "Fig_07_combined_BEST.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_07_combined_BEST.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_07_combined_BEST.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Save clean tables
# ============================================================
top[
    [
        "Gene_set",
        "Term",
        "Term_clean",
        "Category",
        "Overlap",
        "Overlap_count",
        "Adjusted P-value",
        "minus_log10_FDR",
        "Odds Ratio",
        "Combined Score",
        "Genes"
    ]
].to_csv(outdir / "Fig_07_top15_pathways_clean_table.csv", index=False)

cat.to_csv(outdir / "Fig_07_pathway_category_summary_table.csv", index=False)

print("Saved BEST Figure 7 files in:", outdir)
print("\nTop pathways:")
print(
    top[
        [
            "Term_clean",
            "Category",
            "Overlap",
            "Adjusted P-value",
            "minus_log10_FDR",
            "Combined Score"
        ]
    ].to_string(index=False)
)

print("\nPathway category summary:")
print(cat.to_string(index=False))
