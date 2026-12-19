import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import textwrap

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
infile = "results/step_6_pathways/pathway_enrichment_results.csv"
outdir = Path("results/final_figures/layer_07")
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(infile)

# Clean and rank
df = df.dropna(subset=["Term", "Adjusted P-value", "Combined Score", "Overlap"])
df = df[df["Adjusted P-value"] > 0].copy()
df["minus_log10_FDR"] = -np.log10(df["Adjusted P-value"])

# Sort by adjusted p-value
top = df.sort_values("Adjusted P-value", ascending=True).head(15).copy()

# Wrap long pathway names
top["Term_wrapped"] = top["Term"].apply(lambda x: "\n".join(textwrap.wrap(str(x), width=42)))

# Reverse for horizontal bar plotting
plot_df = top.sort_values("minus_log10_FDR", ascending=True)

# =============================
# Fig 07A: Top pathway enrichment barplot
# =============================
fig, ax = plt.subplots(figsize=(7.2, 6.4))

ax.barh(
    plot_df["Term_wrapped"],
    plot_df["minus_log10_FDR"]
)

ax.set_xlabel("-log10 adjusted p-value")
ax.set_ylabel("")
ax.set_title("Pathway enrichment of strict bridge genes")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.13, 1.03, "A",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_07A_top_pathway_enrichment.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_07A_top_pathway_enrichment.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_07A_top_pathway_enrichment.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 07B: Combined score vs significance
# =============================
fig, ax = plt.subplots(figsize=(5.4, 4.5))

ax.scatter(
    df["Combined Score"],
    df["minus_log10_FDR"],
    s=28,
    alpha=0.65,
    edgecolor="black",
    linewidth=0.25
)

# label top 8
label_df = df.sort_values("Adjusted P-value", ascending=True).head(8)
for _, row in label_df.iterrows():
    label = str(row["Term"])
    label = label.replace(" R-HSA-", "\nR-HSA-")
    label = "\n".join(textwrap.wrap(label, width=22))
    ax.text(
        row["Combined Score"],
        row["minus_log10_FDR"],
        label,
        fontsize=7,
        ha="left",
        va="bottom"
    )

ax.set_xlabel("Combined score")
ax.set_ylabel("-log10 adjusted p-value")
ax.set_title("Strength of pathway enrichment")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.05, "B",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_07B_pathway_combined_score_scatter.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_07B_pathway_combined_score_scatter.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_07B_pathway_combined_score_scatter.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 07C: Top pathway table as CSV for manuscript/PPT
# =============================
top_out = top[
    [
        "Gene_set",
        "Term",
        "Overlap",
        "Adjusted P-value",
        "Odds Ratio",
        "Combined Score",
        "Genes"
    ]
].copy()

top_out.to_csv(outdir / "Fig_07_top15_pathway_table.csv", index=False)

print("Saved Layer 7 figures in:", outdir)
print("Top pathways:")
print(top_out[["Gene_set", "Term", "Overlap", "Adjusted P-value", "Combined Score"]].to_string(index=False))
