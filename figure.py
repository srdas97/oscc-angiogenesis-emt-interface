python - << 'EOF'
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Publication-style settings
# -----------------------------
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

# -----------------------------
# Input / output
# -----------------------------
infile = "results/step_5_bridge_genes/gene_program_correlations_full.csv"
outdir = Path("results/final_figures/layer_05")
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(infile)
df = df.dropna(subset=["Angio_r", "EMT_r", "Angio_p", "EMT_p"])

# Define bridge genes
bridge = df[
    (df["Same_direction"] == True) &
    (df["Angio_p"] < 0.05) &
    (df["EMT_p"] < 0.05)
].copy()

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(5.2, 4.4))

# all genes
ax.scatter(
    df["Angio_r"],
    df["EMT_r"],
    alpha=0.30,
    s=9,
    linewidth=0,
    label=f"All genes, n = {len(df)}"
)

# bridge genes highlighted
ax.scatter(
    bridge["Angio_r"],
    bridge["EMT_r"],
    alpha=0.75,
    s=16,
    edgecolor="black",
    linewidth=0.25,
    label=f"Bridge genes, n = {len(bridge)}"
)

ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Correlation with angiogenesis score")
ax.set_ylabel("Correlation with EMT score")
ax.set_title("Gene–program correlation landscape")

ax.legend(frameon=False, loc="lower right")

# clean axes
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# panel label
ax.text(
    -0.16, 1.05, "A",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()

# save publication formats
fig.savefig(outdir / "Fig_05A_gene_program_correlation_scatter.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_05A_gene_program_correlation_scatter.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_05A_gene_program_correlation_scatter.svg", bbox_inches="tight")

plt.close(fig)

print("Saved:")
print(outdir / "Fig_05A_gene_program_correlation_scatter.png")
print(outdir / "Fig_05A_gene_program_correlation_scatter.pdf")
print(outdir / "Fig_05A_gene_program_correlation_scatter.svg")
print("Bridge genes:", len(bridge))
EOF
