import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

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
# Find methylation result file
# =============================
candidate_files = []
for p in Path("results").glob("**/*.csv"):
    name = p.name.lower()
    if "methyl" in name or "cpg" in name:
        candidate_files.append(p)

if not candidate_files:
    raise FileNotFoundError("No methylation/CpG CSV file found under results/")

infile = max(candidate_files, key=lambda x: x.stat().st_size)
print("Using methylation file:", infile)

df = pd.read_csv(infile)

required = [
    "Feature",
    "Methylation_Interface_rho",
    "pvalue",
    "Mean_methylation",
    "n_samples",
    "FDR"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")

df = df.dropna(subset=["Methylation_Interface_rho", "pvalue", "FDR"]).copy()
df["abs_rho"] = df["Methylation_Interface_rho"].abs()
df["minus_log10_p"] = -np.log10(df["pvalue"].clip(lower=1e-300))

if "Discovery_pass" in df.columns:
    disc = df[df["Discovery_pass"] == True].copy()
else:
    disc = df[df["pvalue"] < 1e-4].copy()

fdr_sig = df[df["FDR"] < 0.05].copy()

outdir = Path("results/final_figures/layer_10_better")
outdir.mkdir(parents=True, exist_ok=True)

print("Total tested CpGs:", len(df))
print("Discovery-pass CpGs:", len(disc))
print("FDR < 0.05 CpGs:", len(fdr_sig))

# =============================
# Fig 10A: Distribution of all methylation-interface correlations
# =============================
fig, ax = plt.subplots(figsize=(5.2, 4.2))

ax.hist(
    df["Methylation_Interface_rho"],
    bins=80,
    alpha=0.85
)

ax.axvline(0, color="black", linewidth=0.9)

if len(disc) > 0:
    ax.axvline(disc["Methylation_Interface_rho"].min(), color="black", linestyle="--", linewidth=0.8)
    ax.axvline(disc["Methylation_Interface_rho"].max(), color="black", linestyle="--", linewidth=0.8)

ax.set_xlabel("CpG methylation–interface Spearman correlation")
ax.set_ylabel("Number of CpGs")
ax.set_title("Genome-wide methylation correlation distribution")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.05, "A",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_10A_methylation_correlation_distribution.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_10A_methylation_correlation_distribution.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_10A_methylation_correlation_distribution.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 10B: Top signed methylation-associated CpGs
# =============================
top20 = df.sort_values("pvalue", ascending=True).head(20).copy()
top20 = top20.sort_values("Methylation_Interface_rho", ascending=True)

fig, ax = plt.subplots(figsize=(6.0, 5.8))

ax.barh(
    top20["Feature"],
    top20["Methylation_Interface_rho"]
)

ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("Methylation–interface Spearman correlation")
ax.set_ylabel("")
ax.set_title("Top methylation-associated CpGs")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.03, "B",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_10B_top_signed_methylation_features.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_10B_top_signed_methylation_features.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_10B_top_signed_methylation_features.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 10C: Mean methylation vs interface correlation
# =============================
fig, ax = plt.subplots(figsize=(5.2, 4.4))

# all CpGs as background
sample_df = df.sample(n=min(50000, len(df)), random_state=7)

ax.scatter(
    sample_df["Mean_methylation"],
    sample_df["Methylation_Interface_rho"],
    s=5,
    alpha=0.15,
    linewidth=0,
    label="All CpGs"
)

if len(disc) > 0:
    ax.scatter(
        disc["Mean_methylation"],
        disc["Methylation_Interface_rho"],
        s=18,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.25,
        label=f"Discovery-pass, n = {len(disc)}"
    )

ax.axhline(0, color="black", linewidth=0.8)

ax.set_xlabel("Mean methylation beta value")
ax.set_ylabel("Methylation–interface correlation")
ax.set_title("Discovery-pass CpGs across methylation levels")

ax.legend(frameon=False, loc="upper right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    -0.16, 1.05, "C",
    transform=ax.transAxes,
    fontsize=13,
    fontweight="bold",
    va="top",
    ha="left"
)

plt.tight_layout()
fig.savefig(outdir / "Fig_10C_mean_methylation_vs_interface_correlation.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_10C_mean_methylation_vs_interface_correlation.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_10C_mean_methylation_vs_interface_correlation.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Save tables
# =============================
df.sort_values("pvalue", ascending=True).to_csv(
    outdir / "Fig_10_methylation_associations_ranked_by_pvalue.csv",
    index=False
)

disc.sort_values("pvalue", ascending=True).to_csv(
    outdir / "Fig_10_discovery_pass_methylation_features.csv",
    index=False
)

print("Saved improved Layer 10 methylation figures in:", outdir)
print("\nTop CpGs:")
print(
    df.sort_values("pvalue", ascending=True)
    [["Feature", "Methylation_Interface_rho", "pvalue", "FDR", "Mean_methylation", "n_samples"]]
    .head(20)
    .to_string(index=False)
)
