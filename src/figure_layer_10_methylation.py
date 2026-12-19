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
# Locate methylation result file
# =============================
candidate_files = []
for p in Path("results").glob("**/*.csv"):
    name = p.name.lower()
    if "methyl" in name or "cpg" in name:
        candidate_files.append(p)

print("Detected methylation-related CSV files:")
for f in candidate_files:
    print(" -", f)

if not candidate_files:
    raise FileNotFoundError("No methylation/CpG CSV file found under results/")

# choose largest methylation result file
infile = max(candidate_files, key=lambda x: x.stat().st_size)
print("Using:", infile)

df = pd.read_csv(infile)
print("Input shape:", df.shape)
print("Columns:", df.columns.tolist())

required = ["Feature", "Methylation_Interface_rho", "pvalue", "Mean_methylation", "n_samples", "FDR"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")

df = df.dropna(subset=["Methylation_Interface_rho", "pvalue", "FDR"]).copy()
df["abs_rho"] = df["Methylation_Interface_rho"].abs()
df["minus_log10_p"] = -np.log10(df["pvalue"].clip(lower=1e-300))
df["minus_log10_FDR"] = -np.log10(df["FDR"].clip(lower=1e-300))

outdir = Path("results/final_figures/layer_10")
outdir.mkdir(parents=True, exist_ok=True)

# discovery-pass if present
if "Discovery_pass" in df.columns:
    disc = df[df["Discovery_pass"] == True].copy()
else:
    disc = df[df["pvalue"] < 1e-4].copy()

fdr_sig = df[df["FDR"] < 0.05].copy()

print("Total tested CpGs:", len(df))
print("Discovery-pass CpGs:", len(disc))
print("FDR < 0.05 CpGs:", len(fdr_sig))

# =============================
# Fig 10A: methylation association volcano-style plot
# =============================
fig, ax = plt.subplots(figsize=(5.4, 4.5))

ax.scatter(
    df["Methylation_Interface_rho"],
    df["minus_log10_p"],
    s=4,
    alpha=0.25,
    linewidth=0,
    label=f"Tested CpGs, n = {len(df)}"
)

if len(disc) > 0:
    ax.scatter(
        disc["Methylation_Interface_rho"],
        disc["minus_log10_p"],
        s=12,
        alpha=0.75,
        edgecolor="black",
        linewidth=0.2,
        label=f"Discovery-pass, n = {len(disc)}"
    )

ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("CpG methylation–interface Spearman correlation")
ax.set_ylabel("-log10 p-value")
ax.set_title("Methylation associations with Angio–EMT interface")
ax.legend(frameon=False, loc="upper right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.05, "A", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_10A_methylation_interface_association_landscape.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_10A_methylation_interface_association_landscape.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_10A_methylation_interface_association_landscape.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 10B: Top CpGs by absolute correlation
# =============================
top20 = df.sort_values("abs_rho", ascending=False).head(20).copy()
top20 = top20.sort_values("abs_rho", ascending=True)

fig, ax = plt.subplots(figsize=(6.0, 5.8))

ax.barh(top20["Feature"], top20["abs_rho"])

ax.set_xlabel("Absolute methylation–interface correlation")
ax.set_ylabel("")
ax.set_title("Top methylation-associated CpGs")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.03, "B", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_10B_top_methylation_features.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_10B_top_methylation_features.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_10B_top_methylation_features.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 10C: Positive vs negative discovery-pass features
# =============================
if len(disc) > 0:
    counts = pd.Series({
        "Negative correlation": (disc["Methylation_Interface_rho"] < 0).sum(),
        "Positive correlation": (disc["Methylation_Interface_rho"] > 0).sum()
    })

    fig, ax = plt.subplots(figsize=(4.6, 4.2))

    ax.bar(counts.index, counts.values)

    ax.set_ylabel("Number of CpGs")
    ax.set_title("Direction of discovery-pass methylation associations")
    ax.tick_params(axis="x", rotation=25)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(-0.16, 1.05, "C", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")

    plt.tight_layout()
    fig.savefig(outdir / "Fig_10C_methylation_direction_counts.png", bbox_inches="tight")
    fig.savefig(outdir / "Fig_10C_methylation_direction_counts.pdf", bbox_inches="tight")
    fig.savefig(outdir / "Fig_10C_methylation_direction_counts.svg", bbox_inches="tight")
    plt.close(fig)

# =============================
# Save ranked tables
# =============================
df.sort_values("pvalue", ascending=True).to_csv(
    outdir / "Fig_10_methylation_associations_ranked_by_pvalue.csv",
    index=False
)

disc.sort_values("pvalue", ascending=True).to_csv(
    outdir / "Fig_10_discovery_pass_methylation_features.csv",
    index=False
)

fdr_sig.sort_values("FDR", ascending=True).to_csv(
    outdir / "Fig_10_FDR_significant_methylation_features.csv",
    index=False
)

print("Saved Layer 10 figures in:", outdir)
print("Top methylation features:")
print(
    df.sort_values("pvalue", ascending=True)
    [["Feature", "Methylation_Interface_rho", "pvalue", "FDR", "Mean_methylation", "n_samples"]]
    .head(20)
    .to_string(index=False)
)
