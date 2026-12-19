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
# Find Layer 9 output files
# =============================
possible_dirs = [
    Path("results/step_9_cnv"),
    Path("results/step_09_cnv"),
    Path("results/layer_09_cnv"),
    Path("results/step_9_cnv_driver"),
    Path("results/step_09_cnv_driver"),
    Path("results")
]

csv_files = []
for d in possible_dirs:
    if d.exists():
        csv_files.extend(list(d.glob("*cnv*.csv")))
        csv_files.extend(list(d.glob("*driver*.csv")))

csv_files = sorted(set(csv_files))

print("Detected CSV files:")
for f in csv_files:
    print(" -", f)

# Choose best all-association table
all_file = None
for f in csv_files:
    name = f.name.lower()
    if ("all" in name or "association" in name) and "cnv" in name:
        all_file = f
        break

# fallback: choose largest csv
if all_file is None and csv_files:
    all_file = max(csv_files, key=lambda x: x.stat().st_size)

if all_file is None:
    raise FileNotFoundError(
        "Could not find Layer 9 CNV CSV output. Run: find results -maxdepth 3 -type f | grep -i 'cnv\\|driver'"
    )

print("Using CNV table:", all_file)

df = pd.read_csv(all_file)

print("Input shape:", df.shape)
print("Columns:", df.columns.tolist())

# =============================
# Standardize required columns
# =============================
required = [
    "Gene",
    "CNV_expression_rho",
    "pvalue",
    "Amplification_frequency",
    "Deletion_frequency",
    "n_samples",
    "FDR"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")

df = df.dropna(subset=["CNV_expression_rho", "FDR"]).copy()
df["abs_rho"] = df["CNV_expression_rho"].abs()
df["minus_log10_FDR"] = -np.log10(df["FDR"].clip(lower=1e-300))

drivers = df[df["FDR"] < 0.05].copy()
top = df.sort_values("FDR", ascending=True).head(20).copy()

outdir = Path("results/final_figures/layer_09")
outdir.mkdir(parents=True, exist_ok=True)

# =============================
# Fig 09A: CNV-expression association landscape
# =============================
fig, ax = plt.subplots(figsize=(5.4, 4.5))

ax.scatter(
    df["CNV_expression_rho"],
    df["minus_log10_FDR"],
    s=24,
    alpha=0.55,
    linewidth=0,
    label=f"Tested bridge genes, n = {len(df)}"
)

if len(drivers) > 0:
    ax.scatter(
        drivers["CNV_expression_rho"],
        drivers["minus_log10_FDR"],
        s=38,
        alpha=0.90,
        edgecolor="black",
        linewidth=0.3,
        label=f"FDR < 0.05, n = {len(drivers)}"
    )

ax.axvline(0, color="black", linewidth=0.8)
ax.axhline(-np.log10(0.05), color="black", linewidth=0.8, linestyle="--")

for _, row in top.head(8).iterrows():
    ax.text(
        row["CNV_expression_rho"],
        row["minus_log10_FDR"],
        str(row["Gene"]),
        fontsize=7,
        ha="left",
        va="bottom"
    )

ax.set_xlabel("CNV–expression Spearman correlation")
ax.set_ylabel("-log10 FDR")
ax.set_title("CNV-associated bridge genes")
ax.legend(frameon=False, loc="upper left")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.05, "A", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_09A_cnv_expression_association_landscape.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_09A_cnv_expression_association_landscape.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_09A_cnv_expression_association_landscape.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 09B: Top CNV drivers by absolute correlation
# =============================
top20 = df.sort_values("abs_rho", ascending=False).head(20).copy()
top20 = top20.sort_values("abs_rho", ascending=True)

fig, ax = plt.subplots(figsize=(5.8, 5.8))

ax.barh(top20["Gene"], top20["abs_rho"])

ax.set_xlabel("Absolute CNV–expression correlation")
ax.set_ylabel("")
ax.set_title("Top CNV-associated bridge genes")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.03, "B", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_09B_top_cnv_bridge_genes.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_09B_top_cnv_bridge_genes.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_09B_top_cnv_bridge_genes.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Fig 09C: Amp vs deletion frequency for top genes
# =============================
top_driver = df.sort_values("FDR", ascending=True).head(15).copy()
top_driver = top_driver.sort_values("Amplification_frequency", ascending=True)

y = range(len(top_driver))
height = 0.38

fig, ax = plt.subplots(figsize=(6.2, 5.4))

ax.barh(
    [i - height/2 for i in y],
    top_driver["Amplification_frequency"],
    height=height,
    label="Amplification"
)

ax.barh(
    [i + height/2 for i in y],
    top_driver["Deletion_frequency"],
    height=height,
    label="Deletion"
)

ax.set_yticks(list(y))
ax.set_yticklabels(top_driver["Gene"])

ax.set_xlabel("Frequency")
ax.set_ylabel("")
ax.set_title("CNV event frequencies in top bridge genes")
ax.legend(frameon=False, loc="lower right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.03, "C", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left")

plt.tight_layout()
fig.savefig(outdir / "Fig_09C_cnv_event_frequencies.png", bbox_inches="tight")
fig.savefig(outdir / "Fig_09C_cnv_event_frequencies.pdf", bbox_inches="tight")
fig.savefig(outdir / "Fig_09C_cnv_event_frequencies.svg", bbox_inches="tight")
plt.close(fig)

# =============================
# Save table
# =============================
df.sort_values("FDR", ascending=True).to_csv(
    outdir / "Fig_09_cnv_bridge_gene_associations_ranked.csv",
    index=False
)

drivers.sort_values("FDR", ascending=True).to_csv(
    outdir / "Fig_09_high_confidence_cnv_drivers.csv",
    index=False
)

print("Saved Layer 9 figures in:", outdir)
print("All tested genes:", len(df))
print("FDR < 0.05 drivers:", len(drivers))
print("\nTop CNV drivers:")
print(
    df.sort_values("FDR", ascending=True)
    [["Gene", "CNV_expression_rho", "pvalue", "FDR", "Amplification_frequency", "Deletion_frequency", "n_samples"]]
    .head(20)
    .to_string(index=False)
)
