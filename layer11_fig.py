#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# Output folders
# ============================================================

IN1 = Path("results/step_11_EXTERNAL_VALIDATION_CORRECT/external_validation_angio_emt_coupling.csv")
IN2 = Path("results/step_11_EXTERNAL_VALIDATION_CORRECT/external_validation_signature_vs_programs.csv")

OUT = Path("results/final_figures/layer_external_validation")
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# Style
# ============================================================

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
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#2C7FB8"
ORANGE = "#F28E2B"
BLACK = "#222222"
GRAY = "#D0D0D0"

# ============================================================
# Helper functions
# ============================================================

def ptxt(p):
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}"

def savefig(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)

def dataset_order(df):
    order = {
        "TCGA_OSCC": 0,
        "GSE30784": 1,
        "GSE41613": 2,
        "GSE37991": 3,
        "STAD": 4,
        "BRCA": 5,
        "LUSC": 6,
        "READ": 7,
        "PAAD": 8,
        "COAD": 9,
        "GBM": 10,
        "LUAD": 11
    }
    return df["Dataset"].map(order).fillna(99)

def type_color(t):
    if t == "Discovery":
        return BLACK
    if t == "GEO_OSCC":
        return ORANGE
    return BLUE

# ============================================================
# Load corrected external validation results
# ============================================================

coupling = pd.read_csv(IN1)
signature = pd.read_csv(IN2)

coupling["plot_order"] = dataset_order(coupling)
coupling = coupling.sort_values("plot_order", ascending=False)

sig_angio = signature[signature["Comparison"] == "Signature_vs_Angiogenesis_score"].copy()
sig_emt = signature[signature["Comparison"] == "Signature_vs_EMT_score"].copy()

sig_angio["plot_order"] = dataset_order(sig_angio)
sig_emt["plot_order"] = dataset_order(sig_emt)

sig_angio = sig_angio.sort_values("plot_order", ascending=False)
sig_emt = sig_emt.sort_values("plot_order", ascending=False)

# ============================================================
# Panel A: Angio–EMT coupling external validation
# ============================================================

fig, ax = plt.subplots(figsize=(6.2, 5.2))

y = np.arange(len(coupling))
colors = [type_color(t) for t in coupling["Type"]]

ax.barh(y, coupling["Angio_EMT_rho"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_yticks(y)
ax.set_yticklabels(coupling["Dataset"])

for yi, (_, row) in enumerate(coupling.iterrows()):
    ax.text(
        row["Angio_EMT_rho"] + 0.015,
        yi,
        f"n={int(row['Samples'])}, q={ptxt(row['FDR'])}",
        va="center",
        ha="left",
        fontsize=7.5
    )

ax.set_xlabel("Spearman ρ")
ax.set_title("External validation of Angio–EMT coupling")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.04, "A", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_external_validation_A_angio_emt_coupling")

# ============================================================
# Panel B: Signature vs angiogenesis
# ============================================================

fig, ax = plt.subplots(figsize=(6.2, 5.2))

y = np.arange(len(sig_angio))
colors = [type_color(t) for t in sig_angio["Type"]]

ax.barh(y, sig_angio["rho"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_yticks(y)
ax.set_yticklabels(sig_angio["Dataset"])

for yi, (_, row) in enumerate(sig_angio.iterrows()):
    ax.text(
        row["rho"] + 0.015,
        yi,
        f"q={ptxt(row['FDR'])}",
        va="center",
        ha="left",
        fontsize=7.5
    )

ax.set_xlabel("Spearman ρ")
ax.set_title("Top multiomics signature vs angiogenesis")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.04, "B", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_external_validation_B_signature_vs_angio")

# ============================================================
# Panel C: Signature vs EMT
# ============================================================

fig, ax = plt.subplots(figsize=(6.2, 5.2))

y = np.arange(len(sig_emt))
colors = [type_color(t) for t in sig_emt["Type"]]

ax.barh(y, sig_emt["rho"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)

ax.set_yticks(y)
ax.set_yticklabels(sig_emt["Dataset"])

for yi, (_, row) in enumerate(sig_emt.iterrows()):
    ax.text(
        row["rho"] + 0.015,
        yi,
        f"q={ptxt(row['FDR'])}",
        va="center",
        ha="left",
        fontsize=7.5
    )

ax.set_xlabel("Spearman ρ")
ax.set_title("Top multiomics signature vs EMT")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.04, "C", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_external_validation_C_signature_vs_EMT")

# ============================================================
# Panel D: Compact validation heatmap
# ============================================================

datasets = coupling.sort_values("plot_order")["Dataset"].tolist()

heat_rows = []

for ds in datasets:
    row = {"Dataset": ds}

    tmp = coupling[coupling["Dataset"] == ds]
    row["Angio–EMT coupling"] = tmp["Angio_EMT_rho"].iloc[0] if len(tmp) else np.nan

    tmp = sig_angio[sig_angio["Dataset"] == ds]
    row["Signature–Angio"] = tmp["rho"].iloc[0] if len(tmp) else np.nan

    tmp = sig_emt[sig_emt["Dataset"] == ds]
    row["Signature–EMT"] = tmp["rho"].iloc[0] if len(tmp) else np.nan

    heat_rows.append(row)

heat = pd.DataFrame(heat_rows).set_index("Dataset")

fig, ax = plt.subplots(figsize=(5.8, 5.6))

im = ax.imshow(
    heat.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-1,
    vmax=1
)

ax.set_yticks(np.arange(heat.shape[0]))
ax.set_yticklabels(heat.index)

ax.set_xticks(np.arange(heat.shape[1]))
ax.set_xticklabels(heat.columns, rotation=35, ha="right")

for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        val = heat.iloc[i, j]
        if pd.notna(val):
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black"
            )

for i in range(heat.shape[0] + 1):
    ax.axhline(i - 0.5, color="white", linewidth=0.8)
for j in range(heat.shape[1] + 1):
    ax.axvline(j - 0.5, color="white", linewidth=0.8)

cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cbar.set_label("Spearman ρ")

ax.set_title("External validation summary")

ax.text(-0.16, 1.04, "D", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_external_validation_D_summary_heatmap")

# ============================================================
# Combined 4-panel figure
# ============================================================

fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, wspace=0.45, hspace=0.38)

# A
ax = fig.add_subplot(gs[0, 0])
y = np.arange(len(coupling))
colors = [type_color(t) for t in coupling["Type"]]
ax.barh(y, coupling["Angio_EMT_rho"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels(coupling["Dataset"], fontsize=8)
ax.set_xlabel("Spearman ρ")
ax.set_title("Angio–EMT coupling")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.04, "A", transform=ax.transAxes,
        fontsize=14, fontweight="bold")

# B
ax = fig.add_subplot(gs[0, 1])
y = np.arange(len(sig_angio))
colors = [type_color(t) for t in sig_angio["Type"]]
ax.barh(y, sig_angio["rho"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels(sig_angio["Dataset"], fontsize=8)
ax.set_xlabel("Spearman ρ")
ax.set_title("Signature vs angiogenesis")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.04, "B", transform=ax.transAxes,
        fontsize=14, fontweight="bold")

# C
ax = fig.add_subplot(gs[1, 0])
y = np.arange(len(sig_emt))
colors = [type_color(t) for t in sig_emt["Type"]]
ax.barh(y, sig_emt["rho"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels(sig_emt["Dataset"], fontsize=8)
ax.set_xlabel("Spearman ρ")
ax.set_title("Signature vs EMT")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.04, "C", transform=ax.transAxes,
        fontsize=14, fontweight="bold")

# D
ax = fig.add_subplot(gs[1, 1])
im = ax.imshow(
    heat.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-1,
    vmax=1
)

ax.set_yticks(np.arange(heat.shape[0]))
ax.set_yticklabels(heat.index, fontsize=8)

ax.set_xticks(np.arange(heat.shape[1]))
ax.set_xticklabels(heat.columns, rotation=35, ha="right", fontsize=8)

for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        val = heat.iloc[i, j]
        if pd.notna(val):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

ax.set_title("Validation summary")
ax.text(-0.16, 1.04, "D", transform=ax.transAxes,
        fontsize=14, fontweight="bold")

cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cbar.set_label("Spearman ρ")

fig.savefig(OUT / "Fig_external_validation_combined.png", bbox_inches="tight")
fig.savefig(OUT / "Fig_external_validation_combined.pdf", bbox_inches="tight")
fig.savefig(OUT / "Fig_external_validation_combined.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# Save figure source table
# ============================================================

heat.to_csv(OUT / "Fig_external_validation_summary_heatmap_values.csv")

print("External validation figure complete.")
print("Saved figures to:", OUT)
print("Use this main figure:")
print(OUT / "Fig_external_validation_combined.png")
PY
