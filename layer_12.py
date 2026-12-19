#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr, mannwhitneyu, fisher_exact
from statsmodels.stats.multitest import multipletests

# ============================================================
# SETTINGS
# ============================================================

N_BOOT = 5000
N_PERM = 10000
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

OUT = Path("results/step_12_HYPOXIA_SPECIFICITY")
FIG = Path("results/final_figures/layer_12_HYPOXIA_SPECIFICITY")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

RNA_FILE = Path("data_processed_new/tcga_rna_oscc.csv")
SCORES_FILE = Path("results/step_3_program_scores/program_scores.csv")

# ============================================================
# STYLE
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

RED = "#D62728"
BLUE = "#2C7FB8"
ORANGE = "#F28E2B"
GREEN = "#59A14F"
PURPLE = "#8E63CE"
GRAY = "#BDBDBD"
DARK = "#222222"

# ============================================================
# Hypoxia-related signatures
# ============================================================

HYPOXIA_MODULES = {
    "Canonical hypoxia": [
        "HIF1A", "CA9", "VEGFA", "SLC2A1", "LDHA", "ENO1",
        "PGK1", "BNIP3", "ADM", "NDRG1", "P4HA1", "P4HA2"
    ],
    "Glycolytic hypoxia": [
        "SLC2A1", "HK2", "PFKP", "ALDOA", "GAPDH", "ENO1",
        "PKM", "LDHA", "PDK1", "PGK1", "TPI1"
    ],
    "Matrix-hypoxia response": [
        "LOX", "LOXL2", "P4HA1", "P4HA2", "P4HA3",
        "SERPINE1", "ANGPTL4", "BNIP3", "NDRG1", "ADM"
    ],
    "CA9-centered hypoxia": [
        "CA9", "SLC2A1", "LDHA", "PGK1", "BNIP3", "NDRG1", "EGLN3"
    ]
}

COMPARISON_MODULES = {
    "Macrophage/myeloid": [
        "CD68", "CD163", "MRC1", "CSF1R", "ITGAM", "LYZ",
        "AIF1", "C1QA", "C1QB", "C1QC", "MSR1", "FCGR3A"
    ],
    "Endothelial": [
        "PECAM1", "VWF", "CDH5", "ENG", "ESAM", "KDR", "FLT1",
        "TEK", "MCAM", "ESM1", "RAMP2", "ROBO4"
    ],
    "CAF/stromal": [
        "ACTA2", "FAP", "PDGFRB", "PDGFRA", "COL1A1", "COL1A2",
        "COL3A1", "COL6A3", "TAGLN", "THY1", "DCN", "LUM", "POSTN"
    ]
}

ALL_MODULES = {**HYPOXIA_MODULES, **COMPARISON_MODULES}

# ============================================================
# Helpers
# ============================================================

def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)

def zscore_rows(mat):
    mat = mat.astype(float)
    return mat.sub(mat.mean(axis=1), axis=0).div(
        mat.std(axis=1).replace(0, np.nan), axis=0
    )

def module_score(expr, genes):
    found = [g for g in genes if g in expr.index]
    if len(found) == 0:
        return None, []
    z = zscore_rows(expr.loc[found])
    return z.mean(axis=0), found

def bh_fdr(pvals):
    pvals = pd.Series(pvals, dtype=float)
    out = pd.Series(np.nan, index=pvals.index)
    mask = pvals.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(pvals.loc[mask], method="fdr_bh")[1]
    return out

def cohens_d(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    sp = np.sqrt(((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2))
    return (np.mean(a) - np.mean(b)) / sp if sp != 0 else np.nan

def ptxt(p):
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}"

def bootstrap_ci_effect(high, low, n_boot=N_BOOT):
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    vals = []
    for _ in range(n_boot):
        hb = np.random.choice(high, size=len(high), replace=True)
        lb = np.random.choice(low, size=len(low), replace=True)
        vals.append(cohens_d(hb, lb))
    return np.nanpercentile(vals, [2.5, 97.5])

def bootstrap_ci_rho(x, y, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    idx = np.arange(len(x))
    vals = []
    for _ in range(n_boot):
        b = np.random.choice(idx, size=len(idx), replace=True)
        vals.append(spearmanr(x[b], y[b]).statistic)
    return np.nanpercentile(vals, [2.5, 97.5])

def permutation_group_p(high, low, n_perm=N_PERM):
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    obs = cohens_d(high, low)
    combined = np.concatenate([high, low])
    n_high = len(high)
    null = []
    for _ in range(n_perm):
        perm = np.random.permutation(combined)
        h = perm[:n_high]
        l = perm[n_high:]
        null.append(cohens_d(h, l))
    null = np.asarray(null)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)
    return p, null

# ============================================================
# Load data
# ============================================================

print("Loading data...")

rna = pd.read_csv(RNA_FILE, index_col=0)
scores = pd.read_csv(SCORES_FILE, index_col=0)

common = rna.columns.intersection(scores.index)
rna = rna[common]
scores = scores.loc[common]

print("RNA:", rna.shape)
print("Scores:", scores.shape)

# ============================================================
# Compute module scores
# ============================================================

module_scores = pd.DataFrame(index=common)
gene_rows = []

for module, genes in ALL_MODULES.items():
    score, found = module_score(rna, genes)
    if score is None:
        continue
    module_scores[module] = score
    for g in found:
        gene_rows.append({"Module": module, "Gene": g})

module_scores.to_csv(OUT / "layer12_hypoxia_specificity_module_scores.csv")
pd.DataFrame(gene_rows).to_csv(OUT / "layer12_hypoxia_specificity_genes_found.csv", index=False)

# Interface quartiles
q25 = scores["Interface_score"].quantile(0.25)
q75 = scores["Interface_score"].quantile(0.75)

low_samples = scores.index[scores["Interface_score"] <= q25]
high_samples = scores.index[scores["Interface_score"] >= q75]

print("Interface-low:", len(low_samples))
print("Interface-high:", len(high_samples))

# ============================================================
# Module-level tests
# ============================================================

rows = []

for module in module_scores.columns:
    vals = module_scores[module]
    high = vals.loc[high_samples].dropna()
    low = vals.loc[low_samples].dropna()

    d = cohens_d(high, low)
    mw = mannwhitneyu(high, low, alternative="two-sided").pvalue

    rho, rp = spearmanr(vals, scores["Interface_score"])
    rho_angio, p_angio = spearmanr(vals, scores["Angiogenesis_score"])
    rho_emt, p_emt = spearmanr(vals, scores["EMT_score"])

    ci_d = bootstrap_ci_effect(high, low)
    ci_rho = bootstrap_ci_rho(vals.loc[common], scores.loc[common, "Interface_score"])

    rows.append({
        "Module": module,
        "Category": "Hypoxia" if module in HYPOXIA_MODULES else "Comparison",
        "High_mean": high.mean(),
        "Low_mean": low.mean(),
        "Delta_high_minus_low": high.mean() - low.mean(),
        "Cohens_d_high_vs_low": d,
        "Cohens_d_CI_low": ci_d[0],
        "Cohens_d_CI_high": ci_d[1],
        "MWU_pvalue": mw,
        "Interface_rho": rho,
        "Interface_rho_CI_low": ci_rho[0],
        "Interface_rho_CI_high": ci_rho[1],
        "Interface_pvalue": rp,
        "Angio_rho": rho_angio,
        "Angio_pvalue": p_angio,
        "EMT_rho": rho_emt,
        "EMT_pvalue": p_emt,
        "n_high": len(high),
        "n_low": len(low)
    })

res = pd.DataFrame(rows)
res["MWU_FDR"] = bh_fdr(res["MWU_pvalue"])
res["Interface_FDR"] = bh_fdr(res["Interface_pvalue"])
res.to_csv(OUT / "layer12_hypoxia_specificity_module_tests.csv", index=False)

print("\nModule results:")
print(res.sort_values("Cohens_d_high_vs_low").to_string(index=False))

# ============================================================
# Gene-level hypoxia marker tests
# ============================================================

hypoxia_genes = sorted(set(sum(HYPOXIA_MODULES.values(), [])))
gene_rows = []

for g in hypoxia_genes:
    if g not in rna.index:
        continue

    vals = rna.loc[g]
    rho, p = spearmanr(vals, scores["Interface_score"])

    high = vals.loc[high_samples].dropna()
    low = vals.loc[low_samples].dropna()
    d = cohens_d(high, low)
    mw = mannwhitneyu(high, low, alternative="two-sided").pvalue

    gene_rows.append({
        "Gene": g,
        "Interface_rho": rho,
        "Interface_pvalue": p,
        "Cohens_d_high_vs_low": d,
        "MWU_pvalue": mw,
        "High_mean": high.mean(),
        "Low_mean": low.mean()
    })

gene_df = pd.DataFrame(gene_rows)
gene_df["Interface_FDR"] = bh_fdr(gene_df["Interface_pvalue"])
gene_df["MWU_FDR"] = bh_fdr(gene_df["MWU_pvalue"])
gene_df = gene_df.sort_values("Interface_rho")
gene_df.to_csv(OUT / "layer12_hypoxia_gene_marker_tests.csv", index=False)

print("\nHypoxia gene marker tests:")
print(gene_df.to_string(index=False))

# ============================================================
# Interface-high vs hypoxia-high overlap
# ============================================================

canonical = module_scores["Canonical hypoxia"]

interface_high = scores["Interface_score"] >= q75
hypoxia_high = canonical >= canonical.quantile(0.75)

a = int((interface_high & hypoxia_high).sum())
b = int((interface_high & ~hypoxia_high).sum())
c = int((~interface_high & hypoxia_high).sum())
d0 = int((~interface_high & ~hypoxia_high).sum())

odds, overlap_p = fisher_exact([[a, b], [c, d0]], alternative="two-sided")

overlap_df = pd.DataFrame({
    "Interface_high_and_Hypoxia_high": [a],
    "Interface_high_only": [b],
    "Hypoxia_high_only": [c],
    "Neither": [d0],
    "Fisher_odds_ratio": [odds],
    "Fisher_pvalue": [overlap_p]
})
overlap_df.to_csv(OUT / "layer12_interface_hypoxia_high_overlap.csv", index=False)

# Permutation for canonical hypoxia
canonical_high = canonical.loc[high_samples].dropna()
canonical_low = canonical.loc[low_samples].dropna()
perm_p, null_d = permutation_group_p(canonical_high, canonical_low)

pd.DataFrame({"Null_Cohens_d": null_d}).to_csv(OUT / "layer12_canonical_hypoxia_permutation_null.csv", index=False)

perm_summary = pd.DataFrame({
    "Observed_Cohens_d": [cohens_d(canonical_high, canonical_low)],
    "Null_mean": [np.mean(null_d)],
    "Null_sd": [np.std(null_d)],
    "Empirical_pvalue": [perm_p],
    "N_permutations": [N_PERM]
})
perm_summary.to_csv(OUT / "layer12_canonical_hypoxia_permutation_summary.csv", index=False)

# ============================================================
# Figures
# ============================================================

# Figure A: module effect sizes
plotA = res.sort_values("Cohens_d_high_vs_low", ascending=True)

fig, ax = plt.subplots(figsize=(6.7, 4.8))

colors = [BLUE if c == "Hypoxia" else GRAY for c in plotA["Category"]]
colors = [RED if (row["Category"] == "Comparison" and row["Cohens_d_high_vs_low"] > 0) else col
          for col, (_, row) in zip(colors, plotA.iterrows())]

ax.barh(
    plotA["Module"],
    plotA["Cohens_d_high_vs_low"],
    color=colors,
    edgecolor="black",
    linewidth=0.4
)

ax.axvline(0, color="black", linewidth=0.8)

for i, (_, row) in enumerate(plotA.iterrows()):
    ax.text(
        row["Cohens_d_high_vs_low"] + (0.035 if row["Cohens_d_high_vs_low"] >= 0 else -0.035),
        i,
        f"FDR={ptxt(row['MWU_FDR'])}",
        va="center",
        ha="left" if row["Cohens_d_high_vs_low"] >= 0 else "right",
        fontsize=7.3
    )

ax.set_xlabel("Effect size: interface-high vs interface-low tumors")
ax.set_title("Hypoxia modules trend lower in interface-high OSCC")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.05, "A", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_12A_hypoxia_specificity_effect_sizes")

# Figure B: canonical hypoxia scatter
fig, ax = plt.subplots(figsize=(5.5, 4.5))

ax.scatter(
    scores["Interface_score"],
    canonical,
    s=28,
    color=BLUE,
    alpha=0.75,
    edgecolor="black",
    linewidth=0.25
)

rho_can = res.loc[res["Module"] == "Canonical hypoxia", "Interface_rho"].iloc[0]
p_can = res.loc[res["Module"] == "Canonical hypoxia", "Interface_pvalue"].iloc[0]

ax.set_xlabel("Angio–EMT interface score")
ax.set_ylabel("Canonical hypoxia score")
ax.set_title("Canonical hypoxia is not positively coupled to the interface")

ax.text(
    0.04,
    0.96,
    f"Spearman ρ={rho_can:.2f}\np={ptxt(p_can)}",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.5)
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.05, "B", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_12B_canonical_hypoxia_interface_scatter")

# Figure C: hypoxia genes
plotC = gene_df.sort_values("Interface_rho").head(14)
plotC = plotC.sort_values("Interface_rho", ascending=True)

fig, ax = plt.subplots(figsize=(5.7, 5.0))

ax.barh(
    plotC["Gene"],
    plotC["Interface_rho"],
    color=BLUE,
    edgecolor="black",
    linewidth=0.4
)

ax.axvline(0, color="black", linewidth=0.8)

for i, (_, row) in enumerate(plotC.iterrows()):
    ax.text(
        row["Interface_rho"] - 0.01,
        i,
        f"FDR={ptxt(row['Interface_FDR'])}",
        va="center",
        ha="right",
        fontsize=7.3
    )

ax.set_xlabel("Spearman correlation with interface score")
ax.set_title("Canonical hypoxia markers are not enriched in interface-high tumors")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.16, 1.05, "C", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_12C_hypoxia_gene_marker_correlations")

# Figure D: overlap and permutation
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))

# D1 overlap
ax = axes[0]
mat = np.array([[a, b], [c, d0]])

im = ax.imshow(mat, cmap="Blues")

ax.set_xticks([0, 1])
ax.set_xticklabels(["Hypoxia-high", "Not hypoxia-high"], rotation=25, ha="right")

ax.set_yticks([0, 1])
ax.set_yticklabels(["Interface-high", "Not interface-high"])

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")

ax.set_title("Interface-high and hypoxia-high overlap")
ax.text(
    0.02,
    -0.23,
    f"Fisher p={ptxt(overlap_p)}",
    transform=ax.transAxes,
    ha="left",
    fontsize=8.5
)

ax.text(-0.22, 1.08, "D", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

# D2 permutation
ax = axes[1]

ax.hist(null_d, bins=35, color=GRAY, edgecolor="white")
obs_d = perm_summary["Observed_Cohens_d"].iloc[0]
ax.axvline(obs_d, color=BLUE, linewidth=2)

ax.set_xlabel("Null Cohen's d")
ax.set_ylabel("Random permutations")
ax.set_title("Permutation test for canonical hypoxia shift")

ax.text(
    0.04,
    0.95,
    f"Observed d={obs_d:.2f}\nempirical p={ptxt(perm_p)}",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.5)
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
savefig(fig, "Fig_12D_hypoxia_overlap_and_permutation")

# Combined figure
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.42)

# A
ax = fig.add_subplot(gs[0, 0])
plotA = res.sort_values("Cohens_d_high_vs_low", ascending=True)
colors = [BLUE if c == "Hypoxia" else (RED if x > 0 else GRAY) for c, x in zip(plotA["Category"], plotA["Cohens_d_high_vs_low"])]
ax.barh(plotA["Module"], plotA["Cohens_d_high_vs_low"], color=colors, edgecolor="black", linewidth=0.4)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Effect size: high vs low interface")
ax.set_title("Hypoxia specificity of the Angio–EMT interface")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.05, "A", transform=ax.transAxes, fontsize=14, fontweight="bold")

# B
ax = fig.add_subplot(gs[0, 1])
ax.scatter(scores["Interface_score"], canonical, s=24, color=BLUE, alpha=0.75, edgecolor="black", linewidth=0.25)
ax.set_xlabel("Angio–EMT interface score")
ax.set_ylabel("Canonical hypoxia score")
ax.set_title("Canonical hypoxia vs interface")
ax.text(0.04, 0.96, f"ρ={rho_can:.2f}, p={ptxt(p_can)}", transform=ax.transAxes,
        ha="left", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.5))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.05, "B", transform=ax.transAxes, fontsize=14, fontweight="bold")

# C
ax = fig.add_subplot(gs[1, 0])
plotC = gene_df.sort_values("Interface_rho").head(14).sort_values("Interface_rho")
ax.barh(plotC["Gene"], plotC["Interface_rho"], color=BLUE, edgecolor="black", linewidth=0.4)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Spearman ρ with interface")
ax.set_title("Hypoxia marker-gene trends")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.05, "C", transform=ax.transAxes, fontsize=14, fontweight="bold")

# D
ax = fig.add_subplot(gs[1, 1])
ax.hist(null_d, bins=35, color=GRAY, edgecolor="white")
ax.axvline(obs_d, color=BLUE, linewidth=2)
ax.set_xlabel("Null Cohen's d")
ax.set_ylabel("Random permutations")
ax.set_title("Canonical hypoxia permutation test")
ax.text(0.04, 0.95, f"Observed d={obs_d:.2f}\nempirical p={ptxt(perm_p)}", transform=ax.transAxes,
        ha="left", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.5))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.16, 1.05, "D", transform=ax.transAxes, fontsize=14, fontweight="bold")

fig.savefig(FIG / "Fig_12_HYPOXIA_SPECIFICITY_combined.png", bbox_inches="tight")
fig.savefig(FIG / "Fig_12_HYPOXIA_SPECIFICITY_combined.pdf", bbox_inches="tight")
fig.savefig(FIG / "Fig_12_HYPOXIA_SPECIFICITY_combined.svg", bbox_inches="tight")
plt.close(fig)

# Interpretation
with open(OUT / "layer12_hypoxia_specificity_interpretation.txt", "w") as f:
    f.write("Layer 12: Hypoxia specificity of Angio-EMT interface\n")
    f.write("==================================================\n\n")
    f.write("This layer tests whether the Angio-EMT interface is simply a canonical hypoxia-driven angiogenic state.\n")
    f.write("The key interpretation is based on weak/inverse hypoxia trends rather than a positive hypoxia association.\n\n")
    f.write("Module-level results:\n")
    f.write(res.sort_values("Cohens_d_high_vs_low").to_string(index=False))
    f.write("\n\nHypoxia gene results:\n")
    f.write(gene_df.to_string(index=False))
    f.write("\n\nOverlap test:\n")
    f.write(overlap_df.to_string(index=False))
    f.write("\n\nPermutation summary:\n")
    f.write(perm_summary.to_string(index=False))

print("\nDONE: Layer 12 hypoxia specificity analysis")
print("Tables:", OUT)
print("Figures:", FIG)
print("Main figure:")
print(FIG / "Fig_12_HYPOXIA_SPECIFICITY_combined.png")
print("\nModule-level results:")
print(res.sort_values("Cohens_d_high_vs_low").to_string(index=False))
print("\nOverlap:")
print(overlap_df.to_string(index=False))
print("\nPermutation:")
print(perm_summary.to_string(index=False))

