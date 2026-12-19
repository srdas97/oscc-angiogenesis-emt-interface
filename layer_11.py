#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

# ============================================================
# ULTRA-STRICT SETTINGS
# ============================================================

TOP_N = 50
TOP_PLOT_N = 14
N_PERM = 10000
NETWORK_RHO_THRESHOLD = 0.70
RANDOM_SEED = 42

# Ultra-strict miRNA thresholds
MIRNA_FDR_CUTOFF = 0.01
MIRNA_RHO_CUTOFF = -0.45
MIRNA_MIN_EDGES = 3

np.random.seed(RANDOM_SEED)

# ============================================================
# PATHS
# ============================================================

OUT = Path("results/step_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT")
FIG = Path("results/final_figures/layer_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

BRIDGE_TOP = Path("results/step_5_bridge_genes/top_300_bridge_genes.csv")
BRIDGE_STRICT = Path("results/step_5_bridge_genes/bridge_genes_filtered_strict.csv")

CNV_FILE = Path("results/step_9_cnv/cnv_expression_associations.csv")

MIRNA_FILE = Path("results/step_8_mirna/mirna_bridge_correlations_FDR_fixed_named.csv")
if not MIRNA_FILE.exists():
    MIRNA_FILE = Path("results/step_8_mirna/mirna_bridge_correlations_FDR_fixed.csv")

PATHWAY_FILE = Path("results/step_6_pathways/pathway_enrichment_results.csv")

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

BLUE = "#2C7FB8"
ORANGE = "#F28E2B"
GREEN = "#59A14F"
PURPLE = "#8E63CE"
RED = "#D62728"
GRAY = "#BDBDBD"
DARK = "#222222"

CATEGORY_COLORS = {
    "ECM/collagen": "#4E79A7",
    "Receptor/signaling": "#E15759",
    "Adhesion/basement membrane": "#59A14F",
    "Matrix remodeling": "#F28E2B",
    "Other": "#9C755F"
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)

def bh_fdr(pvals):
    pvals = pd.Series(pvals, dtype=float)
    out = pd.Series(np.nan, index=pvals.index)
    m = pvals.notna()
    if m.sum() > 0:
        out.loc[m] = multipletests(pvals.loc[m], method="fdr_bh")[1]
    return out

def z01(x):
    x = pd.to_numeric(x, errors="coerce")
    if x.notna().sum() == 0:
        return pd.Series(0, index=x.index)
    lo, hi = x.min(), x.max()
    if hi == lo:
        return pd.Series(0.5, index=x.index)
    return ((x - lo) / (hi - lo)).fillna(0)

def neglog10(x):
    x = pd.to_numeric(x, errors="coerce")
    return -np.log10(x.replace(0, np.nan))

def ptxt(p):
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}"

def clean_term(term):
    term = str(term)

    replacements = {
        "Epithelial Mesenchymal Transition": "EMT",
        "Extracellular Matrix Organization": "ECM organization",
        "Collagen Formation": "Collagen formation",
        "Assembly Of Collagen Fibrils And Other Multimeric Structures": "Collagen fibril assembly",
        "Collagen Biosynthesis And Modifying Enzymes": "Collagen biosynthesis/modification",
        "Collagen Chain Trimerization": "Collagen trimerization",
        "ECM Proteoglycans": "ECM proteoglycans",
        "Integrin Cell Surface Interactions": "Integrin interactions",
        "Degradation Of Extracellular Matrix": "ECM degradation"
    }

    for old, new in replacements.items():
        if old.lower() in term.lower():
            return new

    term = term.split(" R-HSA")[0]
    return term[:60]

def functional_category(g):
    g = str(g)

    if g.startswith("COL") or g in ["VCAN", "FBN1", "SPARC", "LUM", "FMOD", "ECM2"]:
        return "ECM/collagen"
    if g in ["PDGFRB", "DDR2", "KDR", "FLT1", "GPR124", "GPR116", "AXL"]:
        return "Receptor/signaling"
    if g in ["LAMA4", "LAMA2", "LAMC1", "LAMB1", "NID2", "ITGA1", "ITGB3", "ITGA8", "ITGA9", "ITGA11"]:
        return "Adhesion/basement membrane"
    if g in ["ADAMTS2", "ADAMTS12", "ADAMTS14", "MMP2", "MMP16", "TIMP2", "LOXL2", "LOXL3", "P4HA3"]:
        return "Matrix remodeling"
    return "Other"

# ============================================================
# 1. LOAD BRIDGE TABLES
# ============================================================

print("Loading bridge tables...")

top = pd.read_csv(BRIDGE_TOP)
strict = pd.read_csv(BRIDGE_STRICT)

if "Gene" not in top.columns:
    top.rename(columns={top.columns[0]: "Gene"}, inplace=True)

if "Gene" not in strict.columns:
    strict.rename(columns={strict.columns[0]: "Gene"}, inplace=True)

top["Gene"] = top["Gene"].astype(str)
strict["Gene"] = strict["Gene"].astype(str)

for df0 in [top, strict]:
    if "Mean_abs_r" not in df0.columns and {"Angio_r", "EMT_r"}.issubset(df0.columns):
        df0["Mean_abs_r"] = df0[["Angio_r", "EMT_r"]].abs().mean(axis=1)

background = pd.concat([strict, top], axis=0, ignore_index=True)
background = background.drop_duplicates("Gene")
background = background.sort_values("Mean_abs_r", ascending=False)

background["Bridge_rank"] = np.arange(1, len(background) + 1)

top_set = set(top.head(TOP_N)["Gene"].astype(str))
background["Top_bridge_set"] = background["Gene"].isin(top_set).astype(int)

print("Background bridge genes:", len(background))
print("Top bridge genes used for enrichment:", len(top_set))

# ============================================================
# 2. CNV EVIDENCE
# ============================================================

print("Loading CNV evidence...")

cnv = pd.read_csv(CNV_FILE)
cnv["Gene"] = cnv["Gene"].astype(str)

cnv = cnv.rename(columns={
    "pvalue": "CNV_pvalue",
    "FDR": "CNV_FDR"
})

if "CNV_expression_rho" not in cnv.columns:
    cnv["CNV_expression_rho"] = np.nan

if "CNV_FDR" not in cnv.columns:
    cnv["CNV_FDR"] = np.nan

cnv["CNV_abs_rho"] = cnv["CNV_expression_rho"].abs()

cnv["CNV_evidence"] = (
    (cnv["CNV_FDR"] < 0.05) &
    (cnv["CNV_abs_rho"] >= 0.15)
).astype(int)

cnv["CNV_score_raw"] = (
    cnv["CNV_abs_rho"] *
    neglog10(cnv["CNV_FDR"]).replace([np.inf, -np.inf], np.nan).fillna(0)
)

cnv_gene = cnv[[
    "Gene",
    "CNV_expression_rho",
    "CNV_abs_rho",
    "CNV_FDR",
    "CNV_evidence",
    "CNV_score_raw"
]].drop_duplicates("Gene")

# ============================================================
# 3. ULTRA-STRICT miRNA EVIDENCE
# ============================================================

print("Loading ULTRA-STRICT negative miRNA regulatory evidence...")

mirna = pd.read_csv(MIRNA_FILE)
mirna["Gene"] = mirna["Gene"].astype(str)

if "Spearman_r" not in mirna.columns:
    raise ValueError("miRNA file must contain Spearman_r column")

if "FDR" not in mirna.columns:
    raise ValueError("miRNA file must contain FDR column")

if "miRNA" not in mirna.columns:
    possible = [c for c in mirna.columns if "mir" in c.lower() or "mimat" in c.lower()]
    if possible:
        mirna.rename(columns={possible[0]: "miRNA"}, inplace=True)
    else:
        mirna["miRNA"] = "miRNA_unknown"

mirna_sig = mirna.dropna(subset=["Spearman_r", "FDR"]).copy()

# Ultra-strict: only strong negative miRNA-gene correlations
mirna_sig = mirna_sig[
    (mirna_sig["FDR"] < MIRNA_FDR_CUTOFF) &
    (mirna_sig["Spearman_r"] <= MIRNA_RHO_CUTOFF)
].copy()

if len(mirna_sig) > 0:
    mirna_gene = (
        mirna_sig.groupby("Gene")
        .agg(
            miRNA_ultra_negative_edge_count=("miRNA", "count"),
            miRNA_strongest_negative_r=("Spearman_r", "min"),
            miRNA_mean_negative_r=("Spearman_r", "mean"),
            miRNA_best_FDR=("FDR", "min")
        )
        .reset_index()
    )
else:
    mirna_gene = pd.DataFrame(columns=[
        "Gene",
        "miRNA_ultra_negative_edge_count",
        "miRNA_strongest_negative_r",
        "miRNA_mean_negative_r",
        "miRNA_best_FDR"
    ])

# Ultra-strict regulatory criterion
mirna_gene["miRNA_evidence"] = (
    (mirna_gene["miRNA_ultra_negative_edge_count"] >= MIRNA_MIN_EDGES) &
    (mirna_gene["miRNA_strongest_negative_r"] <= MIRNA_RHO_CUTOFF)
).astype(int)

mirna_gene["miRNA_score_raw"] = (
    np.log1p(mirna_gene["miRNA_ultra_negative_edge_count"].fillna(0)) *
    mirna_gene["miRNA_strongest_negative_r"].abs().fillna(0) *
    neglog10(mirna_gene["miRNA_best_FDR"]).replace([np.inf, -np.inf], np.nan).fillna(0)
)

print("Ultra-strict negative miRNA-gene edges:", len(mirna_sig))
print("Genes with ultra-strict miRNA evidence:", int(mirna_gene["miRNA_evidence"].sum()) if len(mirna_gene) else 0)

mirna_gene.to_csv(OUT / "ultra_strict_negative_miRNA_gene_evidence.csv", index=False)
mirna_sig.to_csv(OUT / "ultra_strict_negative_miRNA_edges.csv", index=False)

# ============================================================
# 4. PATHWAY CONTEXT
# ============================================================

print("Loading pathway context evidence...")

pathway = pd.read_csv(PATHWAY_FILE)

path_rows = []

for _, row in pathway.iterrows():
    if pd.isna(row.get("Adjusted P-value", np.nan)):
        continue

    if row["Adjusted P-value"] >= 0.05:
        continue

    genes = [
        g.strip()
        for g in str(row.get("Genes", "")).replace(",", ";").split(";")
        if g.strip()
    ]

    for g in genes:
        path_rows.append({
            "Gene": g,
            "Pathway": row["Term"],
            "Pathway_clean": clean_term(row["Term"]),
            "Pathway_FDR": row["Adjusted P-value"],
            "Combined_score": row.get("Combined Score", np.nan)
        })

path_long = pd.DataFrame(path_rows)

if len(path_long) > 0:
    pathway_gene = (
        path_long.groupby("Gene")
        .agg(
            enriched_pathway_count=("Pathway", "count"),
            best_pathway_FDR=("Pathway_FDR", "min"),
            max_pathway_score=("Combined_score", "max"),
            Pathways=("Pathway_clean", lambda x: ";".join(sorted(set(x))))
        )
        .reset_index()
    )
else:
    pathway_gene = pd.DataFrame(columns=[
        "Gene",
        "enriched_pathway_count",
        "best_pathway_FDR",
        "max_pathway_score",
        "Pathways"
    ])

pathway_gene["Pathway_evidence"] = (
    (pathway_gene["enriched_pathway_count"] >= 2) |
    (pathway_gene["best_pathway_FDR"] < 1e-5)
).astype(int)

pathway_gene["Pathway_score_raw"] = (
    np.log1p(pathway_gene["enriched_pathway_count"].fillna(0)) *
    neglog10(pathway_gene["best_pathway_FDR"]).replace([np.inf, -np.inf], np.nan).fillna(0)
)

# ============================================================
# 5. NETWORK CONTEXT
# ============================================================

print("Computing bridge-gene coexpression centrality context...")

rna = pd.read_csv(RNA_FILE, index_col=0)
scores = pd.read_csv(SCORES_FILE, index_col=0)

common = rna.columns.intersection(scores.index)
rna = rna[common]

network_candidates = [
    g for g in background.head(300)["Gene"].tolist()
    if g in rna.index
]

expr = rna.loc[network_candidates].T
ranked = expr.rank(axis=0)
corr = ranked.corr(method="pearson")

network_edges = []
degree = {g: 0 for g in network_candidates}
weighted_degree = {g: 0.0 for g in network_candidates}

genes = network_candidates

for i, g1 in enumerate(genes):
    for g2 in genes[i + 1:]:
        r = corr.loc[g1, g2]
        if pd.isna(r):
            continue

        if abs(r) >= NETWORK_RHO_THRESHOLD:
            network_edges.append({
                "Source": g1,
                "Target": g2,
                "rho": r,
                "abs_rho": abs(r)
            })
            degree[g1] += 1
            degree[g2] += 1
            weighted_degree[g1] += abs(r)
            weighted_degree[g2] += abs(r)

network_edges = pd.DataFrame(network_edges)
network_edges.to_csv(OUT / "bridge_coexpression_edges.csv", index=False)

network_gene = pd.DataFrame({
    "Gene": list(degree.keys()),
    "Network_degree": list(degree.values()),
    "Network_weighted_degree": [weighted_degree[g] for g in degree.keys()]
})

degree_cutoff = network_gene["Network_degree"].quantile(0.80) if len(network_gene) > 0 else np.nan

network_gene["Network_evidence"] = (
    network_gene["Network_degree"] >= degree_cutoff
).astype(int)

network_gene["Network_score_raw"] = network_gene["Network_weighted_degree"]

print("Network edges:", len(network_edges))
print("Network degree cutoff:", degree_cutoff)

# ============================================================
# 6. MERGE ALL EVIDENCE
# ============================================================

print("Merging ultra-strict orthogonal evidence...")

df = background.copy()

df = df.merge(cnv_gene, on="Gene", how="left")
df = df.merge(mirna_gene, on="Gene", how="left")
df = df.merge(pathway_gene, on="Gene", how="left")
df = df.merge(network_gene, on="Gene", how="left")

numeric_cols = [
    "CNV_expression_rho", "CNV_abs_rho", "CNV_FDR", "CNV_evidence", "CNV_score_raw",
    "miRNA_ultra_negative_edge_count", "miRNA_strongest_negative_r", "miRNA_mean_negative_r",
    "miRNA_best_FDR", "miRNA_evidence", "miRNA_score_raw",
    "enriched_pathway_count", "best_pathway_FDR", "max_pathway_score",
    "Pathway_evidence", "Pathway_score_raw",
    "Network_degree", "Network_weighted_degree", "Network_evidence", "Network_score_raw"
]

for c in numeric_cols:
    if c not in df.columns:
        df[c] = 0
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

df["Pathways"] = df["Pathways"].fillna("")

df["Bridge_score"] = z01(df["Mean_abs_r"])
df["CNV_score"] = z01(df["CNV_score_raw"])
df["miRNA_score"] = z01(df["miRNA_score_raw"])
df["Pathway_score"] = z01(df["Pathway_score_raw"])
df["Network_score"] = z01(df["Network_score_raw"])

df["Strict_orthogonal_count"] = (
    df["CNV_evidence"].astype(int) +
    df["miRNA_evidence"].astype(int)
)

df["Context_count"] = (
    df["Pathway_evidence"].astype(int) +
    df["Network_evidence"].astype(int)
)

df["Total_support_count"] = df["Strict_orthogonal_count"] + df["Context_count"]

# CNV is bonus, miRNA is primary strict evidence because CNV was weak in prior analysis
df["Strict_orthogonal_score"] = (
    0.75 * df["miRNA_score"] +
    0.25 * df["CNV_score"]
)

df["Context_score"] = (
    0.55 * df["Pathway_score"] +
    0.45 * df["Network_score"]
)

df["Final_priority_score"] = (
    0.40 * df["Bridge_score"] +
    0.35 * df["Strict_orthogonal_score"] +
    0.25 * df["Context_score"]
)

# Top 25% threshold among top bridge genes only
top_bridge_df = df[df["Top_bridge_set"] == 1].copy()
priority_cutoff = top_bridge_df["Final_priority_score"].quantile(0.75)

def assign_tier(row):
    strict_orthogonal = int(row["Strict_orthogonal_count"])
    context = int(row["Context_count"])

    if (
        row["Top_bridge_set"] == 1
        and strict_orthogonal >= 1
        and context >= 2
        and row["Final_priority_score"] >= priority_cutoff
    ):
        return "Tier 1: ultra-strict target"

    if (
        row["Top_bridge_set"] == 1
        and strict_orthogonal >= 1
        and context >= 2
    ):
        return "Tier 2: strict supported target"

    if (
        row["Top_bridge_set"] == 1
        and strict_orthogonal >= 1
        and context >= 1
    ):
        return "Tier 3: regulatory-supported bridge gene"

    if row["Top_bridge_set"] == 1 and context >= 2:
        return "Context-only bridge gene"

    return "Background bridge gene"

df["Priority_tier"] = df.apply(assign_tier, axis=1)
df["Functional_category"] = df["Gene"].map(functional_category)

tier_order = {
    "Tier 1: ultra-strict target": 0,
    "Tier 2: strict supported target": 1,
    "Tier 3: regulatory-supported bridge gene": 2,
    "Context-only bridge gene": 3,
    "Background bridge gene": 4
}

df["Tier_order"] = df["Priority_tier"].map(tier_order).fillna(9)

df = df.sort_values(
    ["Tier_order", "Final_priority_score"],
    ascending=[True, False]
)

df["Layer11_rank"] = np.arange(1, len(df) + 1)

df.to_csv(OUT / "layer11_ULTRA_STRICT_orthogonal_multiomics_ranking.csv", index=False)
df.head(50).to_csv(OUT / "layer11_ULTRA_STRICT_top50_targets.csv", index=False)

# ============================================================
# 7. STATISTICAL TESTS
# ============================================================

print("Testing ultra-strict evidence enrichment...")

df["Top_set"] = df["Gene"].isin(top_set).astype(int)

tests = []

for layer_name, col in [
    ("CNV dose-expression evidence", "CNV_evidence"),
    ("Ultra-strict negative miRNA evidence", "miRNA_evidence"),
    ("At least one strict orthogonal layer", "Strict_ge1"),
    ("Pathway context", "Pathway_evidence"),
    ("Network centrality context", "Network_evidence"),
    ("Both pathway and network context", "Context_ge2"),
    ("Ultra-strict + full context", "Strict_ge1_Context_ge2"),
    ("Ultra-strict Tier 1", "Tier1")
]:
    if col == "Strict_ge1":
        temp = (df["Strict_orthogonal_count"] >= 1).astype(int)
    elif col == "Context_ge2":
        temp = (df["Context_count"] >= 2).astype(int)
    elif col == "Strict_ge1_Context_ge2":
        temp = (
            (df["Strict_orthogonal_count"] >= 1) &
            (df["Context_count"] >= 2)
        ).astype(int)
    elif col == "Tier1":
        temp = (df["Priority_tier"] == "Tier 1: ultra-strict target").astype(int)
    else:
        temp = df[col].astype(int)

    top_mask = df["Top_set"] == 1
    bg_mask = df["Top_set"] == 0

    a = int((temp[top_mask] == 1).sum())
    b = int((temp[top_mask] == 0).sum())
    c = int((temp[bg_mask] == 1).sum())
    d = int((temp[bg_mask] == 0).sum())

    odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")

    tests.append({
        "Test": layer_name,
        "Top_with_evidence": a,
        "Top_without_evidence": b,
        "Background_with_evidence": c,
        "Background_without_evidence": d,
        "Odds_ratio": odds,
        "pvalue": p
    })

enrich = pd.DataFrame(tests)
enrich["FDR"] = bh_fdr(enrich["pvalue"])
enrich.to_csv(OUT / "ULTRA_STRICT_orthogonal_evidence_enrichment_tests.csv", index=False)

# Permutation using ultra-strict count
observed_mean = df.loc[df["Top_set"] == 1, "Strict_orthogonal_count"].mean()

background_genes = df["Gene"].tolist()
gene_to_count = dict(zip(df["Gene"], df["Strict_orthogonal_count"]))

null_means = []

for i in range(N_PERM):
    random_genes = np.random.choice(background_genes, size=len(top_set), replace=False)
    null_mean = np.mean([gene_to_count[g] for g in random_genes])
    null_means.append(null_mean)

null_means = np.array(null_means)
emp_p = (np.sum(null_means >= observed_mean) + 1) / (len(null_means) + 1)

perm_df = pd.DataFrame({
    "Permutation": np.arange(len(null_means)),
    "Null_mean_ultra_strict_orthogonal_count": null_means
})
perm_df.to_csv(OUT / "ULTRA_STRICT_orthogonal_count_permutation_null.csv", index=False)

perm_summary = pd.DataFrame({
    "Observed_top_mean_ultra_strict_orthogonal_count": [observed_mean],
    "Null_mean": [np.mean(null_means)],
    "Null_sd": [np.std(null_means)],
    "Empirical_pvalue": [emp_p],
    "N_permutations": [N_PERM],
    "Tier1_priority_cutoff": [priority_cutoff]
})
perm_summary.to_csv(OUT / "ULTRA_STRICT_orthogonal_count_permutation_summary.csv", index=False)

print("Observed top mean ULTRA-STRICT orthogonal evidence:", observed_mean)
print("Null mean:", np.mean(null_means))
print("Empirical p:", emp_p)
print("Tier 1 priority cutoff:", priority_cutoff)

# ============================================================
# 8. FIGURE A: BRIDGE STRENGTH VS ULTRA-STRICT SUPPORT
# ============================================================

plot_all = df.copy()

fig, ax = plt.subplots(figsize=(6.6, 5.2))

for cat, sub in plot_all.groupby("Functional_category"):
    ax.scatter(
        sub["Bridge_score"],
        sub["Strict_orthogonal_score"],
        s=20 + 28 * sub["Context_count"],
        color=CATEGORY_COLORS.get(cat, GRAY),
        alpha=0.48,
        edgecolor="none",
        label=cat
    )

tier1 = df[df["Priority_tier"] == "Tier 1: ultra-strict target"].copy()
tier1 = tier1.sort_values("Final_priority_score", ascending=False)

ax.scatter(
    tier1["Bridge_score"],
    tier1["Strict_orthogonal_score"],
    s=105,
    color=RED,
    edgecolor="black",
    linewidth=0.7,
    zorder=4,
    label="Tier 1"
)

for _, row in tier1.iterrows():
    ax.text(
        row["Bridge_score"] + 0.012,
        row["Strict_orthogonal_score"] + 0.012,
        row["Gene"],
        fontsize=8
    )

ax.axhline(
    df[df["Top_bridge_set"] == 1]["Strict_orthogonal_score"].quantile(0.75),
    color="black",
    linestyle="--",
    linewidth=0.8,
    alpha=0.7
)

ax.axvline(
    df[df["Top_bridge_set"] == 1]["Bridge_score"].quantile(0.75),
    color="black",
    linestyle="--",
    linewidth=0.8,
    alpha=0.7
)

ax.set_xlabel("Bridge strength score")
ax.set_ylabel("Ultra-strict orthogonal support\n(strong negative miRNA + CNV bonus)")
ax.set_title("Ultra-strict filtering identifies a focused target subset")
ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.14, 1.04, "A", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_11A_ultra_strict_bridge_vs_support")

# ============================================================
# 9. FIGURE B: ULTRA-STRICT EVIDENCE HEATMAP
# ============================================================

plot_df = df[df["Priority_tier"].isin([
    "Tier 1: ultra-strict target",
    "Tier 2: strict supported target",
    "Tier 3: regulatory-supported bridge gene"
])].copy()

plot_df = plot_df.sort_values("Final_priority_score", ascending=False).head(TOP_PLOT_N)
plot_df = plot_df.sort_values("Final_priority_score", ascending=True)

heat_cols = [
    "Bridge_score",
    "CNV_score",
    "miRNA_score",
    "Pathway_score",
    "Network_score",
    "Final_priority_score"
]

heat_labels = [
    "Bridge",
    "CNV",
    "Strong negative\nmiRNA",
    "Pathway",
    "Network",
    "Final\nscore"
]

heat = plot_df.set_index("Gene")[heat_cols]

fig, ax = plt.subplots(figsize=(7.2, 5.5))

im = ax.imshow(
    heat.values,
    aspect="auto",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

ax.set_yticks(np.arange(heat.shape[0]))
ax.set_yticklabels(heat.index)

ax.set_xticks(np.arange(len(heat_cols)))
ax.set_xticklabels(heat_labels, rotation=30, ha="right")

for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        val = heat.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5)

for i in range(heat.shape[0] + 1):
    ax.axhline(i - 0.5, color="white", linewidth=0.8)
for j in range(heat.shape[1] + 1):
    ax.axvline(j - 0.5, color="white", linewidth=0.8)

cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cbar.set_label("Scaled evidence strength")

ax.set_title("Ultra-strict evidence profile of prioritized targets")
ax.text(-0.14, 1.04, "B", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_11B_ultra_strict_evidence_heatmap")

# ============================================================
# 10. FIGURE C: ULTRA-STRICT PERMUTATION TEST
# ============================================================

fig, ax = plt.subplots(figsize=(5.7, 4.2))

ax.hist(
    null_means,
    bins=35,
    color=GRAY,
    edgecolor="white",
    alpha=0.9
)

ax.axvline(
    observed_mean,
    color=RED,
    linewidth=2.2
)

ax.text(
    0.04,
    0.95,
    f"Observed mean = {observed_mean:.2f}\nNull mean = {np.mean(null_means):.2f}\nEmpirical p = {ptxt(emp_p)}",
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=8,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.6)
)

ax.set_xlabel("Mean ultra-strict evidence count in random bridge-gene sets")
ax.set_ylabel("Random sets")
ax.set_title("Ultra-strict regulatory support is non-random")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(-0.14, 1.04, "C", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_11C_ultra_strict_permutation_test")

# ============================================================
# 11. FIGURE D: FOCUSED TIER 1 TARGETS
# ============================================================

tier_df = df[df["Priority_tier"] != "Background bridge gene"].copy()
tier_df = tier_df.sort_values(["Tier_order", "Final_priority_score"], ascending=[True, False]).head(16)
tier_df = tier_df.sort_values("Final_priority_score", ascending=True)

tier_colors = {
    "Tier 1: ultra-strict target": RED,
    "Tier 2: strict supported target": ORANGE,
    "Tier 3: regulatory-supported bridge gene": BLUE,
    "Context-only bridge gene": GRAY
}

fig, ax = plt.subplots(figsize=(6.5, 5.2))

y = np.arange(len(tier_df))
colors = [tier_colors.get(t, GRAY) for t in tier_df["Priority_tier"]]

ax.hlines(
    y=y,
    xmin=0,
    xmax=tier_df["Final_priority_score"],
    color=GRAY,
    linewidth=1.1
)

ax.scatter(
    tier_df["Final_priority_score"],
    y,
    s=60 + 35 * tier_df["Strict_orthogonal_count"],
    color=colors,
    edgecolor="black",
    linewidth=0.5,
    zorder=3
)

ax.set_yticks(y)
ax.set_yticklabels(tier_df["Gene"])

ax.set_xlabel("Final ultra-strict priority score")
ax.set_title("Focused final target tiers")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    0.02,
    0.04,
    "Red = Tier 1; point size = strict orthogonal support count",
    transform=ax.transAxes,
    fontsize=8,
    ha="left",
    va="bottom"
)

ax.text(-0.14, 1.04, "D", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top")

plt.tight_layout()
savefig(fig, "Fig_11D_ultra_strict_focused_tiers")

# ============================================================
# 12. COMBINED FIGURE
# ============================================================

fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.42)

# A
ax = fig.add_subplot(gs[0, 0])

for cat, sub in plot_all.groupby("Functional_category"):
    ax.scatter(
        sub["Bridge_score"],
        sub["Strict_orthogonal_score"],
        s=18 + 28 * sub["Context_count"],
        color=CATEGORY_COLORS.get(cat, GRAY),
        alpha=0.48,
        edgecolor="none"
    )

ax.scatter(
    tier1["Bridge_score"],
    tier1["Strict_orthogonal_score"],
    s=90,
    color=RED,
    edgecolor="black",
    linewidth=0.7,
    zorder=4
)

for _, row in tier1.iterrows():
    ax.text(
        row["Bridge_score"] + 0.012,
        row["Strict_orthogonal_score"] + 0.012,
        row["Gene"],
        fontsize=7.5
    )

ax.set_xlabel("Bridge strength")
ax.set_ylabel("Ultra-strict orthogonal support")
ax.set_title("Bridge strength vs strong regulatory/genomic support")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.14, 1.04, "A", transform=ax.transAxes, fontsize=14, fontweight="bold")

# B
ax = fig.add_subplot(gs[0, 1])

im = ax.imshow(
    heat.values,
    aspect="auto",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

ax.set_yticks(np.arange(heat.shape[0]))
ax.set_yticklabels(heat.index, fontsize=8)

ax.set_xticks(np.arange(len(heat_cols)))
ax.set_xticklabels(heat_labels, rotation=30, ha="right", fontsize=8)

for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        val = heat.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.3)

ax.set_title("Ultra-strict evidence profile")
ax.text(-0.14, 1.04, "B", transform=ax.transAxes, fontsize=14, fontweight="bold")

# C
ax = fig.add_subplot(gs[1, 0])

ax.hist(null_means, bins=35, color=GRAY, edgecolor="white", alpha=0.9)
ax.axvline(observed_mean, color=RED, linewidth=2.2)

ax.set_xlabel("Mean ultra-strict support count in random bridge sets")
ax.set_ylabel("Random sets")
ax.set_title("Permutation test")

ax.text(
    0.04,
    0.95,
    f"Observed = {observed_mean:.2f}\nNull = {np.mean(null_means):.2f}\nEmpirical p = {ptxt(emp_p)}",
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=8,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.6)
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.14, 1.04, "C", transform=ax.transAxes, fontsize=14, fontweight="bold")

# D
ax = fig.add_subplot(gs[1, 1])

y = np.arange(len(tier_df))
colors = [tier_colors.get(t, GRAY) for t in tier_df["Priority_tier"]]

ax.hlines(y=y, xmin=0, xmax=tier_df["Final_priority_score"], color=GRAY, linewidth=1.1)
ax.scatter(
    tier_df["Final_priority_score"],
    y,
    s=52 + 30 * tier_df["Strict_orthogonal_count"],
    color=colors,
    edgecolor="black",
    linewidth=0.5,
    zorder=3
)

ax.set_yticks(y)
ax.set_yticklabels(tier_df["Gene"], fontsize=8)
ax.set_xlabel("Final priority score")
ax.set_title("Focused target tiers")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(-0.14, 1.04, "D", transform=ax.transAxes, fontsize=14, fontweight="bold")

fig.savefig(FIG / "Fig_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT_combined.png", bbox_inches="tight")
fig.savefig(FIG / "Fig_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT_combined.pdf", bbox_inches="tight")
fig.savefig(FIG / "Fig_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT_combined.svg", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 13. WRITE INTERPRETATION
# ============================================================

with open(OUT / "layer11_ULTRA_STRICT_interpretation.txt", "w") as f:
    f.write("Layer 11: Ultra-strict orthogonal multiomics prioritization\n")
    f.write("==========================================================\n\n")
    f.write("This ultra-strict version is designed to produce a focused Tier 1 target set.\n")
    f.write("Only strong negative miRNA-gene correlations are counted as miRNA regulatory evidence.\n")
    f.write("CNV-expression evidence is retained as a bonus layer because previous analysis showed it was not broadly enriched.\n")
    f.write("Pathway and network evidence are treated as biological context, not sufficient alone for Tier 1 prioritization.\n\n")
    f.write(f"miRNA FDR cutoff: {MIRNA_FDR_CUTOFF}\n")
    f.write(f"miRNA rho cutoff: {MIRNA_RHO_CUTOFF}\n")
    f.write(f"Minimum strong negative miRNA edges: {MIRNA_MIN_EDGES}\n")
    f.write(f"Top bridge set size: {len(top_set)}\n")
    f.write(f"Bridge background size: {len(df)}\n")
    f.write(f"Observed mean ultra-strict orthogonal evidence count in top bridge genes: {observed_mean:.3f}\n")
    f.write(f"Permutation empirical p-value: {emp_p:.5f}\n")
    f.write(f"Tier 1 priority cutoff: {priority_cutoff:.5f}\n\n")
    f.write("Main files:\n")
    f.write(str(OUT / "layer11_ULTRA_STRICT_orthogonal_multiomics_ranking.csv") + "\n")
    f.write(str(OUT / "ULTRA_STRICT_orthogonal_evidence_enrichment_tests.csv") + "\n")
    f.write(str(FIG / "Fig_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT_combined.png") + "\n")

print("\nDONE: Layer 11 ULTRA-STRICT orthogonal multiomics")
print("Tables:", OUT)
print("Figures:", FIG)
print("\nUse main figure:")
print(FIG / "Fig_11_ORTHOGONAL_MULTIOMICS_ULTRA_STRICT_combined.png")

print("\nTier 1 focused targets:")
print(df[df["Priority_tier"] == "Tier 1: ultra-strict target"][[
    "Gene",
    "Priority_tier",
    "Strict_orthogonal_count",
    "Context_count",
    "Final_priority_score",
    "Functional_category",
    "miRNA_ultra_negative_edge_count",
    "miRNA_strongest_negative_r",
    "CNV_expression_rho",
    "CNV_FDR"
]].to_string(index=False))

print("\nUltra-strict prioritized targets:")
print(tier_df.sort_values("Final_priority_score", ascending=False)[[
    "Gene",
    "Priority_tier",
    "Strict_orthogonal_count",
    "Context_count",
    "Final_priority_score",
    "Functional_category"
]].to_string(index=False))

print("\nUltra-strict enrichment tests:")
print(enrich.to_string(index=False))

print("\nUltra-strict permutation summary:")
print(perm_summary.to_string(index=False))

