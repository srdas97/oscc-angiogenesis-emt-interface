#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr, kruskal
from statsmodels.stats.multitest import multipletests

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

ROOT = Path("results")
FIGROOT = ROOT / "final_figures"
ROOT.mkdir(exist_ok=True)
FIGROOT.mkdir(exist_ok=True)

# ============================================================
# INPUTS
# ============================================================

RNA_FILE = Path("data_processed_new/tcga_rna_oscc.csv")
SCORES_FILE = Path("results/step_3_program_scores/program_scores.csv")
CLIN_FILE = Path("data_processed_new/tcga_clinical_oscc.csv")

BRIDGE_TOP300 = Path("results/step_5_bridge_genes/top_300_bridge_genes.csv")
BRIDGE_STRICT = Path("results/step_5_bridge_genes/bridge_genes_filtered_strict.csv")
PATHWAY_FILE = Path("results/step_6_pathways/pathway_enrichment_results.csv")

CNV_ALL = Path("results/step_9_cnv/cnv_expression_associations.csv")
CNV_DRIVER = Path("results/step_9_cnv/cnv_relaxed_drivers.csv")

MIRNA_FILE = Path("results/step_8_mirna/mirna_bridge_correlations_FDR_fixed_named.csv")
METH_FILE = Path("results/final_figures/layer_10_better/Fig_10_discovery_pass_methylation_features.csv")

GEO_FILES = {
    "GSE30784": "data_raw/geo/processed/GSE30784_gene_expression.csv",
    "GSE41613": "data_raw/geo/processed/GSE41613_gene_expression.csv",
    "GSE37991": "data_raw/geo/processed/GSE37991_gene_expression.csv"
}

OTHER_CANCER_FILES = {
    "STAD": "data_raw/other_cancers/STAD.csv",
    "BRCA": "data_raw/other_cancers/BRCA.csv",
    "LUSC": "data_raw/other_cancers/LUSC.csv",
    "READ": "data_raw/other_cancers/READ.csv",
    "PAAD": "data_raw/other_cancers/PAAD.csv",
    "COAD": "data_raw/other_cancers/COAD.csv",
    "GBM":  "data_raw/other_cancers/GBM.csv",
    "LUAD": "data_raw/other_cancers/LUAD.csv"
}

CLINICAL_VARIABLES = [
    "hpv_status_by_p16_testing",
    "hpv_status_by_ish_testing",
    "anatomic_neoplasm_subdivision",
    "clinical_stage",
    "pathologic_stage",
    "tobacco_smoking_history",
    "alcohol_history_documented",
    "gender",
    "neoplasm_histologic_grade"
]

ANGIO_GENES = [
    "VEGFA", "KDR", "FLT1", "FLT4", "ANGPT1", "ANGPT2", "TEK",
    "PECAM1", "VWF", "CDH5", "ENG", "ESM1", "MCAM", "PDGFB"
]

EMT_GENES = [
    "VIM", "FN1", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2",
    "CDH2", "COL1A1", "COL1A2", "COL3A1", "MMP2", "MMP9", "SPARC"
]

TME_MODULES = {
    "T_cell_cytotoxicity": ["CD8A", "CD8B", "GZMB", "PRF1", "NKG7", "GNLY"],
    "Immune_checkpoint": ["PDCD1", "CTLA4", "LAG3", "TIGIT", "CD274", "HAVCR2"],
    "Macrophage_myeloid": ["CD68", "CD163", "MRC1", "CSF1R", "ITGAM"],
    "CAF_stromal": ["ACTA2", "FAP", "PDGFRB", "COL1A1", "COL1A2", "TAGLN"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "FLT1", "ENG", "CDH5"],
    "Hypoxia": ["VEGFA", "CA9", "SLC2A1", "LDHA", "ENO1", "PGK1"],
    "ECM_remodeling": ["COL1A1", "COL1A2", "COL3A1", "COL5A2", "MMP2", "LOXL2", "LOXL3", "VCAN", "SPARC"]
}

# ============================================================
# HELPERS
# ============================================================

def fdr(pvals):
    pvals = pd.Series(pvals, dtype=float)
    out = pd.Series(np.nan, index=pvals.index)
    mask = pvals.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(pvals.loc[mask], method="fdr_bh")[1]
    return out

def zscore_rows(mat):
    mat = mat.astype(float)
    return mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1).replace(0, np.nan), axis=0)

def module_score(expr, genes):
    found = [g for g in genes if g in expr.index]
    if len(found) == 0:
        return None, []
    z = zscore_rows(expr.loc[found])
    return z.mean(axis=0), found

def sample_to_patient(x):
    return str(x)[:12]

def savefig(fig, path):
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

def logrank_test(time, event, group):
    df = pd.DataFrame({"time": time, "event": event, "group": group}).dropna()
    groups = sorted(df["group"].unique())
    if len(groups) != 2:
        return np.nan

    g1, g2 = groups
    times = sorted(df.loc[df["event"] == 1, "time"].unique())

    O1 = E1 = V1 = 0.0

    for t in times:
        risk = df[df["time"] >= t]
        events = df[(df["time"] == t) & (df["event"] == 1)]

        n = len(risk)
        n1 = (risk["group"] == g1).sum()
        d = len(events)
        d1 = (events["group"] == g1).sum()

        if n <= 1:
            continue

        e1 = d * n1 / n
        v1 = (n1 * (n - n1) * d * (n - d)) / (n**2 * (n - 1))

        O1 += d1
        E1 += e1
        V1 += v1

    if V1 <= 0:
        return np.nan

    from scipy.stats import chi2
    chi = (O1 - E1) ** 2 / V1
    return chi2.sf(chi, 1)

def km_curve(df):
    df = df.sort_values("time")
    s = 1.0
    times, probs = [0], [1.0]
    n_risk = len(df)

    for t, sub in df.groupby("time"):
        d = sub["event"].sum()
        c = len(sub) - d
        if n_risk > 0:
            s *= (1 - d / n_risk)
        times.append(t)
        probs.append(s)
        n_risk -= (d + c)

    return np.array(times), np.array(probs)

# ============================================================
# LOAD DATA
# ============================================================

print("Loading core data...")

rna = pd.read_csv(RNA_FILE, index_col=0)
scores = pd.read_csv(SCORES_FILE, index_col=0)
bridge = pd.read_csv(BRIDGE_TOP300)
strict = pd.read_csv(BRIDGE_STRICT)

if "Gene" not in bridge.columns:
    bridge.rename(columns={bridge.columns[0]: "Gene"}, inplace=True)
if "Gene" not in strict.columns:
    strict.rename(columns={strict.columns[0]: "Gene"}, inplace=True)

bridge["Gene"] = bridge["Gene"].astype(str)
strict["Gene"] = strict["Gene"].astype(str)

if "Mean_abs_r" not in bridge.columns:
    bridge["Mean_abs_r"] = bridge[["Angio_r", "EMT_r"]].abs().mean(axis=1)

common = rna.columns.intersection(scores.index)
rna = rna[common]
scores = scores.loc[common]

print("RNA:", rna.shape)
print("Scores:", scores.shape)

# ============================================================
# LAYER 11 — MULTIOMICS PRIORITIZATION
# ============================================================

print("\n===== LAYER 11: MULTIOMICS PRIORITIZATION =====")

OUT11 = ROOT / "step_11_REAL_multiomics"
FIG11 = FIGROOT / "layer_11_REAL_multiomics"
OUT11.mkdir(parents=True, exist_ok=True)
FIG11.mkdir(parents=True, exist_ok=True)

cnv_all = pd.read_csv(CNV_ALL)
cnv_driver = pd.read_csv(CNV_DRIVER)
cnv_all["Gene"] = cnv_all["Gene"].astype(str)
cnv_driver["Gene"] = cnv_driver["Gene"].astype(str)
cnv_driver_genes = set(cnv_driver["Gene"])

cnv_keep = ["Gene", "CNV_expression_rho", "pvalue", "FDR", "Amplification_frequency", "Deletion_frequency", "n_samples"]
cnv_small = cnv_all[[c for c in cnv_keep if c in cnv_all.columns]].drop_duplicates("Gene")
cnv_small["CNV_evidence"] = cnv_small["Gene"].isin(cnv_driver_genes).astype(int)

mirna = pd.read_csv(MIRNA_FILE)
mirna["Gene"] = mirna["Gene"].astype(str)
mirna_sig = mirna.dropna(subset=["Spearman_r", "FDR"]).copy()
mirna_sig = mirna_sig[mirna_sig["FDR"] < 0.05]
mirna_sig["abs_r"] = mirna_sig["Spearman_r"].abs()

mirna_gene = mirna_sig.groupby("Gene").agg(
    miRNA_edge_count=("miRNA", "count"),
    max_abs_miRNA_gene_r=("abs_r", "max")
).reset_index()
mirna_gene["miRNA_evidence"] = 1

pathway = pd.read_csv(PATHWAY_FILE)
path_rows = []
for _, row in pathway.iterrows():
    if pd.isna(row["Adjusted P-value"]) or row["Adjusted P-value"] >= 0.05:
        continue
    genes = [g.strip() for g in str(row["Genes"]).replace(",", ";").split(";") if g.strip()]
    for g in genes:
        path_rows.append({"Gene": g, "Pathway": row["Term"], "Pathway_FDR": row["Adjusted P-value"]})
path_long = pd.DataFrame(path_rows)
path_gene = path_long.groupby("Gene").agg(
    enriched_pathway_count=("Pathway", "count"),
    best_pathway_FDR=("Pathway_FDR", "min")
).reset_index()
path_gene["Pathway_evidence"] = 1

base = bridge.copy()
base["Bridge_evidence"] = 1
base["Strict_bridge_evidence"] = base["Gene"].isin(set(strict["Gene"])).astype(int)
base["Bridge_rank"] = np.arange(1, len(base) + 1)

integrated = base.merge(cnv_small, on="Gene", how="left")
integrated = integrated.merge(mirna_gene, on="Gene", how="left")
integrated = integrated.merge(path_gene, on="Gene", how="left")

for c in ["CNV_evidence", "miRNA_evidence", "Pathway_evidence"]:
    integrated[c] = integrated[c].fillna(0).astype(int)

for c in ["miRNA_edge_count", "enriched_pathway_count"]:
    integrated[c] = integrated[c].fillna(0)

integrated["Evidence_count"] = integrated[
    ["Bridge_evidence", "Strict_bridge_evidence", "CNV_evidence", "miRNA_evidence", "Pathway_evidence"]
].sum(axis=1)

integrated["Final_priority_score"] = (
    2.0 * integrated["Strict_bridge_evidence"] +
    1.5 * integrated["Bridge_evidence"] +
    1.5 * integrated["Pathway_evidence"] +
    1.5 * integrated["CNV_evidence"] +
    1.0 * integrated["miRNA_evidence"] +
    integrated["Mean_abs_r"] +
    0.05 * np.log1p(integrated["miRNA_edge_count"]) +
    0.03 * np.log1p(integrated["enriched_pathway_count"])
)

integrated["Priority_class"] = np.where(
    (integrated["CNV_evidence"] == 1) & (integrated["Final_priority_score"] >= 6),
    "Tier 1: multiomics-supported",
    np.where(integrated["Final_priority_score"] >= 5,
             "Tier 2: bridge+pathway",
             "Tier 3: bridge-supported")
)

integrated = integrated.sort_values("Final_priority_score", ascending=False)
integrated["Final_rank"] = np.arange(1, len(integrated) + 1)
integrated.to_csv(OUT11 / "layer_11_integrated_target_ranking.csv", index=False)
integrated.head(50).to_csv(OUT11 / "layer_11_top50_targets.csv", index=False)

top20 = integrated.head(20).sort_values("Final_priority_score", ascending=True)

fig, ax = plt.subplots(figsize=(6.5, 5.8))
ax.barh(top20["Gene"], top20["Final_priority_score"])
ax.set_xlabel("Final priority score")
ax.set_title("Top multiomics-prioritized bridge genes")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG11 / "Fig_11A_top_multiomics_targets")

heat_cols = ["Strict_bridge_evidence", "Bridge_evidence", "Pathway_evidence", "CNV_evidence", "miRNA_evidence"]
heat_labels = ["Strict\nbridge", "Top300\nbridge", "Pathway", "CNV", "miRNA"]
heat_df = integrated.head(25)

fig, ax = plt.subplots(figsize=(5.8, 7.0))
ax.imshow(heat_df[heat_cols].values, aspect="auto", vmin=0, vmax=1)
ax.set_yticks(np.arange(len(heat_df)))
ax.set_yticklabels(heat_df["Gene"])
ax.set_xticks(np.arange(len(heat_cols)))
ax.set_xticklabels(heat_labels)
ax.set_title("Evidence matrix")
for i in range(len(heat_df)+1):
    ax.axhline(i-0.5, color="white", lw=0.7)
for j in range(len(heat_cols)+1):
    ax.axvline(j-0.5, color="white", lw=0.7)
savefig(fig, FIG11 / "Fig_11B_evidence_matrix")

print("Layer 11 complete.")

# ============================================================
# LAYER 12 — TME MODULES
# ============================================================

print("\n===== LAYER 12: TME MODULES =====")

OUT12 = ROOT / "step_12_REAL_tme"
FIG12 = FIGROOT / "layer_12_REAL_tme"
OUT12.mkdir(parents=True, exist_ok=True)
FIG12.mkdir(parents=True, exist_ok=True)

rows = []
module_scores = pd.DataFrame(index=scores.index)

for module, genes in TME_MODULES.items():
    sc, found = module_score(rna, genes)
    if sc is None:
        continue
    module_scores[module] = sc.loc[scores.index]
    rho, p = spearmanr(module_scores[module], scores["Interface_score"])
    rows.append({"Module": module, "Genes_found": len(found), "Genes_used": ";".join(found), "rho": rho, "pvalue": p})

tme = pd.DataFrame(rows)
tme["FDR"] = fdr(tme["pvalue"])
tme = tme.sort_values("rho", ascending=False)
tme.to_csv(OUT12 / "tme_interface_correlations.csv", index=False)
module_scores.to_csv(OUT12 / "tme_module_scores.csv")

plot = tme.sort_values("rho", ascending=True)

fig, ax = plt.subplots(figsize=(6.2, 4.8))
ax.barh(plot["Module"], plot["rho"])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Spearman correlation with interface score")
ax.set_title("TME modules linked to Angio–EMT interface")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG12 / "Fig_12_tme_interface_correlations")

print("Layer 12 complete.")

# ============================================================
# LAYER 13 — CLINICAL SUBTYPE
# ============================================================

print("\n===== LAYER 13: CLINICAL SUBTYPE =====")

OUT13 = ROOT / "step_13_REAL_clinical_subtype"
FIG13 = FIGROOT / "layer_13_REAL_clinical_subtype"
OUT13.mkdir(parents=True, exist_ok=True)
FIG13.mkdir(parents=True, exist_ok=True)

clin = pd.read_csv(CLIN_FILE)
id_col = "bcr_patient_barcode" if "bcr_patient_barcode" in clin.columns else clin.columns[0]
clin["_patient"] = clin[id_col].astype(str).str[:12]

score_pat = scores.copy()
score_pat["_patient"] = [sample_to_patient(x) for x in score_pat.index]
merged = score_pat.merge(clin, on="_patient", how="left")

clin_rows = []
for var in CLINICAL_VARIABLES:
    if var not in merged.columns:
        continue
    tmp = merged[["Interface_score", var]].dropna()
    groups = []
    labels = []
    for label, sub in tmp.groupby(var):
        if len(sub) >= 5:
            groups.append(sub["Interface_score"].values)
            labels.append(str(label))
    if len(groups) < 2:
        continue
    stat, p = kruskal(*groups)
    clin_rows.append({"Variable": var, "n_groups": len(groups), "groups": ";".join(labels), "pvalue": p, "n": len(tmp)})

clin_assoc = pd.DataFrame(clin_rows)
clin_assoc["FDR"] = fdr(clin_assoc["pvalue"])
clin_assoc = clin_assoc.sort_values("pvalue")
clin_assoc.to_csv(OUT13 / "clinical_subtype_interface_associations.csv", index=False)

if len(clin_assoc) > 0:
    topvar = clin_assoc.iloc[0]["Variable"]
    tmp = merged[["Interface_score", topvar]].dropna()
    valid = tmp[topvar].value_counts()
    valid = valid[valid >= 5].index
    tmp = tmp[tmp[topvar].isin(valid)]
    order = tmp.groupby(topvar)["Interface_score"].median().sort_values().index

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.boxplot([tmp.loc[tmp[topvar] == x, "Interface_score"] for x in order],
               labels=[str(x)[:24] for x in order],
               showfliers=False)
    ax.set_ylabel("Interface score")
    ax.set_title(f"Interface score by {topvar}")
    ax.tick_params(axis="x", rotation=35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    savefig(fig, FIG13 / "Fig_13_top_clinical_subtype")

print("Layer 13 complete.")

# ============================================================
# LAYER 14 — MECHANISTIC MODEL
# ============================================================

print("\n===== LAYER 14: MECHANISTIC MODEL =====")

OUT14 = ROOT / "step_14_REAL_mechanistic_model"
FIG14 = FIGROOT / "layer_14_REAL_mechanistic_model"
OUT14.mkdir(parents=True, exist_ok=True)
FIG14.mkdir(parents=True, exist_ok=True)

mech_rows = []
for gene in integrated.head(30)["Gene"]:
    if gene not in rna.index:
        continue
    x = rna.loc[gene]
    y = scores["Interface_score"]
    rho, p = spearmanr(x, y)

    row = integrated[integrated["Gene"] == gene].iloc[0]
    mech_rows.append({
        "Gene": gene,
        "Gene_interface_rho": rho,
        "Gene_interface_p": p,
        "CNV_evidence": row["CNV_evidence"],
        "miRNA_evidence": row["miRNA_evidence"],
        "Pathway_evidence": row["Pathway_evidence"],
        "Final_priority_score": row["Final_priority_score"]
    })

mech = pd.DataFrame(mech_rows)
mech["Gene_interface_FDR"] = fdr(mech["Gene_interface_p"])
mech = mech.sort_values("Final_priority_score", ascending=False)
mech.to_csv(OUT14 / "mechanistic_support_table.csv", index=False)

plot = mech.head(15).sort_values("Final_priority_score", ascending=True)

fig, ax = plt.subplots(figsize=(6.3, 5.2))
ax.barh(plot["Gene"], plot["Final_priority_score"])
ax.set_xlabel("Mechanistic support score")
ax.set_title("Mechanistic support for prioritized bridge genes")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG14 / "Fig_14_mechanistic_support")

print("Layer 14 complete.")

# ============================================================
# LAYER 15 — GEO VALIDATION
# ============================================================

print("\n===== LAYER 15: GEO VALIDATION =====")

OUT15 = ROOT / "step_15_REAL_geo_validation"
FIG15 = FIGROOT / "layer_15_REAL_geo_validation"
OUT15.mkdir(parents=True, exist_ok=True)
FIG15.mkdir(parents=True, exist_ok=True)

geo_rows = []
geo_scores_all = {}

for name, fp in GEO_FILES.items():
    mat = pd.read_csv(fp, index_col=0)
    mat.index = mat.index.astype(str)

    a, afound = module_score(mat, ANGIO_GENES)
    e, efound = module_score(mat, EMT_GENES)

    rho, p = spearmanr(a, e)

    geo_rows.append({
        "Dataset": name,
        "Samples": mat.shape[1],
        "Angio_genes_found": len(afound),
        "EMT_genes_found": len(efound),
        "Angio_EMT_rho": rho,
        "pvalue": p
    })

    geo_scores_all[name] = pd.DataFrame({"Angiogenesis_score": a, "EMT_score": e})

geo_val = pd.DataFrame(geo_rows)
geo_val["FDR"] = fdr(geo_val["pvalue"])
geo_val.to_csv(OUT15 / "geo_validation_summary.csv", index=False)

plot = geo_val.sort_values("Angio_EMT_rho", ascending=True)

fig, ax = plt.subplots(figsize=(5.8, 4.0))
ax.barh(plot["Dataset"], plot["Angio_EMT_rho"])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Angio–EMT Spearman correlation")
ax.set_title("GEO validation of Angio–EMT coupling")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG15 / "Fig_15_geo_validation_barplot")

print("Layer 15 complete.")

# ============================================================
# LAYER 16 — BOOTSTRAP ROBUSTNESS
# ============================================================

print("\n===== LAYER 16: BOOTSTRAP =====")

OUT16 = ROOT / "step_16_REAL_bootstrap"
FIG16 = FIGROOT / "layer_16_REAL_bootstrap"
OUT16.mkdir(parents=True, exist_ok=True)
FIG16.mkdir(parents=True, exist_ok=True)

base = scores[["Angiogenesis_score", "EMT_score"]].dropna()
rng = np.random.default_rng(7)
vals = []
for i in range(1000):
    idx = rng.choice(base.index, size=int(0.8 * len(base)), replace=True)
    sub = base.loc[idx]
    rho, p = spearmanr(sub["Angiogenesis_score"], sub["EMT_score"])
    vals.append({"iteration": i+1, "rho": rho})

boot = pd.DataFrame(vals)
boot.to_csv(OUT16 / "bootstrap_angio_emt_rhos.csv", index=False)

summary16 = pd.DataFrame({
    "Metric": ["mean", "median", "CI_2.5", "CI_97.5"],
    "rho": [boot["rho"].mean(), boot["rho"].median(), boot["rho"].quantile(0.025), boot["rho"].quantile(0.975)]
})
summary16.to_csv(OUT16 / "bootstrap_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(5.2, 4.0))
ax.hist(boot["rho"], bins=30, alpha=0.85)
ax.axvline(boot["rho"].median(), color="black", lw=1)
ax.set_xlabel("Bootstrap Spearman rho")
ax.set_ylabel("Frequency")
ax.set_title("Bootstrap stability of Angio–EMT coupling")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG16 / "Fig_16_bootstrap_stability")

print("Layer 16 complete.")

# ============================================================
# LAYER 17 — NETWORK
# ============================================================

print("\n===== LAYER 17: NETWORK =====")

OUT17 = ROOT / "step_17_REAL_network"
FIG17 = FIGROOT / "layer_17_REAL_network"
OUT17.mkdir(parents=True, exist_ok=True)
FIG17.mkdir(parents=True, exist_ok=True)

genes = [g for g in bridge.head(75)["Gene"].astype(str) if g in rna.index]
expr = rna.loc[genes].T

edges = []
for i, g1 in enumerate(genes):
    for g2 in genes[i+1:]:
        rho, p = spearmanr(expr[g1], expr[g2])
        if abs(rho) >= 0.60:
            edges.append({"Source": g1, "Target": g2, "rho": rho, "pvalue": p})

edges = pd.DataFrame(edges)
if len(edges) > 0:
    edges["FDR"] = fdr(edges["pvalue"])

degree = {g: 0 for g in genes}
for _, r in edges.iterrows():
    degree[r["Source"]] += 1
    degree[r["Target"]] += 1

nodes = pd.DataFrame({"Gene": list(degree.keys()), "Network_degree": list(degree.values())})
nodes = nodes.merge(bridge[["Gene", "Mean_abs_r"]], on="Gene", how="left")
nodes = nodes.sort_values("Network_degree", ascending=False)

edges.to_csv(OUT17 / "bridge_network_edges.csv", index=False)
nodes.to_csv(OUT17 / "bridge_network_nodes.csv", index=False)

plot = nodes.head(20).sort_values("Network_degree", ascending=True)

fig, ax = plt.subplots(figsize=(6.2, 5.3))
ax.barh(plot["Gene"], plot["Network_degree"])
ax.set_xlabel("Network degree")
ax.set_title("Bridge-gene coexpression hubs")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG17 / "Fig_17_network_hubs")

print("Layer 17 complete.")

# ============================================================
# LAYER 18 — FINAL RANKING
# ============================================================

print("\n===== LAYER 18: FINAL RANKING =====")

OUT18 = ROOT / "step_18_REAL_final_ranking"
FIG18 = FIGROOT / "layer_18_REAL_final_ranking"
OUT18.mkdir(parents=True, exist_ok=True)
FIG18.mkdir(parents=True, exist_ok=True)

final = integrated.merge(nodes[["Gene", "Network_degree"]], on="Gene", how="left")
final["Network_degree"] = final["Network_degree"].fillna(0)
final["Final_rank_score"] = final["Final_priority_score"] + 0.05*np.log1p(final["Network_degree"])
final = final.sort_values("Final_rank_score", ascending=False)
final["Final_rank"] = np.arange(1, len(final)+1)

final.to_csv(OUT18 / "final_integrated_target_ranking.csv", index=False)
final.head(50).to_csv(OUT18 / "final_top50_targets.csv", index=False)

plot = final.head(25).sort_values("Final_rank_score", ascending=True)

fig, ax = plt.subplots(figsize=(6.5, 6.0))
ax.barh(plot["Gene"], plot["Final_rank_score"])
ax.set_xlabel("Final integrated rank score")
ax.set_title("Final prioritized Angio–EMT targets")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG18 / "Fig_18_final_target_ranking")

print("Layer 18 complete.")

# ============================================================
# LAYER 19 — SURVIVAL
# ============================================================

print("\n===== LAYER 19: SURVIVAL =====")

OUT19 = ROOT / "step_19_REAL_survival"
FIG19 = FIGROOT / "layer_19_REAL_survival"
OUT19.mkdir(parents=True, exist_ok=True)
FIG19.mkdir(parents=True, exist_ok=True)

surv_data = merged.copy()

surv_data["days_to_death_num"] = pd.to_numeric(surv_data["days_to_death"], errors="coerce")
surv_data["days_to_last_followup_num"] = pd.to_numeric(surv_data["days_to_last_followup"], errors="coerce")

surv_data["time"] = surv_data["days_to_death_num"].fillna(surv_data["days_to_last_followup_num"])
surv_data["event"] = surv_data["days_to_death_num"].notna().astype(int)

surv = surv_data[["Interface_score", "time", "event"]].dropna()
surv = surv[surv["time"] > 0]
surv["Interface_group"] = np.where(
    surv["Interface_score"] >= surv["Interface_score"].median(),
    "High interface",
    "Low interface"
)

p_lr = logrank_test(surv["time"], surv["event"], surv["Interface_group"])

surv.to_csv(OUT19 / "interface_survival_table.csv", index=False)
pd.DataFrame({"logrank_pvalue": [p_lr], "n": [len(surv)]}).to_csv(OUT19 / "survival_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for grp, sub in surv.groupby("Interface_group"):
    t, sprob = km_curve(sub)
    ax.step(t, sprob, where="post", label=f"{grp}, n={len(sub)}")
ax.set_xlabel("Days")
ax.set_ylabel("Survival probability")
ax.set_title(f"Interface score survival association\nlog-rank p={p_lr:.2e}")
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG19 / "Fig_19_interface_survival")

print("Layer 19 complete.")

# ============================================================
# LAYER 20 — CROSS-CANCER + GEO CROSS-COHORT
# ============================================================

print("\n===== LAYER 20: CROSS-CANCER / CROSS-COHORT =====")

OUT20 = ROOT / "step_20_REAL_cross_cancer"
FIG20 = FIGROOT / "layer_20_REAL_cross_cancer"
OUT20.mkdir(parents=True, exist_ok=True)
FIG20.mkdir(parents=True, exist_ok=True)

rows = []

rho_tcga, p_tcga = spearmanr(scores["Angiogenesis_score"], scores["EMT_score"])
rows.append({"Dataset": "TCGA_OSCC", "Type": "TCGA_OSCC", "Samples": len(scores), "Angio_EMT_rho": rho_tcga, "pvalue": p_tcga})

for name, fp in GEO_FILES.items():
    mat = pd.read_csv(fp, index_col=0)
    a, afound = module_score(mat, ANGIO_GENES)
    e, efound = module_score(mat, EMT_GENES)
    rho, p = spearmanr(a, e)
    rows.append({"Dataset": name, "Type": "GEO_OSCC", "Samples": mat.shape[1], "Angio_EMT_rho": rho, "pvalue": p})

for name, fp in OTHER_CANCER_FILES.items():
    mat = pd.read_csv(fp, index_col=0)
    a, afound = module_score(mat, ANGIO_GENES)
    e, efound = module_score(mat, EMT_GENES)
    rho, p = spearmanr(a, e)
    rows.append({"Dataset": name, "Type": "TCGA_other_cancer", "Samples": mat.shape[1], "Angio_EMT_rho": rho, "pvalue": p})

cross = pd.DataFrame(rows)
cross["FDR"] = fdr(cross["pvalue"])
cross = cross.sort_values("Angio_EMT_rho", ascending=False)
cross.to_csv(OUT20 / "cross_cancer_cross_cohort_angio_emt.csv", index=False)

plot = cross.sort_values("Angio_EMT_rho", ascending=True)

fig, ax = plt.subplots(figsize=(6.5, 5.0))
ax.barh(plot["Dataset"], plot["Angio_EMT_rho"])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Angio–EMT Spearman correlation")
ax.set_title("Cross-cancer and cross-cohort Angio–EMT coupling")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
savefig(fig, FIG20 / "Fig_20_cross_cancer_cross_cohort_coupling")

print("Layer 20 complete.")

# ============================================================
# SUMMARY
# ============================================================

summary = pd.DataFrame({
    "Layer": [
        "11_multiomics",
        "12_TME",
        "13_clinical_subtype",
        "14_mechanistic_model",
        "15_GEO_validation",
        "16_bootstrap",
        "17_network",
        "18_final_ranking",
        "19_survival",
        "20_cross_cancer_cross_cohort"
    ],
    "Status": ["complete"] * 10
})

summary.to_csv(ROOT / "layers_11_20_REAL_STRONG_summary.csv", index=False)

print("\n======================================")
print("REAL STRONG LAYERS 11–20 COMPLETE")
print("======================================")
print(summary.to_string(index=False))

print("\nKey figures:")
for p in [
    FIG11 / "Fig_11A_top_multiomics_targets.png",
    FIG11 / "Fig_11B_evidence_matrix.png",
    FIG12 / "Fig_12_tme_interface_correlations.png",
    FIG13 / "Fig_13_top_clinical_subtype.png",
    FIG14 / "Fig_14_mechanistic_support.png",
    FIG15 / "Fig_15_geo_validation_barplot.png",
    FIG16 / "Fig_16_bootstrap_stability.png",
    FIG17 / "Fig_17_network_hubs.png",
    FIG18 / "Fig_18_final_target_ranking.png",
    FIG19 / "Fig_19_interface_survival.png",
    FIG20 / "Fig_20_cross_cancer_cross_cohort_coupling.png"
]:
    print(p)
PY
