#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
OUT = ROOT / "figures" / "paper1_individual_panels_v2" / "Figure10"

SELECTED = OUT / "Figure10_selected_candidates.csv"
CNV = TABLES / "cnv_expression_associations.csv"
MIRNA = TABLES / "mirna_gene_level_summary.csv"
METH = V2 / "methylation_regulatory_gene_summary.csv"

OUT.mkdir(parents=True, exist_ok=True)

PURPLE = "#7A5195"
GREEN = "#74C476"
GREY = "#BDBDBD"
DARK = "#2F2F2F"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def as_bool(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true","1","yes","y","t"])

def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=.9, length=4)

def save(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png)
    print("Saved:", pdf)

def pct_supported(values, support):
    x = pd.to_numeric(values, errors="coerce")
    p = x.rank(pct=True, method="average").fillna(0)
    p.loc[~support] = 0
    return p

d = pd.read_csv(SELECTED, low_memory=False)

drop_cols = [
    "CNV_support", "CNV_RNA_rho",
    "Methylation_support", "Methylation_strength",
    "miRNA_support", "miRNA_inverse_rho", "miRNA_strength",
    "Best_miRNA", "Regulatory_layer_count",
]
d = d.drop(columns=[c for c in drop_cols if c in d.columns], errors="ignore")

cnv = pd.read_csv(CNV, low_memory=False)[
    ["Gene", "CNV_expression_rho", "FDR", "CNV_support"]
].copy()
cnv = cnv.rename(columns={"FDR":"CNV_FDR","CNV_support":"CNV_support_refined"})
cnv["CNV_support_refined"] = as_bool(cnv["CNV_support_refined"])
d = d.merge(cnv.drop_duplicates("Gene"), on="Gene", how="left")

mir = pd.read_csv(MIRNA, low_memory=False)[[
    "Gene",
    "miRNA_gene_support",
    "miRNA_gene_support_strong_evidence",
    "Best_inverse_rho",
    "Best_inverse_FDR",
    "Best_supporting_miRNA",
    "Primary_regulatory_pair_count",
    "Strong_evidence_regulatory_pair_count",
]].copy()
mir = mir.rename(columns={
    "miRNA_gene_support":"miRNA_primary_support",
    "miRNA_gene_support_strong_evidence":"miRNA_strong_support",
})
mir["miRNA_primary_support"] = as_bool(mir["miRNA_primary_support"])
mir["miRNA_strong_support"] = as_bool(mir["miRNA_strong_support"])
d = d.merge(mir.drop_duplicates("Gene"), on="Gene", how="left")

meth = pd.read_csv(METH, low_memory=False)[[
    "Gene",
    "Regulatory_methylation_support",
    "Best_regulatory_strength",
    "Best_CpG",
    "Best_CpG_Interface_rho",
    "Best_Meth_RNA_rho",
    "Best_Meth_RNA_FDR",
]].copy()
meth = meth.rename(columns={
    "Regulatory_methylation_support":"Canonical_methylation_support"
})
meth["Canonical_methylation_support"] = as_bool(meth["Canonical_methylation_support"])
# Remove older methylation fields already carried in from the first Figure10 table.
# This prevents pandas from creating Best_CpG_x / Best_CpG_y suffixes.
_old_meth_cols = [
    "Canonical_methylation_support",
    "Best_regulatory_strength",
    "Best_CpG",
    "Best_CpG_Interface_rho",
    "Best_Meth_RNA_rho",
    "Best_Meth_RNA_FDR",
]
d = d.drop(columns=[c for c in _old_meth_cols if c in d.columns], errors="ignore")

d = d.merge(meth.drop_duplicates("Gene"), on="Gene", how="left")

d["CNV_support_refined"] = d["CNV_support_refined"].fillna(False).astype(bool)
d["miRNA_primary_support"] = d["miRNA_primary_support"].fillna(False).astype(bool)
d["miRNA_strong_support"] = d["miRNA_strong_support"].fillna(False).astype(bool)
d["Canonical_methylation_support"] = d["Canonical_methylation_support"].fillna(False).astype(bool)

d["Regulatory_layer_count_refined"] = (
    d["CNV_support_refined"].astype(int)
    + d["miRNA_primary_support"].astype(int)
    + d["Canonical_methylation_support"].astype(int)
)
d["Core_three_layer_candidate"] = (
    d["CNV_support_refined"]
    & d["miRNA_primary_support"]
    & d["Canonical_methylation_support"]
)
d["Strong_experimental_miRNA_candidate"] = d["miRNA_strong_support"]

d.to_csv(OUT / "Figure10_selected_candidates_refined_regulatory.csv", index=False)

core = d.loc[d["Core_three_layer_candidate"], "Gene"].tolist()
strong = d.loc[d["miRNA_strong_support"], "Gene"].tolist()

report = [
    "FIGURE 10 — REFINED REGULATORY DEFINITIONS",
    "==========================================",
    "",
    "CNV: official CNV_support flag from cnv_expression_associations.csv",
    "miRNA primary: official miRNA_gene_support (FDR-significant inverse support)",
    "miRNA strong experimental: official miRNA_gene_support_strong_evidence",
    "Methylation: publication-v2 canonical promoter-regulatory support only",
    "",
    f"Selected genes: {len(d)}",
    f"CNV-supported: {int(d['CNV_support_refined'].sum())}",
    f"Primary miRNA-supported: {int(d['miRNA_primary_support'].sum())}",
    f"Strong experimental miRNA-supported: {int(d['miRNA_strong_support'].sum())}",
    f"Canonical promoter-methylation-supported: {int(d['Canonical_methylation_support'].sum())}",
    f"Three-regulatory-modality core genes: {len(core)}",
    "Core genes: " + (", ".join(core) if core else "None"),
    "Strong experimental miRNA genes among selected: " + (
        ", ".join(strong) if strong else "None"
    ),
]
(OUT / "Figure10_regulatory_definition_audit.txt").write_text("\n".join(report), encoding="utf-8")

print("\n".join(report))
print("\nREFINED SELECTED-CANDIDATE TABLE")
showcols = [
    "Gene","CNV_support_refined","CNV_expression_rho","CNV_FDR",
    "miRNA_primary_support","Best_inverse_rho","Best_inverse_FDR",
    "Best_supporting_miRNA","miRNA_strong_support",
    "Canonical_methylation_support","Best_regulatory_strength",
    "Best_CpG","Regulatory_layer_count_refined","Core_three_layer_candidate",
]
print(d[showcols].to_string(index=False))

# Fig10E refined regulatory matrix
z = d.copy()
z["CNV_strength"] = pd.to_numeric(z["CNV_expression_rho"], errors="coerce").clip(lower=0)
z["miRNA_strength"] = (-pd.to_numeric(z["Best_inverse_rho"], errors="coerce")).clip(lower=0)
z["Meth_strength"] = pd.to_numeric(z["Best_regulatory_strength"], errors="coerce").fillna(0)

z["CNV_pct"] = pct_supported(z["CNV_strength"], z["CNV_support_refined"])
z["miRNA_pct"] = pct_supported(z["miRNA_strength"], z["miRNA_primary_support"])
z["Meth_pct"] = pct_supported(z["Meth_strength"], z["Canonical_methylation_support"])

z = z.sort_values(
    ["Regulatory_layer_count_refined","Canonical_methylation_support","joint_ordered_shift"],
    ascending=[False,False,False]
).reset_index(drop=True)

mat = z[["CNV_pct","miRNA_pct","Meth_pct"]].to_numpy(float)

fig, ax = plt.subplots(figsize=(7.3, 7.2))
im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=1)
ax.set_yticks(np.arange(len(z)), labels=z["Gene"], fontsize=11)
ax.set_xticks(
    np.arange(3),
    labels=["CNV→RNA\n(FDR-supported)",
            "Inverse miRNA→RNA\n(FDR-supported)",
            "Canonical promoter\nmethylation"],
    fontsize=10
)
ax.set_title("Refined regulatory evidence for candidate Angio–EMT genes")

for i, (_, r) in enumerate(z.iterrows()):
    vals = [r["CNV_expression_rho"], r["Best_inverse_rho"], r["Best_regulatory_strength"]]
    supports = [r["CNV_support_refined"], r["miRNA_primary_support"], r["Canonical_methylation_support"]]
    for j, (v, supported) in enumerate(zip(vals, supports)):
        text = f"{float(v):.2f}" if supported and pd.notna(v) else "—"
        color = "white" if mat[i,j] >= .55 else "black"
        ax.text(j, i, text, ha="center", va="center", fontsize=10,
                color=color, fontweight="bold" if supported else "normal")

cb = fig.colorbar(im, ax=ax, pad=.02)
cb.set_label("Within-selected-set supported-effect percentile", fontsize=11)
ax.text(
    0.0, -0.14,
    "Cell values: CNV ρ | inverse miRNA ρ | promoter-regulatory strength. "
    "Strong experimental miRNA support is tracked separately.",
    transform=ax.transAxes, fontsize=9.5
)
fig.subplots_adjust(left=.22, right=.93, top=.90, bottom=.20)
save(fig, "Fig10E_candidate_regulatory_matrix_REFINED")

# Fig10F integrated landscape
x = pd.to_numeric(d["joint_ordered_shift"], errors="coerce")
y = pd.to_numeric(d["TME_residual_min_dual_rho"], errors="coerce")
ext = pd.to_numeric(d["External_min_dual_rho"], errors="coerce").clip(lower=0)
size = 70 + 300 * ext / ext.max() if ext.notna().any() and ext.max() > 0 else np.repeat(90, len(d))

fig, ax = plt.subplots(figsize=(7.3, 6.5))
clean_ax(ax)
sc = ax.scatter(
    x, y, s=size, c=d["Regulatory_layer_count_refined"],
    cmap="viridis", vmin=1, vmax=3, alpha=.84,
    edgecolor="black", linewidth=.45
)
ax.axhline(.20, linestyle="--", linewidth=1, color=DARK)

for _, r in d.iterrows():
    label = ("★ " if r["Core_three_layer_candidate"] else "") + r["Gene"]
    ax.annotate(
        label,
        (r["joint_ordered_shift"], r["TME_residual_min_dual_rho"]),
        xytext=(4,4), textcoords="offset points", fontsize=10,
        fontweight="bold" if r["Core_three_layer_candidate"] else "normal"
    )

ax.set_xlabel("Joint ordered disease-state shift\nmin(Normal→Dysplasia, Dysplasia→OSCC)")
ax.set_ylabel("TME-residual min dual ρ")
ax.set_title("Candidate convergence across disease state, TME robustness and refined regulation")
cb = fig.colorbar(sc, ax=ax, pad=.02, ticks=[1,2,3])
cb.set_label("Refined regulatory modalities\n(CNV, primary miRNA, canonical methylation)", fontsize=10.5)
ax.text(
    .03, .03,
    "Point size ∝ independent GSE30784 dual-program effect\n"
    "★ = support from all three refined regulatory modalities",
    transform=ax.transAxes, fontsize=9.5
)
save(fig, "Fig10F_candidate_integrated_landscape_REFINED")

# Fig10G core three-layer profile
core_df = d[d["Core_three_layer_candidate"]].copy()

if len(core_df):
    dimensions = [
        ("joint_ordered_shift","Disease-state\nordered shift"),
        ("TME_residual_min_dual_rho","TME-residual\ndual ρ"),
        ("External_min_dual_rho","External\ndual ρ"),
        ("CNV_expression_rho","CNV→RNA\nρ"),
        ("Best_regulatory_strength","Promoter\nmethylation"),
        ("Best_inverse_rho","Inverse\nmiRNA |ρ|"),
    ]

    profile = pd.DataFrame(index=core_df["Gene"])
    raw = {}

    indexed = core_df.set_index("Gene")

    for col, label in dimensions:
        vals = pd.to_numeric(indexed[col], errors="coerce")
        if col == "Best_inverse_rho":
            vals = vals.abs()
        raw[label] = vals
        if vals.max() > vals.min():
            profile[label] = (vals - vals.min()) / (vals.max() - vals.min())
        else:
            profile[label] = 1.0

    profile = profile.loc[sorted(profile.index)]

    fig, ax = plt.subplots(figsize=(8.7, 4.9))
    mat = profile.to_numpy(float)
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(profile)), labels=profile.index, fontsize=12)
    ax.set_xticks(np.arange(len(profile.columns)), labels=profile.columns, fontsize=10)
    ax.set_title("Core candidates with CNV, primary miRNA and canonical promoter-methylation support")

    for i, gene in enumerate(profile.index):
        for j, label in enumerate(profile.columns):
            rv = raw[label].loc[gene]
            ax.text(
                j, i, f"{float(rv):.2f}",
                ha="center", va="center", fontsize=10,
                fontweight="bold",
                color="white" if mat[i,j] > .58 else "black"
            )

    cb = fig.colorbar(im, ax=ax, pad=.02)
    cb.set_label("Within-core normalized strength", fontsize=11)
    ax.text(
        0, -0.24,
        "Cell labels are raw effect/strength values; color is normalized only for visualization.",
        transform=ax.transAxes, fontsize=9.5
    )
    fig.subplots_adjust(left=.15, right=.94, top=.88, bottom=.28)
    save(fig, "Fig10G_core_three_layer_candidates")

print("\nFIGURE 10 REGULATORY REPAIR COMPLETE")
