#!/usr/bin/env python3
"""
Paper 1 — Figure 10: Candidate-focused mechanistic evidence
===========================================================

Scientific question
-------------------
Which individual genes most strongly mark or plausibly regulate the
Angiogenesis–EMT Interface across disease state and independent molecular
evidence?

IMPORTANT CLAIM BOUNDARY
------------------------
These are multiomics-supported candidate regulators/markers.
This analysis does NOT prove causality or driver status.

Transparent candidate-selection rule
------------------------------------
A candidate is eligible if:
1) it belongs to the frozen externally replicated primary set,
2) it maps in the full GSE30784 Normal/Dysplasia/OSCC analysis,
3) median expression increases in BOTH:
       Normal -> Dysplasia
       Dysplasia -> OSCC
4) it retains dual TME-residual support when that flag is available,
5) it has >=1 regulatory evidence layer among:
       CNV-RNA dosage association
       canonical promoter-regulatory methylation
       inverse miRNA support

Eligible genes are ranked by the weaker of the two disease-state median shifts
("joint ordered shift"), then the top N are shown. This prevents choosing genes
simply because they are visually interesting.

Panels
------
Fig10A  Selected-candidate Normal/Dysplasia/OSCC median-expression trajectories
Fig10B  TCGA discovery Angio and EMT paired effects
Fig10C  Raw vs TME-residual dual-program effect retention
Fig10D  TCGA discovery vs GSE30784 external replication effects
Fig10E  Regulatory evidence matrix (CNV / methylation / miRNA)
Fig10F  Integrated candidate landscape:
        ordered disease-state shift vs TME-residual effect,
        point size = external replication,
        color = number of regulatory evidence layers

Outputs
-------
figures/paper1_individual_panels_v2/Figure10/
  Fig10A_candidate_disease_state_trajectories.png/.pdf
  Fig10B_candidate_discovery_dual_effects.png/.pdf
  Fig10C_candidate_raw_vs_tme_residual.png/.pdf
  Fig10D_candidate_external_replication.png/.pdf
  Fig10E_candidate_regulatory_matrix.png/.pdf
  Fig10F_candidate_integrated_landscape.png/.pdf
  Figure10_selected_candidates.csv
  Figure10_candidate_selection_audit.csv

PNG = 600 dpi.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"

FIG9 = ROOT / "figures" / "paper1_individual_panels_v2" / "Figure9"
OUT = ROOT / "figures" / "paper1_individual_panels_v2" / "Figure10"
OUT.mkdir(parents=True, exist_ok=True)

SHIFT_FILE = FIG9 / "Figure9_frozen146_group_median_shifts.csv"
FINAL146_V2 = V2 / "final146_separate_tme_residualization.csv"
FINAL146_FREEZE = FROZEN / "paper1_final_candidate_freeze_146.csv"
GEO_VALID = TABLES / "GSE30784_stringent_candidate_validation.csv"
METH = V2 / "methylation_regulatory_gene_summary.csv"
MIRNA = TABLES / "mirna_gene_level_summary.csv"
CNV = TABLES / "cnv_expression_associations.csv"

TOP_N = 10

BLUE = "#88CCEE"
ORANGE = "#FD8D3C"
PINK = "#FC9272"
GREEN = "#74C476"
PURPLE = "#7A5195"
YELLOW = "#DDCC77"
TEAL = "#2A9D8F"
GREY = "#BDBDBD"
LGREY = "#EAEAEA"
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

def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")

def clean_gene(x):
    if pd.isna(x):
        return np.nan
    return re.sub(r"\.\d+$", "", str(x).strip().upper())

def read(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)

def num(x):
    return pd.to_numeric(x, errors="coerce")

def as_bool(x):
    if pd.api.types.is_bool_dtype(x):
        return x.fillna(False)
    return x.astype(str).str.strip().str.lower().isin(["true","1","yes","y","t"])

def find_col(df, exact=(), contains=(), excludes=()):
    mp = {norm(c): c for c in df.columns}
    for x in exact:
        if norm(x) in mp:
            return mp[norm(x)]
    for c in df.columns:
        n = norm(c)
        if contains and all(t in n for t in contains) and not any(e in n for e in excludes):
            return c
    return None

def gene_col(df):
    return find_col(df, exact=("Gene","Gene_Symbol","gene"), contains=("gene",))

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
    return png, pdf

def locate_bridge_table():
    preferred = [
        TABLES / "gene_program_correlations.csv",
        TABLES / "bridge_gene_correlations.csv",
        TABLES / "bridge_genes_filtered_strict.csv",
        TABLES / "bridge_genes.csv",
        RESULTS / "gene_program_correlations.csv",
    ]
    for p in preferred:
        if p.exists():
            try:
                d = pd.read_csv(p, nrows=5)
                if find_col(d, contains=("angio","rho")) and find_col(d, contains=("emt","rho")):
                    return p
            except Exception:
                pass
    for p in TABLES.glob("*.csv"):
        try:
            d = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        if find_col(d, contains=("angio","rho")) and find_col(d, contains=("emt","rho")):
            return p
    raise FileNotFoundError("Genome-wide Angio/EMT correlation table not detected.")

BRIDGE = locate_bridge_table()

def load_bridge():
    d = read(BRIDGE)
    gc = gene_col(d) or d.columns[0]
    a = find_col(d, exact=("Angio_rho","rho_Angio"), contains=("angio","rho"))
    e = find_col(d, exact=("EMT_rho","rho_EMT"), contains=("emt","rho"))
    d["Gene"] = d[gc].map(clean_gene)
    d["Discovery_Angio_rho"] = num(d[a])
    d["Discovery_EMT_rho"] = num(d[e])
    d["Discovery_min_dual_rho"] = d[
        ["Discovery_Angio_rho","Discovery_EMT_rho"]
    ].min(axis=1)
    return d[["Gene","Discovery_Angio_rho","Discovery_EMT_rho","Discovery_min_dual_rho"]].drop_duplicates("Gene")

def get_external_cols(d):
    a = None
    e = None
    for c in d.columns:
        n = norm(c)
        if "rho" in n and "angio" in n and any(t in n for t in ["geo","gse","external","validation"]):
            a = c
            break
    for c in d.columns:
        n = norm(c)
        if "rho" in n and "emt" in n and any(t in n for t in ["geo","gse","external","validation"]):
            e = c
            break
    if a is None:
        a = find_col(d, exact=("rho_Angio",), contains=("rho","angio"))
    if e is None:
        e = find_col(d, exact=("rho_EMT",), contains=("rho","emt"))
    return a, e

def best_mirna_rho_col(d):
    for c in d.columns:
        n = norm(c)
        if "inverse" in n and "rho" in n:
            return c
    return None

def best_mirna_name_col(d):
    # prefer a single best/supporting miRNA name rather than a count column
    for c in d.columns:
        n = norm(c)
        if "mirna" in n and any(t in n for t in ["best","supporting"]) and \
           not any(t in n for t in ["rho","fdr","count","support"]):
            return c
    for c in d.columns:
        n = norm(c)
        if "mirna" in n and any(t in n for t in ["best","supporting"]) and \
           not any(t in n for t in ["rho","fdr","count"]):
            return c
    return None

def cnv_rho_col(d):
    for c in d.columns:
        n = norm(c)
        if "cnv" in n and "rho" in n and "interface" not in n:
            return c
    for c in d.columns:
        if "rho" in norm(c):
            return c
    return None

def build_candidate_table():
    # -----------------------------
    # disease-state shift
    # -----------------------------
    shift = read(SHIFT_FILE)
    shift["Gene"] = shift["Gene"].map(clean_gene)
    shift["joint_ordered_shift"] = np.minimum(
        num(shift["Normal_to_Dysplasia"]),
        num(shift["Dysplasia_to_OSCC"])
    )

    # -----------------------------
    # frozen membership
    # -----------------------------
    fr = read(FINAL146_FREEZE)
    fgc = gene_col(fr)
    fr_genes = set(fr[fgc].map(clean_gene))

    # -----------------------------
    # TME residual support
    # -----------------------------
    tme = read(FINAL146_V2)
    tgc = gene_col(tme)
    tme["Gene"] = tme[tgc].map(clean_gene)
    keep = ["Gene"]
    for c in [
        "Residual_Angio_rho",
        "Residual_EMT_rho",
        "Dual_TME_robust_FDR05_rho020",
    ]:
        if c in tme.columns:
            keep.append(c)
    tme = tme[keep].drop_duplicates("Gene")
    if "Residual_Angio_rho" in tme.columns and "Residual_EMT_rho" in tme.columns:
        tme["TME_residual_min_dual_rho"] = pd.concat([
            num(tme["Residual_Angio_rho"]),
            num(tme["Residual_EMT_rho"])
        ], axis=1).min(axis=1)
    else:
        tme["TME_residual_min_dual_rho"] = np.nan

    if "Dual_TME_robust_FDR05_rho020" in tme.columns:
        tme["TME_robust"] = as_bool(tme["Dual_TME_robust_FDR05_rho020"])
    else:
        tme["TME_robust"] = tme["TME_residual_min_dual_rho"] >= .20

    # -----------------------------
    # discovery
    # -----------------------------
    bridge = load_bridge()

    # -----------------------------
    # external validation
    # -----------------------------
    geo = read(GEO_VALID)
    ggc = gene_col(geo)
    geo["Gene"] = geo[ggc].map(clean_gene)
    ea, ee = get_external_cols(geo)
    if ea is None or ee is None:
        raise ValueError("Could not detect external Angio/EMT rho columns.")
    geo["External_Angio_rho"] = num(geo[ea])
    geo["External_EMT_rho"] = num(geo[ee])
    geo["External_min_dual_rho"] = geo[
        ["External_Angio_rho","External_EMT_rho"]
    ].min(axis=1)
    geo = geo[
        ["Gene","External_Angio_rho","External_EMT_rho","External_min_dual_rho"]
    ].drop_duplicates("Gene")

    # -----------------------------
    # methylation
    # -----------------------------
    meth = read(METH)
    meth["Gene"] = meth["Gene"].map(clean_gene)
    meth["Methylation_support"] = as_bool(meth["Regulatory_methylation_support"])
    meth["Methylation_strength"] = num(meth["Best_regulatory_strength"]).fillna(0)
    mkeep = ["Gene","Methylation_support","Methylation_strength"]
    if "Best_CpG" in meth.columns:
        mkeep.append("Best_CpG")
    meth = meth[mkeep].drop_duplicates("Gene")

    # -----------------------------
    # miRNA
    # -----------------------------
    mir = read(MIRNA)
    mgc = gene_col(mir)
    mir["Gene"] = mir[mgc].map(clean_gene)
    mrc = best_mirna_rho_col(mir)
    mnc = best_mirna_name_col(mir)
    if mrc:
        mir["miRNA_inverse_rho"] = num(mir[mrc])
        mir["miRNA_strength"] = (-mir["miRNA_inverse_rho"]).clip(lower=0)
        mir["miRNA_support"] = mir["miRNA_inverse_rho"] <= -.20
    else:
        mir["miRNA_inverse_rho"] = np.nan
        mir["miRNA_strength"] = 0.0
        support_col = None
        for c in mir.columns:
            if "mirna_gene_support" in norm(c):
                support_col = c
                break
        mir["miRNA_support"] = as_bool(mir[support_col]) if support_col else False
    if mnc:
        mir["Best_miRNA"] = mir[mnc].astype(str)
    else:
        mir["Best_miRNA"] = ""
    mir = mir[
        ["Gene","miRNA_support","miRNA_inverse_rho","miRNA_strength","Best_miRNA"]
    ].drop_duplicates("Gene")

    # -----------------------------
    # CNV
    # -----------------------------
    cnv = read(CNV)
    cgc = gene_col(cnv)
    cnv["Gene"] = cnv[cgc].map(clean_gene)
    crc = cnv_rho_col(cnv)
    if crc:
        cnv["CNV_RNA_rho"] = num(cnv[crc])
        cnv["CNV_support"] = cnv["CNV_RNA_rho"] > 0
    else:
        cnv["CNV_RNA_rho"] = np.nan
        cnv["CNV_support"] = False
    cnv = cnv[["Gene","CNV_support","CNV_RNA_rho"]].drop_duplicates("Gene")

    # -----------------------------
    # merge
    # -----------------------------
    d = shift.merge(tme, on="Gene", how="left")
    d = d.merge(bridge, on="Gene", how="left")
    d = d.merge(geo, on="Gene", how="left")
    d = d.merge(meth, on="Gene", how="left")
    d = d.merge(mir, on="Gene", how="left")
    d = d.merge(cnv, on="Gene", how="left")

    d["Frozen_primary"] = d["Gene"].isin(fr_genes)
    d["Monotonic_up"] = as_bool(d["Monotonic_up"])
    d["TME_robust"] = d["TME_robust"].fillna(False).astype(bool)
    d["Methylation_support"] = d["Methylation_support"].fillna(False).astype(bool)
    d["miRNA_support"] = d["miRNA_support"].fillna(False).astype(bool)
    d["CNV_support"] = d["CNV_support"].fillna(False).astype(bool)

    d["Regulatory_layer_count"] = (
        d["Methylation_support"].astype(int) +
        d["miRNA_support"].astype(int) +
        d["CNV_support"].astype(int)
    )

    # transparent eligibility
    d["Eligible_Figure10"] = (
        d["Frozen_primary"] &
        d["Monotonic_up"] &
        d["TME_robust"] &
        (d["Regulatory_layer_count"] >= 1)
    )

    d.to_csv(OUT / "Figure10_candidate_selection_audit.csv", index=False)

    selected = (
        d[d["Eligible_Figure10"]]
        .sort_values(
            ["joint_ordered_shift","Regulatory_layer_count","External_min_dual_rho"],
            ascending=[False,False,False]
        )
        .head(TOP_N)
        .copy()
    )

    if len(selected) < 6:
        # Do not silently fail if stringent eligibility is sparse.
        # Relax only TME flag, while preserving frozen + ordered shift + regulatory evidence.
        fallback = (
            d[
                d["Frozen_primary"] &
                d["Monotonic_up"] &
                (d["Regulatory_layer_count"] >= 1)
            ]
            .sort_values(
                ["joint_ordered_shift","Regulatory_layer_count","External_min_dual_rho"],
                ascending=[False,False,False]
            )
            .head(TOP_N)
            .copy()
        )
        fallback["Selection_note"] = "Fallback: TME flag relaxed because <6 genes met full eligibility"
        selected = fallback
    else:
        selected["Selection_note"] = "Frozen + monotonic-up + TME-robust + >=1 regulatory layer"

    selected.to_csv(OUT / "Figure10_selected_candidates.csv", index=False)

    print("\nSELECTED FIGURE 10 CANDIDATES")
    print(selected[
        [
            "Gene",
            "Normal_to_Dysplasia",
            "Dysplasia_to_OSCC",
            "joint_ordered_shift",
            "TME_residual_min_dual_rho",
            "External_min_dual_rho",
            "Regulatory_layer_count",
            "Methylation_support",
            "miRNA_support",
            "CNV_support",
        ]
    ].to_string(index=False))

    return selected

def fig10A(d):
    # plot selected gene group medians on their existing gene-wise z-score scale
    z = d.sort_values("joint_ordered_shift", ascending=False).copy()

    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    clean_ax(ax)

    x = np.arange(3)
    for i, (_, r) in enumerate(z.iterrows()):
        vals = [r["Normal"], r["Dysplasia"], r["OSCC"]]
        ax.plot(x, vals, marker="o", linewidth=1.8, markersize=5.5,
                alpha=.80, label=r["Gene"])

    ax.axhline(0, color=GREY, linewidth=.8)
    ax.set_xticks(x, labels=["Normal\n(n=45)", "Dysplasia\n(n=17)", "OSCC\n(n=167)"])
    ax.set_ylabel("Median gene-wise expression z score")
    ax.set_title("Selected candidates rise across ordered oral disease states")
    ax.legend(
        bbox_to_anchor=(1.02, .5),
        loc="center left",
        ncol=1,
        fontsize=10
    )
    fig.subplots_adjust(right=.77, left=.14, top=.90, bottom=.12)
    return save(fig, "Fig10A_candidate_disease_state_trajectories")

def fig10B(d):
    z = d.sort_values("Discovery_min_dual_rho").copy()
    y = np.arange(len(z))

    fig, ax = plt.subplots(figsize=(7.2, 6.5))
    clean_ax(ax)

    for yi, (_, r) in zip(y, z.iterrows()):
        ax.plot(
            [r["Discovery_Angio_rho"], r["Discovery_EMT_rho"]],
            [yi, yi],
            color=GREY,
            linewidth=1.4
        )

    ax.scatter(
        z["Discovery_Angio_rho"], y,
        s=55, color=BLUE, edgecolor="black", linewidth=.3,
        label="Angiogenesis"
    )
    ax.scatter(
        z["Discovery_EMT_rho"], y,
        s=55, color=PINK, edgecolor="black", linewidth=.3,
        label="EMT"
    )

    ax.axvline(.30, linestyle="--", linewidth=1, color=DARK)
    ax.set_yticks(y, labels=z["Gene"], fontsize=11)
    ax.set_xlabel("TCGA-OSCC Spearman ρ")
    ax.set_title("Selected candidates associate strongly with both discovery programs")
    ax.legend(loc="lower right")
    return save(fig, "Fig10B_candidate_discovery_dual_effects")

def fig10C(d):
    z = d.sort_values("TME_residual_min_dual_rho").copy()
    y = np.arange(len(z))

    fig, ax = plt.subplots(figsize=(7.3, 6.5))
    clean_ax(ax)

    for yi, (_, r) in zip(y, z.iterrows()):
        ax.plot(
            [r["Discovery_min_dual_rho"], r["TME_residual_min_dual_rho"]],
            [yi, yi],
            color=GREY,
            linewidth=1.4
        )

    ax.scatter(
        z["Discovery_min_dual_rho"], y,
        s=55, color=PURPLE, edgecolor="black", linewidth=.3,
        label="Raw min dual ρ"
    )
    ax.scatter(
        z["TME_residual_min_dual_rho"], y,
        s=55, color=GREEN, edgecolor="black", linewidth=.3,
        label="TME-residual min dual ρ"
    )

    ax.axvline(.20, linestyle="--", linewidth=1, color=DARK)
    ax.set_yticks(y, labels=z["Gene"], fontsize=11)
    ax.set_xlabel("Minimum dual-program association")
    ax.set_title("Candidate effects remain after separate TME residualization")
    ax.legend(loc="lower right")
    return save(fig, "Fig10C_candidate_raw_vs_tme_residual")

def fig10D(d):
    z = d.sort_values("External_min_dual_rho").copy()
    y = np.arange(len(z))

    fig, ax = plt.subplots(figsize=(7.3, 6.5))
    clean_ax(ax)

    for yi, (_, r) in zip(y, z.iterrows()):
        ax.plot(
            [r["Discovery_min_dual_rho"], r["External_min_dual_rho"]],
            [yi, yi],
            color=GREY,
            linewidth=1.4
        )

    ax.scatter(
        z["Discovery_min_dual_rho"], y,
        s=55, color=PURPLE, edgecolor="black", linewidth=.3,
        label="TCGA discovery"
    )
    ax.scatter(
        z["External_min_dual_rho"], y,
        s=55, color=ORANGE, edgecolor="black", linewidth=.3,
        label="GSE30784 validation"
    )

    ax.axvline(.20, linestyle="--", linewidth=1, color=DARK)
    ax.set_yticks(y, labels=z["Gene"], fontsize=11)
    ax.set_xlabel("Minimum of Angiogenesis and EMT Spearman ρ")
    ax.set_title("Dual-program associations reproduce in independent GSE30784")
    ax.legend(loc="lower right")
    return save(fig, "Fig10D_candidate_external_replication")

def percentile(s):
    s = num(s)
    return s.rank(pct=True, method="average")

def fig10E(d):
    z = d.copy()

    # quantitative evidence strength, kept distinct by layer
    z["CNV_plot"] = num(z["CNV_RNA_rho"]).clip(lower=0)
    z["Meth_plot"] = num(z["Methylation_strength"]).fillna(0)
    z["miRNA_plot"] = num(z["miRNA_strength"]).fillna(0)

    # Use within-selected-gene percentile only for visualization.
    z["CNV_pct"] = percentile(z["CNV_plot"])
    z["Meth_pct"] = percentile(z["Meth_plot"])
    z["miRNA_pct"] = percentile(z["miRNA_plot"])

    # preserve zero for no support
    z.loc[~z["CNV_support"], "CNV_pct"] = 0
    z.loc[~z["Methylation_support"], "Meth_pct"] = 0
    z.loc[~z["miRNA_support"], "miRNA_pct"] = 0

    z = z.sort_values(
        ["Regulatory_layer_count", "joint_ordered_shift"],
        ascending=[False, False]
    )

    mat = z[["CNV_pct","Meth_pct","miRNA_pct"]].to_numpy(float)

    fig, ax = plt.subplots(figsize=(6.6, 6.7))
    im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=1)

    ax.set_yticks(np.arange(len(z)), labels=z["Gene"], fontsize=11)
    ax.set_xticks(
        np.arange(3),
        labels=["CNV→RNA", "Promoter\nmethylation", "Inverse\nmiRNA"],
        fontsize=11
    )
    ax.set_title("Independent regulatory evidence converges on selected candidates")

    # annotate actual values, not just percentiles
    actual_cols = ["CNV_RNA_rho","Methylation_strength","miRNA_inverse_rho"]
    for i, (_, r) in enumerate(z.iterrows()):
        vals = [
            r["CNV_RNA_rho"],
            r["Methylation_strength"],
            r["miRNA_inverse_rho"],
        ]
        for j, v in enumerate(vals):
            if pd.notna(v):
                txt = f"{float(v):.2f}"
            else:
                txt = "—"
            ax.text(
                j, i, txt,
                ha="center", va="center",
                fontsize=9,
                color="white" if mat[i,j] > .60 else "black"
            )

    cb = fig.colorbar(im, ax=ax, pad=.02)
    cb.set_label("Within-selected-set evidence percentile", fontsize=11)

    return save(fig, "Fig10E_candidate_regulatory_matrix")

def fig10F(d):
    z = d.copy()

    x = num(z["joint_ordered_shift"])
    y = num(z["TME_residual_min_dual_rho"])
    ext = num(z["External_min_dual_rho"]).clip(lower=0)

    if ext.notna().any() and ext.max() > 0:
        size = 70 + 280 * (ext / ext.max())
    else:
        size = np.repeat(90, len(z))

    fig, ax = plt.subplots(figsize=(7.0, 6.3))
    clean_ax(ax)

    sc = ax.scatter(
        x, y,
        s=size,
        c=z["Regulatory_layer_count"],
        cmap="viridis",
        vmin=1,
        vmax=3,
        alpha=.82,
        edgecolor="black",
        linewidth=.4
    )

    ax.axhline(.20, linestyle="--", linewidth=1, color=DARK)
    ax.axvline(0, linewidth=.8, color=DARK)

    for _, r in z.iterrows():
        ax.annotate(
            r["Gene"],
            (r["joint_ordered_shift"], r["TME_residual_min_dual_rho"]),
            xytext=(4,4),
            textcoords="offset points",
            fontsize=10
        )

    ax.set_xlabel("Joint ordered disease-state shift\nmin(Normal→Dysplasia, Dysplasia→OSCC)")
    ax.set_ylabel("TME-residual min dual ρ")
    ax.set_title("Candidate convergence across disease state, TME robustness and regulation")

    cb = fig.colorbar(sc, ax=ax, pad=.02, ticks=[1,2,3])
    cb.set_label("Number of regulatory evidence layers", fontsize=11)

    ax.text(
        .03, .03,
        "Point size ∝ independent GSE30784 dual-program effect",
        transform=ax.transAxes,
        fontsize=10
    )

    return save(fig, "Fig10F_candidate_integrated_landscape")

def main():
    d = build_candidate_table()

    if len(d) == 0:
        raise RuntimeError("No candidates passed the Figure 10 selection rule.")

    fig10A(d)
    fig10B(d)
    fig10C(d)
    fig10D(d)
    fig10E(d)
    fig10F(d)

    print("\nFIGURE 10 COMPLETE")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
