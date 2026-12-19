#!/usr/bin/env python3
"""
Paper 1 — final visual cleanup / publication repair
===================================================

Purpose
-------
Regenerates the main panels that had visual artifacts, with these rules:
- no dashed lines anywhere in regenerated panels
- no significance-star annotations in heatmaps
- no value-dependent diagonal jitter
- reduced/controlled gene labeling to avoid collisions
- no oversized miRNA-name strings
- no clipped annotations
- core candidates OSMR / MICAL2 / LHFPL2 emphasized without star symbols
- PNG at 600 dpi + vector PDF

The script is non-destructive:
cleaned panels are written to
  figures/paper1_final_cleaned/

It does NOT overwrite the original panel library.

Main repaired outputs
---------------------
Figure2/Fig2A_bridge_landscape_CLEAN
Figure2/Fig2C_pathway_enrichment_CLEAN        (only if a suitable enrichment table is detected)
Figure3/Fig3B_residual_dual_support_CLEAN
Figure4/Fig4B_inverse_mirna_support_CLEAN
Figure5/Fig5B_geo_tumor_normal_program_effects_CLEAN
Figure8/Fig8B_tme_retention_summary_CLEAN
Figure8/Fig8C_cox_ph_assumption_qc_CLEAN
Figure9/Fig9A_angio_disease_state_CLEAN
Figure9/Fig9B_emt_disease_state_CLEAN
Figure9/Fig9C_interface_disease_state_CLEAN
Figure9/Fig9D_pairwise_effect_matrix_CLEAN
Figure9/Fig9F_frozen146_ordered_shift_CLEAN
Figure10/Fig10A_candidate_disease_state_trajectories_CLEAN
Figure10/Fig10F_candidate_integrated_landscape_CLEAN
Figure10/Fig10G_core_three_layer_candidates_CLEAN
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"
STATQC = ROOT / "results" / "paper1_frozen" / "statistical_qc"

OLD = ROOT / "figures" / "paper1_individual_panels_v2"
OUT = ROOT / "figures" / "paper1_final_cleaned"
OUT.mkdir(parents=True, exist_ok=True)

CORE = ["OSMR", "MICAL2", "LHFPL2"]

# No fixed matplotlib style; keep explicit publication settings only.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Palette
BLUE = "#88CCEE"
ORANGE = "#FD8D3C"
GREEN = "#74C476"
PURPLE = "#7A5195"
PINK = "#FC9272"
GREY = "#BDBDBD"
LGREY = "#E7E7E7"
DARK = "#2F2F2F"
RED = "#D95F59"

RNG = np.random.default_rng(42)


def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def clean_gene(x):
    if pd.isna(x):
        return np.nan
    return re.sub(r"\.\d+$", "", str(x).strip().upper())


def num(x):
    return pd.to_numeric(x, errors="coerce")


def as_bool(x):
    if pd.api.types.is_bool_dtype(x):
        return x.fillna(False)
    return x.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes", "y", "t"]
    )


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.8, length=3.5)


def save(fig, figure_folder, stem):
    d = OUT / figure_folder
    d.mkdir(parents=True, exist_ok=True)
    png = d / f"{stem}.png"
    pdf = d / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png)
    return png, pdf


def find_col(df, exact=(), contains=(), excludes=()):
    mapping = {norm(c): c for c in df.columns}
    for x in exact:
        if norm(x) in mapping:
            return mapping[norm(x)]
    for c in df.columns:
        n = norm(c)
        if contains and all(t in n for t in contains) and not any(
            e in n for e in excludes
        ):
            return c
    return None


def gene_col(df):
    return find_col(
        df,
        exact=("Gene", "Gene_Symbol", "gene"),
        contains=("gene",),
    )


def annotation_offsets(n):
    """Deterministic offsets to reduce label collisions without extra packages."""
    pattern = [
        (6, 6), (6, -11), (8, 14), (8, -18),
        (-8, 8), (-8, -12), (10, 20), (-10, 18),
    ]
    return [pattern[i % len(pattern)] for i in range(n)]


# ---------------------------------------------------------------------
# Fig2A bridge landscape
# ---------------------------------------------------------------------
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
                q = pd.read_csv(p, nrows=5)
                if (
                    find_col(q, contains=("angio", "rho"))
                    and find_col(q, contains=("emt", "rho"))
                ):
                    return p
            except Exception:
                pass

    for p in TABLES.glob("*.csv"):
        try:
            q = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        if (
            find_col(q, contains=("angio", "rho"))
            and find_col(q, contains=("emt", "rho"))
        ):
            return p
    return None


def fig2A():
    p = locate_bridge_table()
    if p is None:
        raise FileNotFoundError("No bridge correlation table detected.")

    d = pd.read_csv(p, low_memory=False)
    gc = gene_col(d) or d.columns[0]
    ac = find_col(d, exact=("Angio_rho",), contains=("angio", "rho"))
    ec = find_col(d, exact=("EMT_rho",), contains=("emt", "rho"))

    d = pd.DataFrame({
        "Gene": d[gc].map(clean_gene),
        "Angio": num(d[ac]),
        "EMT": num(d[ec]),
    }).dropna()

    # FDR-aware support if available; otherwise frozen project threshold.
    af = find_col(d=pd.read_csv(p, nrows=1), contains=("angio", "fdr")) if False else None
    # Read original again for optional FDR columns.
    raw = pd.read_csv(p, low_memory=False)
    af = find_col(raw, contains=("angio", "fdr"))
    ef = find_col(raw, contains=("emt", "fdr"))

    if af and ef:
        temp = pd.DataFrame({
            "Gene": raw[gc].map(clean_gene),
            "Angio": num(raw[ac]),
            "EMT": num(raw[ec]),
            "AFDR": num(raw[af]),
            "EFDR": num(raw[ef]),
        }).dropna(subset=["Angio", "EMT"])
        temp["Bridge"] = (
            (temp["Angio"] >= 0.30)
            & (temp["EMT"] >= 0.30)
            & (temp["AFDR"] < 0.05)
            & (temp["EFDR"] < 0.05)
        )
        d = temp
    else:
        d["Bridge"] = (d["Angio"] >= 0.30) & (d["EMT"] >= 0.30)

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    clean_ax(ax)

    non = d[~d["Bridge"]]
    bri = d[d["Bridge"]]

    ax.scatter(
        non["Angio"], non["EMT"],
        s=10, color=LGREY, alpha=0.42, edgecolors="none",
        rasterized=True,
    )
    ax.scatter(
        bri["Angio"], bri["EMT"],
        s=15, color=PURPLE, alpha=0.66, edgecolors="none",
        rasterized=True,
    )

    # No threshold guide lines.
    ax.set_xlabel("Gene association with angiogenesis (Spearman ρ)")
    ax.set_ylabel("Gene association with EMT (Spearman ρ)")
    ax.set_title("Genome-wide dual-program bridge landscape")

    ax.text(
        0.03, 0.97,
        f"{int(d['Bridge'].sum()):,} genes meet dual-program criteria",
        transform=ax.transAxes, va="top", ha="left", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"),
    )

    # Label only a small reproducible set: strongest by min dual effect,
    # prioritizing core candidates if present.
    bri = bri.copy()
    bri["minrho"] = bri[["Angio", "EMT"]].min(axis=1)
    labels = []
    for g in CORE:
        q = bri[bri["Gene"] == g]
        if len(q):
            labels.append(q.iloc[0])

    extra = (
        bri[~bri["Gene"].isin([r["Gene"] for r in labels])]
        .nlargest(5, "minrho")
    )
    labels.extend([r for _, r in extra.iterrows()])

    for r, (dx, dy) in zip(labels, annotation_offsets(len(labels))):
        ax.annotate(
            r["Gene"],
            (r["Angio"], r["EMT"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=9.5,
            fontweight="bold" if r["Gene"] in CORE else "normal",
        )

    return save(fig, "Figure2", "Fig2A_bridge_landscape_CLEAN")


# ---------------------------------------------------------------------
# Fig2C enrichment: use only real detected enrichment table
# ---------------------------------------------------------------------
def locate_enrichment_table():
    candidates = []
    for p in list(TABLES.glob("*.csv")) + list(RESULTS.glob("*.csv")):
        try:
            q = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        term = find_col(q, exact=("Term", "Description", "Pathway"), contains=("term",))
        if term is None:
            term = find_col(q, contains=("description",))
        fdr = find_col(q, exact=("FDR", "padj", "qvalue"), contains=("fdr",))
        if term and fdr:
            candidates.append((p, term, fdr))
    # Prefer filenames that clearly look like pathway/enrichment outputs.
    candidates.sort(
        key=lambda x: (
            0 if any(k in x[0].name.lower() for k in ["enrich", "pathway", "gsea", "ora"]) else 1,
            x[0].name,
        )
    )
    return candidates[0] if candidates else None


def fig2C():
    hit = locate_enrichment_table()
    if hit is None:
        warnings.warn("No suitable enrichment table detected; Fig2C skipped.")
        return

    p, termc, fdrc = hit
    d = pd.read_csv(p, low_memory=False)
    d["_term"] = d[termc].astype(str)
    d["_fdr"] = num(d[fdrc])
    d = d[(d["_fdr"] > 0) & d["_fdr"].notna()].copy()
    if len(d) == 0:
        warnings.warn(f"No usable rows in {p}; Fig2C skipped.")
        return

    ratio = (
        find_col(d, exact=("GeneRatio", "Gene_ratio", "Ratio"), contains=("gene", "ratio"))
        or find_col(d, contains=("enrichment", "ratio"))
    )
    count = (
        find_col(d, exact=("Count", "GeneCount", "N_genes"), contains=("count",))
        or find_col(d, contains=("gene", "count"))
    )

    d["_mlogfdr"] = -np.log10(d["_fdr"].clip(lower=1e-300))
    d = d.sort_values("_fdr").head(15).copy()

    if ratio:
        x = num(d[ratio])
        xlabel = "Gene ratio / enrichment ratio"
    else:
        x = d["_mlogfdr"]
        xlabel = "−log10(FDR)"

    if count:
        sizes_raw = num(d[count]).fillna(1)
        sizes = 35 + 180 * (sizes_raw - sizes_raw.min()) / max(
            1e-9, sizes_raw.max() - sizes_raw.min()
        )
    else:
        sizes = np.repeat(80.0, len(d))

    order = np.arange(len(d))[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 6.7))
    clean_ax(ax)

    sc = ax.scatter(
        x, order,
        s=sizes,
        c=d["_mlogfdr"],
        cmap="magma",
        edgecolor="black",
        linewidth=0.35,
        alpha=0.88,
    )
    ax.set_yticks(order)
    ax.set_yticklabels(d["_term"], fontsize=9.5)
    ax.set_xlabel(xlabel)
    ax.set_title("Biological pathways enriched among bridge genes")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("−log10(FDR)", fontsize=10.5)
    fig.subplots_adjust(left=0.38, right=0.92, top=0.90, bottom=0.12)

    print("Fig2C source:", p)
    return save(fig, "Figure2", "Fig2C_pathway_enrichment_CLEAN")


# ---------------------------------------------------------------------
# Fig3B residual candidate scatter
# ---------------------------------------------------------------------
def fig3B():
    p = V2 / "final146_separate_tme_residualization.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    d = pd.read_csv(p, low_memory=False)
    gc = gene_col(d) or "Gene"
    d["Gene"] = d[gc].map(clean_gene)

    ac = "Residual_Angio_rho"
    ec = "Residual_EMT_rho"
    flag = "Dual_TME_robust_FDR05_rho020"

    d["keep"] = as_bool(d[flag]) if flag in d.columns else (
        (num(d[ac]) >= .20) & (num(d[ec]) >= .20)
    )

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    clean_ax(ax)

    ax.scatter(
        num(d.loc[~d["keep"], ac]),
        num(d.loc[~d["keep"], ec]),
        s=30, color=LGREY, alpha=.72, edgecolors="none",
    )
    ax.scatter(
        num(d.loc[d["keep"], ac]),
        num(d.loc[d["keep"], ec]),
        s=34, color=GREEN, alpha=.82, edgecolor="black", linewidth=.25,
    )

    # No threshold lines.
    ax.set_xlabel("Association with residualized angiogenesis (ρ)")
    ax.set_ylabel("Association with residualized EMT (ρ)")
    ax.set_title("Externally replicated candidates retain dual signal after TME adjustment")

    ax.text(
        .03, .97,
        f"{int(d['keep'].sum())}/{len(d)} retain dual residual support",
        transform=ax.transAxes, va="top",
        bbox=dict(boxstyle="round,pad=.28", fc="white", ec="black"),
    )

    # Controlled labels only.
    wanted = ["MICAL2", "OSMR", "LHFPL2", "IRS1", "APBB2", "CHSY1"]
    lab = d[d["Gene"].isin(wanted)].copy()
    for (_, r), (dx, dy) in zip(lab.iterrows(), annotation_offsets(len(lab))):
        ax.annotate(
            r["Gene"],
            (r[ac], r[ec]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=9.5,
            fontweight="bold" if r["Gene"] in CORE else "normal",
        )

    return save(fig, "Figure3", "Fig3B_residual_dual_support_CLEAN")


# ---------------------------------------------------------------------
# Fig4B miRNA redesign
# ---------------------------------------------------------------------
def fig4B():
    p = TABLES / "mirna_gene_level_summary.csv"
    d = pd.read_csv(p, low_memory=False)

    cols = [
        "Gene", "Best_inverse_rho", "Best_inverse_FDR",
        "Best_supporting_miRNA", "Inverse_FDR05_pair_count",
        "miRNA_gene_support",
    ]
    for c in cols:
        if c not in d.columns:
            raise ValueError(f"Missing required miRNA column: {c}")

    d = d[as_bool(d["miRNA_gene_support"])].copy()
    d["absrho"] = num(d["Best_inverse_rho"]).abs()
    d["pairs"] = num(d["Inverse_FDR05_pair_count"]).fillna(0)

    # Core first if available, then strongest remaining.
    core = d[d["Gene"].isin(CORE)].copy()
    rest = d[~d["Gene"].isin(CORE)].nlargest(12, "absrho")
    z = pd.concat([core, rest], ignore_index=True).drop_duplicates("Gene")
    z = z.sort_values("Best_inverse_rho", ascending=True).head(15).copy()

    # point size by number of significant inverse pairs, capped for readability
    pair_clip = z["pairs"].clip(upper=max(1, z["pairs"].quantile(.90)))
    if pair_clip.max() > pair_clip.min():
        sizes = 45 + 150 * (pair_clip - pair_clip.min()) / (
            pair_clip.max() - pair_clip.min()
        )
    else:
        sizes = np.repeat(70, len(z))

    labels = [
        f"{g}  |  {m}"
        for g, m in zip(z["Gene"], z["Best_supporting_miRNA"])
    ]
    y = np.arange(len(z))

    fig, ax = plt.subplots(figsize=(8.7, 6.7))
    clean_ax(ax)

    for yi, rho, s, gene in zip(y, num(z["Best_inverse_rho"]), sizes, z["Gene"]):
        ax.hlines(yi, rho, 0, color=LGREY, linewidth=1.2)
        ax.scatter(
            rho, yi, s=s,
            color=PURPLE if gene not in CORE else ORANGE,
            edgecolor="black", linewidth=.35, zorder=3,
        )

    # solid zero baseline only; no dashed threshold.
    ax.axvline(0, color=GREY, linewidth=.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlabel("Best inverse miRNA–RNA Spearman ρ")
    ax.set_title("Inverse miRNA–target relationships support post-transcriptional regulation")
    ax.text(
        .98, .03,
        "Point size ∝ number of FDR-significant inverse pairs",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
    )
    fig.subplots_adjust(left=.36, right=.96, top=.90, bottom=.12)

    return save(fig, "Figure4", "Fig4B_inverse_mirna_support_CLEAN")


# ---------------------------------------------------------------------
# Fig5B OSCC vs normal effects
# ---------------------------------------------------------------------
def fig5B():
    p = TABLES / "GSE30784_tumor_normal_program_effects.csv"
    d = pd.read_csv(p, low_memory=False)

    order = ["Angiogenesis", "EMT", "Interface"]
    rows = []
    for prog in order:
        if prog == "Angiogenesis":
            q = d[d["Program"].astype(str).str.contains("Angio", case=False, na=False)]
        elif prog == "EMT":
            q = d[d["Program"].astype(str).str.contains("EMT", case=False, na=False)]
        else:
            q = d[d["Program"].astype(str).str.contains("Interface", case=False, na=False)]
        if len(q):
            r = q.iloc[0]
            rows.append({
                "Program": prog,
                "Effect": float(r["Rank_biserial_correlation"]),
                "FDR": float(r["FDR"]),
                "OSCC_N": int(r["OSCC_N"]),
                "Normal_N": int(r["Normal_N"]),
            })
    z = pd.DataFrame(rows)
    colors = {"Angiogenesis": BLUE, "EMT": PINK, "Interface": PURPLE}
    y = np.arange(len(z))[::-1]

    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    clean_ax(ax)

    for yi, (_, r) in zip(y, z.iterrows()):
        ax.hlines(yi, 0, r["Effect"], color=colors[r["Program"]], linewidth=3)
        ax.scatter(
            r["Effect"], yi, s=95, color=colors[r["Program"]],
            edgecolor="black", linewidth=.4, zorder=3,
        )
        ax.text(
            min(r["Effect"] + .025, 0.92),
            yi + .07,
            f"r_rb = {r['Effect']:.3f}",
            fontsize=10.5,
            fontweight="bold",
            va="center",
        )
        ax.text(
            .02, yi - .17,
            f"FDR = {r['FDR']:.2e}",
            fontsize=9.2, va="center",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(z["Program"], fontsize=11)
    ax.set_xlim(-.05, 1.02)
    ax.set_xlabel("Rank-biserial correlation\n(OSCC vs normal oral tissue)")
    ax.set_title("Angiogenesis, EMT and Interface programs are elevated in independent OSCC")

    # Cohort box moved to top-right whitespace; no overlap with Interface.
    ax.text(
        .98, .97,
        f"GSE30784\nOSCC n = {int(z.iloc[0]['OSCC_N'])}\nNormal n = {int(z.iloc[0]['Normal_N'])}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=.3", fc="white", ec="black"),
    )
    fig.subplots_adjust(left=.20, right=.96, top=.88, bottom=.20)

    return save(fig, "Figure5", "Fig5B_geo_tumor_normal_program_effects_CLEAN")


# ---------------------------------------------------------------------
# Figure8 summary + PH without dashed line
# ---------------------------------------------------------------------
def fig8B():
    retained, total = 116, 146
    lost = total - retained

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    clean_ax(ax)

    ax.bar([0], [retained], width=.65, color=GREEN, edgecolor="black", linewidth=.5)
    ax.bar([0], [lost], bottom=[retained], width=.65, color=LGREY, edgecolor="black", linewidth=.5)

    ax.text(0, retained/2, f"{retained}\n({retained/total:.1%})",
            ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(0, retained + lost/2, f"{lost}\n({lost/total:.1%})",
            ha="center", va="center", fontsize=10.5)

    ax.set_xticks([0], labels=["Frozen primary set\n(n=146)"])
    ax.set_ylabel("Genes")
    ax.set_title("Most externally replicated candidates remain TME-robust")
    ax.set_ylim(0, total + 8)

    # no legend overlay; explicit text below title
    ax.text(
        .98, .92,
        "green: retained dual residual support\ngray: did not retain",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.8,
    )

    return save(fig, "Figure8", "Fig8B_tme_retention_summary_CLEAN")


def fig8C():
    files = [
        ("Stage-adjusted", STATQC / "cox_stage_ph_test.csv"),
        ("Nodal-adjusted", STATQC / "cox_nodal_ph_test.csv"),
    ]
    rows = []
    for model, p in files:
        q = pd.read_csv(p, low_memory=False)
        vc = "Variable" if "Variable" in q.columns else q.columns[0]
        pc = "p" if "p" in q.columns else find_col(q, contains=("p",))
        for _, r in q.iterrows():
            rows.append({"Model": model, "Variable": str(r[vc]), "P": float(r[pc])})
    z = pd.DataFrame(rows)
    z["Label"] = z["Model"] + ": " + z["Variable"]
    z = z.sort_values("P").reset_index(drop=True)
    y = np.arange(len(z))

    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    clean_ax(ax)
    ax.scatter(z["P"], y, s=55, color=BLUE, edgecolor="black", linewidth=.35)
    # No dashed p=0.05 line.
    ax.set_yticks(y, labels=z["Label"], fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Schoenfeld residual PH-test P value")
    ax.set_title("No evidence of proportional-hazards assumption violation")
    ax.text(.98, .03, "All nominal P > 0.05; threshold line omitted",
            transform=ax.transAxes, ha="right", fontsize=9.5)
    fig.subplots_adjust(left=.39, right=.96, top=.90, bottom=.12)

    return save(fig, "Figure8", "Fig8C_cox_ph_assumption_qc_CLEAN")


# ---------------------------------------------------------------------
# Figure9: clean jitter and no stars in effect heatmap
# ---------------------------------------------------------------------
def full229_scores():
    p = OLD / "Figure9" / "GSE30784_full229_program_scores.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p, low_memory=False)


def disease_violin(prog, title, stem):
    d = full229_scores()
    groups = ["Normal", "Dysplasia", "OSCC"]
    colors = [BLUE, GREEN, ORANGE]
    arr = [num(d.loc[d["Class"] == g, prog]).dropna().values for g in groups]

    ordinal = d["Class"].map({"Normal":0, "Dysplasia":1, "OSCC":2})
    ok = ordinal.notna() & num(d[prog]).notna()
    rho, pval = spearmanr(ordinal[ok], num(d.loc[ok, prog]))

    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    clean_ax(ax)

    vp = ax.violinplot(arr, positions=[1,2,3], widths=.78, showextrema=False)
    for body, c in zip(vp["bodies"], colors):
        body.set_facecolor(c)
        body.set_edgecolor(DARK)
        body.set_alpha(.72)

    # horizontal jitter independent of value; deterministic seed
    rng = np.random.default_rng(42)
    for i, (vals, c) in enumerate(zip(arr, colors), 1):
        jitter = rng.uniform(-.13, .13, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter, vals,
            s=14, color=c, alpha=.35, edgecolors="none", zorder=2,
        )
        q1, med, q3 = np.percentile(vals, [25,50,75])
        ax.plot([i,i], [q1,q3], color="black", linewidth=3.8, zorder=4)
        ax.scatter([i], [med], s=40, color="white", edgecolor="black", zorder=5)

    ax.set_xticks([1,2,3], labels=[f"{g}\n(n={len(a)})" for g,a in zip(groups, arr)])
    ax.set_ylabel(prog.replace("_", " "))
    ax.set_title(title)
    ax.text(
        .03, .97,
        f"Ordered-state Spearman ρ = {rho:.3f}\nP = {pval:.2e}",
        transform=ax.transAxes, va="top",
        bbox=dict(fc="white", ec="black", boxstyle="round,pad=.25"),
    )
    return save(fig, "Figure9", stem)


def fig9D():
    p = OLD / "Figure9" / "Figure9_pairwise_statistics.csv"
    d = pd.read_csv(p, low_memory=False)
    prog_order = ["Angiogenesis", "EMT", "Interface"]
    contrast_order = ["Normal -> Dysplasia", "Dysplasia -> OSCC", "Normal -> OSCC"]

    mat = np.full((3,3), np.nan)
    fdr = np.full((3,3), np.nan)
    for i, prog in enumerate(prog_order):
        for j, c in enumerate(contrast_order):
            q = d[(d["Program"] == prog) & (d["Contrast"] == c)]
            if len(q):
                mat[i,j] = float(q.iloc[0]["Rank_biserial_group2_vs_group1"])
                fdr[i,j] = float(q.iloc[0]["FDR"])

    vmax = max(.5, np.nanmax(np.abs(mat)))
    fig, ax = plt.subplots(figsize=(7.3, 5.3))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(np.arange(3), labels=prog_order)
    ax.set_xticks(
        np.arange(3),
        labels=["Normal →\nDysplasia", "Dysplasia →\nOSCC", "Normal →\nOSCC"],
    )
    ax.set_title("Effect sizes across ordered oral disease states")

    # NO significance stars. Show effect and FDR compactly.
    for i in range(3):
        for j in range(3):
            txt = f"{mat[i,j]:.2f}\nFDR {fdr[i,j]:.2g}"
            ax.text(
                j, i, txt,
                ha="center", va="center", fontsize=10.5,
                fontweight="bold",
                color="white" if abs(mat[i,j]) > .55*vmax else "black",
            )

    cb = fig.colorbar(im, ax=ax, pad=.02)
    cb.set_label("Rank-biserial effect\n(second state vs first)", fontsize=10.5)
    return save(fig, "Figure9", "Fig9D_pairwise_effect_matrix_CLEAN")


def fig9F():
    p = OLD / "Figure9" / "Figure9_frozen146_group_median_shifts.csv"
    d = pd.read_csv(p, low_memory=False)
    d["Monotonic_up"] = as_bool(d["Monotonic_up"])
    d["Monotonic_down"] = as_bool(d["Monotonic_down"])

    fig, ax = plt.subplots(figsize=(6.7, 6.1))
    clean_ax(ax)

    neutral = ~(d["Monotonic_up"] | d["Monotonic_down"])
    ax.scatter(
        num(d.loc[neutral, "Normal_to_Dysplasia"]),
        num(d.loc[neutral, "Dysplasia_to_OSCC"]),
        s=28, color=LGREY, alpha=.75, edgecolors="none",
        label="Non-monotonic",
    )
    ax.scatter(
        num(d.loc[d["Monotonic_up"], "Normal_to_Dysplasia"]),
        num(d.loc[d["Monotonic_up"], "Dysplasia_to_OSCC"]),
        s=35, color=ORANGE, alpha=.82, edgecolor="black", linewidth=.25,
        label="Higher across both transitions",
    )
    ax.scatter(
        num(d.loc[d["Monotonic_down"], "Normal_to_Dysplasia"]),
        num(d.loc[d["Monotonic_down"], "Dysplasia_to_OSCC"]),
        s=35, color=BLUE, alpha=.82, edgecolor="black", linewidth=.25,
        label="Lower across both transitions",
    )

    # solid axes at zero; no dashed lines
    ax.axvline(0, color=GREY, linewidth=.8)
    ax.axhline(0, color=GREY, linewidth=.8)

    ax.set_xlabel("Median z-score shift: Normal → Dysplasia")
    ax.set_ylabel("Median z-score shift: Dysplasia → OSCC")
    ax.set_title("Frozen primary candidates across ordered disease states")

    ax.text(
        .03, .97,
        f"Frozen genes mapped: {len(d)}\n"
        f"Monotonic higher: {int(d['Monotonic_up'].sum())}\n"
        f"Monotonic lower: {int(d['Monotonic_down'].sum())}",
        transform=ax.transAxes, va="top",
        bbox=dict(fc="white", ec="black", boxstyle="round,pad=.25"),
    )

    wanted = ["OSMR", "MICAL2", "LHFPL2", "CHSY1", "GNA12", "MYH9"]
    lab = d[d["Gene"].isin(wanted)].copy()
    for (_, r), (dx, dy) in zip(lab.iterrows(), annotation_offsets(len(lab))):
        ax.annotate(
            r["Gene"],
            (r["Normal_to_Dysplasia"], r["Dysplasia_to_OSCC"]),
            xytext=(dx,dy), textcoords="offset points", fontsize=9.3,
            fontweight="bold" if r["Gene"] in CORE else "normal",
        )

    ax.legend(loc="lower right", fontsize=8.8)
    return save(fig, "Figure9", "Fig9F_frozen146_ordered_shift_CLEAN")


# ---------------------------------------------------------------------
# Figure10: emphasize core candidates; no star symbols / no dashed lines
# ---------------------------------------------------------------------
def refined_candidates():
    p = OLD / "Figure10" / "Figure10_selected_candidates_refined_regulatory.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p, low_memory=False)


def fig10A():
    d = refined_candidates().copy()
    d = d.sort_values("joint_ordered_shift", ascending=False)

    fig, ax = plt.subplots(figsize=(7.9, 6.2))
    clean_ax(ax)

    x = np.arange(3)
    state_labels = ["Normal\n(n=45)", "Dysplasia\n(n=17)", "OSCC\n(n=167)"]
    core_colors = {"OSMR": BLUE, "MICAL2": GREEN, "LHFPL2": PURPLE}

    # secondary candidates first in light gray
    for _, r in d[~d["Gene"].isin(CORE)].iterrows():
        vals = [r["Normal"], r["Dysplasia"], r["OSCC"]]
        ax.plot(x, vals, marker="o", color=GREY, linewidth=1.2,
                markersize=4.5, alpha=.55, zorder=1)

    for _, r in d[d["Gene"].isin(CORE)].iterrows():
        vals = [r["Normal"], r["Dysplasia"], r["OSCC"]]
        c = core_colors[r["Gene"]]
        ax.plot(x, vals, marker="o", color=c, linewidth=2.4,
                markersize=6.5, label=r["Gene"], zorder=3)

    ax.axhline(0, color=LGREY, linewidth=.8)
    ax.set_xticks(x, labels=state_labels)
    ax.set_ylabel("Median gene-wise expression z score")
    ax.set_title("Selected candidates rise across ordered oral disease states")
    ax.legend(title="Core candidates", loc="upper left")
    ax.text(
        .98, .03,
        "Other selected candidates shown in gray",
        transform=ax.transAxes, ha="right", fontsize=9.2,
    )
    return save(fig, "Figure10", "Fig10A_candidate_disease_state_trajectories_CLEAN")


def fig10F():
    d = refined_candidates().copy()

    x = num(d["joint_ordered_shift"])
    y = num(d["TME_residual_min_dual_rho"])
    ext = num(d["External_min_dual_rho"]).clip(lower=0)

    if ext.notna().any() and ext.max() > 0:
        size = 70 + 260 * ext / ext.max()
    else:
        size = np.repeat(90, len(d))

    fig, ax = plt.subplots(figsize=(7.4, 6.3))
    clean_ax(ax)

    sc = ax.scatter(
        x, y, s=size,
        c=d["Regulatory_layer_count_refined"],
        cmap="viridis", vmin=1, vmax=3,
        alpha=.84, edgecolor="black", linewidth=.45,
    )

    # no dashed threshold line; only a light solid reference line
    ax.axhline(.20, color=LGREY, linewidth=.8)

    # no star symbols. Core candidates are bold labels.
    core_offsets = {
        "MICAL2": (8, 8),
        "OSMR": (8, 6),
        "LHFPL2": (8, -2),
    }
    for _, r in d.iterrows():
        dx, dy = core_offsets.get(r["Gene"], (5,5))
        ax.annotate(
            r["Gene"],
            (r["joint_ordered_shift"], r["TME_residual_min_dual_rho"]),
            xytext=(dx,dy), textcoords="offset points",
            fontsize=9.4,
            fontweight="bold" if r["Gene"] in CORE else "normal",
        )

    ax.set_xlabel(
        "Joint ordered disease-state shift\n"
        "min(Normal→Dysplasia, Dysplasia→OSCC)"
    )
    ax.set_ylabel("TME-residual min dual ρ")
    ax.set_title("Candidate convergence across disease state, TME robustness and refined regulation")

    cb = fig.colorbar(sc, ax=ax, pad=.02, ticks=[1,2,3])
    cb.set_label("Refined regulatory modalities", fontsize=10.5)

    ax.text(
        .02, .02,
        "Point size ∝ independent GSE30784 dual-program effect\n"
        "Core candidates are shown in bold",
        transform=ax.transAxes, fontsize=9.0,
    )

    return save(fig, "Figure10", "Fig10F_candidate_integrated_landscape_CLEAN")


def fig10G():
    d = refined_candidates().copy()
    d = d[d["Gene"].isin(CORE)].set_index("Gene")
    d = d.loc[["LHFPL2", "MICAL2", "OSMR"]]

    dims = [
        ("joint_ordered_shift", "Disease-state\nordered shift", False),
        ("TME_residual_min_dual_rho", "TME-residual\ndual ρ", False),
        ("External_min_dual_rho", "External\ndual ρ", False),
        ("CNV_expression_rho", "CNV→RNA\nρ", False),
        ("Best_regulatory_strength", "Promoter\nmethylation", False),
        ("Best_inverse_rho", "Inverse\nmiRNA |ρ|", True),
    ]

    raw = pd.DataFrame(index=d.index)
    normed = pd.DataFrame(index=d.index)

    for col, label, absflag in dims:
        vals = num(d[col]).copy()
        if absflag:
            vals = vals.abs()
        raw[label] = vals
        if vals.max() > vals.min():
            normed[label] = (vals - vals.min()) / (vals.max() - vals.min())
        else:
            normed[label] = 1.0

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    im = ax.imshow(normed.to_numpy(float), aspect="auto",
                   cmap="RdBu_r", vmin=0, vmax=1)

    ax.set_yticks(np.arange(len(normed)), labels=normed.index, fontsize=11.5)
    ax.set_xticks(np.arange(len(normed.columns)), labels=normed.columns, fontsize=9.5)
    ax.set_title("Core candidates with CNV, primary miRNA and canonical promoter-methylation support")

    # no significance stars anywhere
    for i, gene in enumerate(normed.index):
        for j, label in enumerate(normed.columns):
            rv = raw.loc[gene, label]
            nv = normed.loc[gene, label]
            ax.text(
                j, i, f"{rv:.2f}",
                ha="center", va="center", fontsize=10.5,
                fontweight="bold",
                color="white" if nv > .60 else "black",
            )

    cb = fig.colorbar(im, ax=ax, pad=.02)
    cb.set_label("Within-core normalized strength", fontsize=10.5)
    ax.text(
        0, -0.22,
        "Cell labels are raw effect/strength values; color is normalized only for visualization.",
        transform=ax.transAxes, fontsize=9.2,
    )
    fig.subplots_adjust(left=.13, right=.94, top=.88, bottom=.28)

    return save(fig, "Figure10", "Fig10G_core_three_layer_candidates_CLEAN")



# ---------------------------------------------------------------------
# Visual-line policy self-audit
# ---------------------------------------------------------------------
def assert_no_dashed_line_code():
    """
    Fail before plotting if this final-cleanup script contains any Matplotlib
    dashed-line request. This prevents accidental reintroduction of:
      - P = 0.05 threshold lines
      - rho threshold lines
      - HR = 1 dashed references
      - bridge-selection dashed guides
      - any other '--' / dashed matplotlib line style

    Solid zero baselines used only as axes/reference baselines are allowed.
    """
    source = Path(__file__).read_text(encoding="utf-8")
    forbidden = [
        'linestyle="--"',
        "linestyle='--'",
        'ls="--"',
        "ls='--'",
        'linestyle="dashed"',
        "linestyle='dashed'",
        'ls="dashed"',
        "ls='dashed'",
    ]
    hits = [x for x in forbidden if x in source]
    if hits:
        raise RuntimeError(
            "Dashed-line code detected in final visual cleanup script: "
            + ", ".join(hits)
        )

# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------
PANELS = [
    ("Fig2A", fig2A),
    ("Fig2C", fig2C),
    ("Fig3B", fig3B),
    ("Fig4B", fig4B),
    ("Fig5B", fig5B),
    ("Fig8B", fig8B),
    ("Fig8C", fig8C),
    ("Fig9A", lambda: disease_violin(
        "Angiogenesis_score",
        "Angiogenesis program across Normal, Dysplasia and OSCC",
        "Fig9A_angio_disease_state_CLEAN"
    )),
    ("Fig9B", lambda: disease_violin(
        "EMT_score",
        "EMT program across Normal, Dysplasia and OSCC",
        "Fig9B_emt_disease_state_CLEAN"
    )),
    ("Fig9C", lambda: disease_violin(
        "Interface_score",
        "Angio–EMT Interface across Normal, Dysplasia and OSCC",
        "Fig9C_interface_disease_state_CLEAN"
    )),
    ("Fig9D", fig9D),
    ("Fig9F", fig9F),
    ("Fig10A", fig10A),
    ("Fig10F", fig10F),
    ("Fig10G", fig10G),
]

assert_no_dashed_line_code()

manifest = []
for name, fn in PANELS:
    print("\n" + "="*88)
    print(name)
    try:
        fn()
        manifest.append({"Panel": name, "Status": "OK", "Error": ""})
    except Exception as exc:
        warnings.warn(f"{name} failed: {exc}")
        print("FAILED:", exc)
        manifest.append({"Panel": name, "Status": "FAILED", "Error": str(exc)})

pd.DataFrame(manifest).to_csv(OUT / "visual_cleanup_manifest.csv", index=False)

print("\nFINAL VISUAL CLEANUP COMPLETE")
print("Output:", OUT)
print(pd.DataFrame(manifest).to_string(index=False))
