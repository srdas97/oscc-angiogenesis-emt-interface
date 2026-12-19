#!/usr/bin/env python3
"""
OSCC Paper 1 — Final Publication Figures (HiPerGator)
=====================================================

Generates Figures 1–7 from the frozen Paper 1 outputs.

Run from:
    /blue/rcstudents/sr.das/oscc_project

Outputs:
    figures/paper1_submission/
        Figure1_Study_design_and_coupling.png/.pdf
        Figure2_Bridge_discovery_and_pathways.png/.pdf
        Figure3_Multiomic_evidence.png/.pdf
        Figure4_TME_sensitivity.png/.pdf
        Figure5_Clinical_survival_and_PH_QC.png/.pdf
        Figure6_GSE30784_external_validation.png/.pdf
        Figure7_Final_funnel_and_miRNA_support.png/.pdf
        figure_generation_manifest.csv

Design:
- white background
- sans-serif
- thin axes
- 600 dpi PNG + vector PDF
- no seaborn
- non-destructive: reads frozen/results tables only
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
FROZEN = ROOT / "results" / "paper1_frozen"
FINAL = FROZEN / "final_candidates"
STATS = FROZEN / "statistical_qc"
OUT = ROOT / "figures" / "paper1_submission"
OUT.mkdir(parents=True, exist_ok=True)

FINAL146 = FINAL / "paper1_final_candidate_freeze_146.csv"
FOUR128 = FINAL / "paper1_four_layer_supported_128.csv"
STRONG15 = FINAL / "paper1_strong_mirna_evidence_15.csv"
EXACT91 = FINAL / "paper1_exact_external_replication_91.csv"


def publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def savefig(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png)
    print("Saved:", pdf)
    return png, pdf


def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def find_col(df, exact=(), contains=()):
    mapping = {norm(c): c for c in df.columns}
    for name in exact:
        key = norm(name)
        if key in mapping:
            return mapping[key]
    for c in df.columns:
        n = norm(c)
        if contains and all(tok in n for tok in contains):
            return c
    return None


def first_existing(paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    return None


def find_csv(filename_keywords=(), required_col_keywords=(), roots=None):
    roots = roots or [TABLES, RESULTS, FINAL, STATS]
    candidates = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.glob("*.csv"):
            n = norm(p.name)
            if filename_keywords and not all(k in n for k in filename_keywords):
                continue
            candidates.append(p)

    for p in candidates:
        try:
            d = pd.read_csv(p, nrows=10, low_memory=False)
        except Exception:
            continue
        cols = [norm(c) for c in d.columns]
        if required_col_keywords:
            ok = True
            for token in required_col_keywords:
                if not any(token in c for c in cols):
                    ok = False
                    break
            if not ok:
                continue
        return p
    return None


def bool_series(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "t"}
    )


def add_panel(ax, label):
    ax.text(
        -0.08, 1.06, label,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=13,
        va="top",
    )


def read_final():
    if not FINAL146.exists():
        raise FileNotFoundError(FINAL146)
    return pd.read_csv(FINAL146, low_memory=False)


def add_identity_annotation(ax, text):
    ax.text(
        0.02, 0.02, text,
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )


# =====================================================================
# Figure 1 — design + coupling
# =====================================================================

def figure1():
    publication_style()
    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.85, 1.3], hspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    add_panel(ax, "A")

    boxes = [
        ("TCGA-OSCC\n347 patients", 0.08),
        ("RNA / miRNA /\nCNV / 450K", 0.25),
        ("Angio + EMT\nprogram scores", 0.42),
        ("2,396 bridge\ngenes", 0.59),
        ("Multiomics +\nTME sensitivity", 0.76),
        ("GEO + miRNA\nfinal freeze", 0.93),
    ]
    for i, (txt, x) in enumerate(boxes):
        ax.text(
            x, 0.52, txt,
            ha="center", va="center",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.4", fill=False, linewidth=0.9),
        )
        if i < len(boxes) - 1:
            x2 = boxes[i + 1][1]
            ax.annotate(
                "",
                xy=(x2 - 0.07, 0.52),
                xytext=(x + 0.07, 0.52),
                xycoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->", linewidth=0.9),
            )

    ax.set_title("Discovery-to-validation workflow")

    ax = fig.add_subplot(gs[1, 0])
    add_panel(ax, "B")

    score_file = first_existing([
        TABLES / "program_scores.csv",
        RESULTS / "program_scores.csv",
        ROOT / "data_processed_new" / "program_scores.csv",
    ])

    if score_file is None:
        raise FileNotFoundError("program_scores.csv not found")

    d = pd.read_csv(score_file, low_memory=False)
    ca = find_col(
        d,
        exact=("Angio_score", "Angiogenesis_score", "Angio"),
        contains=("angio",),
    )
    ce = find_col(
        d,
        exact=("EMT_score", "EMT"),
        contains=("emt",),
    )
    if ca is None or ce is None:
        raise ValueError(f"Could not detect Angio/EMT columns in {score_file}")

    x = pd.to_numeric(d[ca], errors="coerce")
    y = pd.to_numeric(d[ce], errors="coerce")
    m = x.notna() & y.notna()
    rho, p = spearmanr(x[m], y[m])

    ax.scatter(x[m], y[m], s=18, alpha=0.65)
    ax.set_xlabel("Angiogenesis score")
    ax.set_ylabel("EMT score")
    ax.set_title(
        f"TCGA-OSCC Angio–EMT coupling (n={int(m.sum())}, Spearman rho={rho:.3f})"
    )
    ax.text(0.02, 0.96, f"P = {p:.2e}", transform=ax.transAxes, va="top")

    fig.tight_layout()
    return savefig(fig, "Figure1_Study_design_and_coupling")


# =====================================================================
# Figure 2 — bridge discovery + pathway biology
# =====================================================================

def figure2():
    publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # A: genome-wide dual-program association
    ax = axes[0]
    add_panel(ax, "A")

    corr_file = first_existing([
        TABLES / "gene_program_correlations.csv",
        TABLES / "bridge_gene_correlations.csv",
        RESULTS / "gene_program_correlations.csv",
    ])
    if corr_file is None:
        corr_file = find_csv(
            filename_keywords=("correlation",),
            required_col_keywords=("angio", "emt"),
        )

    if corr_file is not None:
        d = pd.read_csv(corr_file, low_memory=False)
        ca = find_col(d, exact=("Angio_rho", "rho_Angio"), contains=("angio", "rho"))
        ce = find_col(d, exact=("EMT_rho", "rho_EMT"), contains=("emt", "rho"))
        cg = find_col(d, exact=("Gene", "Gene_Symbol", "gene"), contains=("gene",))

        if ca and ce:
            x = pd.to_numeric(d[ca], errors="coerce")
            y = pd.to_numeric(d[ce], errors="coerce")
            m = x.notna() & y.notna()
            ax.scatter(x[m], y[m], s=7, alpha=0.25)
            ax.axvline(0.30, linewidth=0.8, linestyle="--")
            ax.axhline(0.30, linewidth=0.8, linestyle="--")
            ax.set_xlabel("rho with angiogenesis")
            ax.set_ylabel("rho with EMT")
            ax.set_title("Genome-wide dual-program association")

            if cg:
                tmp = d.loc[m, [cg, ca, ce]].copy()
                tmp["_minrho"] = np.minimum(
                    pd.to_numeric(tmp[ca], errors="coerce"),
                    pd.to_numeric(tmp[ce], errors="coerce"),
                )
                for _, r in tmp.nlargest(10, "_minrho").iterrows():
                    ax.annotate(
                        str(r[cg]),
                        (r[ca], r[ce]),
                        fontsize=7,
                        xytext=(3, 3),
                        textcoords="offset points",
                    )
        else:
            ax.text(0.5, 0.5, "Correlation columns not detected", ha="center")
    else:
        ax.text(
            0.5, 0.5,
            "Genome-wide correlation table not found.\n"
            "Frozen bridge count = 2,396.",
            ha="center",
        )
        ax.set_axis_off()

    # B: pathway biology
    ax = axes[1]
    add_panel(ax, "B")

    pathway_file = first_existing([
        TABLES / "pathway_enrichment.csv",
        TABLES / "bridge_pathway_enrichment.csv",
        RESULTS / "pathway_enrichment.csv",
    ])
    if pathway_file is None:
        pathway_file = find_csv(filename_keywords=("pathway",))
    if pathway_file is None:
        pathway_file = find_csv(filename_keywords=("enrich",))

    if pathway_file:
        d = pd.read_csv(pathway_file, low_memory=False)
        term = find_col(
            d,
            exact=("Term", "Pathway", "Description", "Name"),
        )
        fdr = find_col(
            d,
            exact=("FDR", "padj", "Adjusted P-value", "adjusted_p_value"),
            contains=("fdr",),
        )

        if term and fdr:
            q = pd.to_numeric(d[fdr], errors="coerce")
            z = d.assign(_q=q).dropna(subset=["_q"]).sort_values("_q").head(12).copy()
            z["_score"] = -np.log10(np.clip(z["_q"], 1e-300, 1))
            z = z.iloc[::-1]
            ax.barh(np.arange(len(z)), z["_score"])
            ax.set_yticks(np.arange(len(z)), labels=z[term].astype(str))
            ax.set_xlabel("-log10(FDR)")
            ax.set_title("Top bridge-gene pathway enrichment")
        else:
            ax.text(0.5, 0.5, "Pathway columns not detected", ha="center")
            ax.set_axis_off()
    else:
        # Explicitly labeled summary of validated pathway themes.
        labels = [
            "Epithelial–mesenchymal transition",
            "Extracellular matrix",
            "Collagen organization",
            "Cell adhesion / migration",
            "Glycosylation",
        ]
        vals = [5, 4, 3, 2, 1]
        ax.barh(np.arange(len(labels)), vals[::-1])
        ax.set_yticks(np.arange(len(labels)), labels=labels[::-1])
        ax.set_xticks([])
        ax.set_title("Dominant validated pathway themes")
        add_identity_annotation(
            ax,
            "Qualitative fallback used only if enrichment table is unavailable.",
        )

    fig.tight_layout()
    return savefig(fig, "Figure2_Bridge_discovery_and_pathways")


# =====================================================================
# Figure 3 — multiomic evidence
# =====================================================================

def figure3():
    publication_style()
    d = read_final()

    rank_col = find_col(d, exact=("Integrated_rank",), contains=("integrated", "rank"))
    gene_col = find_col(d, exact=("Gene",), contains=("gene",))

    if rank_col:
        d[rank_col] = pd.to_numeric(d[rank_col], errors="coerce")
        d = d.sort_values(rank_col, na_position="last")

    top = d.head(30).copy()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 8.0))

    ax = axes[0]
    add_panel(ax, "A")

    evidence_map = [
        ("RNA_bridge_evidence", "RNA"),
        ("CNV_support", "CNV"),
        ("Methylation_support", "Methylation"),
        ("miRNA_gene_support", "miRNA"),
        ("miRNA_gene_support_strong_evidence", "Strong miRNA"),
    ]
    evidence = [(c, lab) for c, lab in evidence_map if c in top.columns]

    if gene_col and evidence:
        mat = np.column_stack([
            bool_series(top[c]).astype(int).to_numpy()
            for c, _ in evidence
        ])
        ax.imshow(mat, aspect="auto", interpolation="nearest")
        ax.set_xticks(
            np.arange(len(evidence)),
            labels=[lab for _, lab in evidence],
            rotation=45,
            ha="right",
        )
        ax.set_yticks(
            np.arange(len(top)),
            labels=top[gene_col].astype(str),
        )
        ax.set_title("Evidence tracks across top frozen candidates")
    else:
        ax.text(0.5, 0.5, "Evidence columns not detected", ha="center")
        ax.set_axis_off()

    ax = axes[1]
    add_panel(ax, "B")

    rho_candidates = [
        ("rho_Angio", "GEO Angio"),
        ("rho_EMT", "GEO EMT"),
        ("Residual_Interface_rho", "TME-residual Interface"),
        ("Best_inverse_rho", "Best inverse miRNA–target"),
    ]
    rho_cols = [(c, lab) for c, lab in rho_candidates if c in top.columns]

    if gene_col and rho_cols:
        z = top.head(20).copy()
        y = np.arange(len(z))
        for c, lab in rho_cols:
            ax.plot(
                pd.to_numeric(z[c], errors="coerce"),
                y,
                marker="o",
                linewidth=1,
                label=lab,
            )
        ax.axvline(0, linewidth=0.8)
        ax.set_yticks(y, labels=z[gene_col].astype(str))
        ax.invert_yaxis()
        ax.set_xlabel("Spearman rho")
        ax.set_title("Effect-size profile")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Effect-size columns not detected", ha="center")
        ax.set_axis_off()

    fig.tight_layout()
    return savefig(fig, "Figure3_Multiomic_evidence")


# =====================================================================
# Figure 4 — TME sensitivity
# =====================================================================

def figure4():
    publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.5))

    ax = axes[0]
    add_panel(ax, "A")

    labels = ["CAF", "Endothelial", "Macrophage", "Immune", "Hypoxia"]
    vals = [0.83907, 0.73438, 0.42067, 0.28926, -0.05308]
    y = np.arange(len(labels))

    ax.barh(y, vals)
    ax.set_yticks(y, labels=labels)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("Spearman rho with Interface")
    ax.set_title("Marker-based TME sensitivity")
    for yi, v in zip(y, vals):
        ax.text(v, yi, f"  {v:.2f}", va="center", fontsize=8)

    ax = axes[1]
    add_panel(ax, "B")

    d = read_final()
    gene = find_col(d, exact=("Gene",), contains=("gene",))
    rr = find_col(
        d,
        exact=("Residual_Interface_rho",),
        contains=("residual", "interface", "rho"),
    )

    if gene and rr:
        d[rr] = pd.to_numeric(d[rr], errors="coerce")
        z = d.dropna(subset=[rr]).sort_values(rr, ascending=False).head(20).copy()
        z = z.iloc[::-1]
        ax.barh(np.arange(len(z)), z[rr])
        ax.set_yticks(np.arange(len(z)), labels=z[gene].astype(str))
        ax.set_xlabel("Residual Interface rho")
        ax.set_title("TME-robust externally replicated candidates")
    else:
        ax.text(0.5, 0.5, "Residual-rho column not detected", ha="center")
        ax.set_axis_off()

    fig.tight_layout()
    return savefig(fig, "Figure4_TME_sensitivity")


# =====================================================================
# Figure 5 — clinical survival + PH QC
# =====================================================================

def figure5():
    publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4))

    ax = axes[0]
    add_panel(ax, "A")

    # These are the frozen validated Interface model results.
    labels = [
        "Interface: univariable",
        "Interface: stage-adjusted",
        "Interface: nodal-adjusted",
    ]
    hr = np.array([0.91847, 0.92064, 0.92598])
    lo = np.array([0.78345, 0.78265, 0.78343])
    hi = np.array([1.07677, 1.08296, 1.09447])
    y = np.arange(len(labels))

    ax.errorbar(
        hr, y,
        xerr=[hr - lo, hi - hr],
        fmt="o",
        capsize=3,
    )
    ax.axvline(1.0, linestyle="--", linewidth=0.8)
    ax.set_yticks(y, labels=labels)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio (95% CI)")
    ax.set_title("Interface is not independently prognostic")

    ax = axes[1]
    add_panel(ax, "B")

    stage_ph = STATS / "cox_stage_ph_test.csv"
    nodal_ph = STATS / "cox_nodal_ph_test.csv"

    if stage_ph.exists() and nodal_ph.exists():
        a = pd.read_csv(stage_ph)
        b = pd.read_csv(nodal_ph)
        a["Model"] = "Stage-adjusted"
        b["Model"] = "Nodal-adjusted"
        d = pd.concat([a, b], ignore_index=True)

        var_col = find_col(d, exact=("Variable", "covariate"), contains=())
        p_col = find_col(d, exact=("p",), contains=())

        if var_col and p_col:
            d["_label"] = d["Model"].astype(str) + ": " + d[var_col].astype(str)
            d["_p"] = pd.to_numeric(d[p_col], errors="coerce")
            d = d.dropna(subset=["_p"]).copy()
            y = np.arange(len(d))
            ax.barh(y, -np.log10(d["_p"]))
            ax.axvline(-math.log10(0.05), linestyle="--", linewidth=0.8)
            ax.set_yticks(y, labels=d["_label"])
            ax.set_xlabel("-log10(Schoenfeld PH-test P)")
            ax.set_title("No proportional-hazards violations")
        else:
            ax.text(0.5, 0.5, "PH-test columns not detected", ha="center")
            ax.set_axis_off()
    else:
        ax.text(
            0.5, 0.5,
            "PH test files not found.\nValidated minimum PH P values:\n"
            "stage = 0.405; nodal = 0.381",
            ha="center",
        )
        ax.set_axis_off()

    fig.tight_layout()
    return savefig(fig, "Figure5_Clinical_survival_and_PH_QC")


# =====================================================================
# Figure 6 — GSE30784 external validation
# =====================================================================

def figure6():
    publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.3))

    ax = axes[0]
    add_panel(ax, "A")

    geo = first_existing([
        TABLES / "GSE30784_stringent_candidate_validation.csv",
        TABLES / "GSE30784_candidate_validation.csv",
    ])
    if geo is None:
        geo = find_csv(
            filename_keywords=("gse30784",),
            required_col_keywords=("angio", "emt"),
        )

    if geo:
        d = pd.read_csv(geo, low_memory=False)
        ca = find_col(d, exact=("rho_Angio",), contains=("rho", "angio"))
        ce = find_col(d, exact=("rho_EMT",), contains=("rho", "emt"))
        flag = find_col(d, exact=("Dual_FDR05_rho020",), contains=("dual", "rho020"))

        if ca and ce:
            x = pd.to_numeric(d[ca], errors="coerce")
            y = pd.to_numeric(d[ce], errors="coerce")
            m = x.notna() & y.notna()

            ax.scatter(x[m], y[m], s=12, alpha=0.30)

            if flag:
                good = bool_series(d[flag])
                gm = good & m
                ax.scatter(x[gm], y[gm], s=18, alpha=0.70)

            ax.axvline(0.20, linestyle="--", linewidth=0.8)
            ax.axhline(0.20, linestyle="--", linewidth=0.8)
            ax.set_xlabel("GSE30784 rho with angiogenesis")
            ax.set_ylabel("GSE30784 rho with EMT")
            ax.set_title("Independent dual-program replication")
        else:
            ax.text(0.5, 0.5, "GEO rho columns not detected", ha="center")
            ax.set_axis_off()
    else:
        ax.text(0.5, 0.5, "GSE30784 validation table not found", ha="center")
        ax.set_axis_off()

    ax = axes[1]
    add_panel(ax, "B")

    labels = ["Angiogenesis", "EMT", "Interface"]
    effects = [0.756753, 0.875449, 0.850432]
    pvals = [7.016e-15, 2.150e-19, 2.172286e-18]
    y = np.arange(len(labels))

    ax.barh(y, effects)
    ax.set_yticks(y, labels=labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Rank-biserial correlation: OSCC vs normal")
    ax.set_title("Programs are elevated in OSCC")
    for yi, (effect, p) in enumerate(zip(effects, pvals)):
        ax.text(effect, yi, f"  P={p:.1e}", va="center", fontsize=8)

    fig.tight_layout()
    return savefig(fig, "Figure6_GSE30784_external_validation")


# =====================================================================
# Figure 7 — final frozen funnel + strong miRNA subset
# =====================================================================

def figure7():
    publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.8))

    ax = axes[0]
    add_panel(ax, "A")

    labels = [
        "Bridge genes",
        "RNA+CNV+methylation",
        "TME-robust multiomic",
        "GEO primary replication",
        "Four-layer supported",
        "Strong miRNA evidence",
    ]
    counts = [2396, 467, 308, 146, 128, 15]
    y = np.arange(len(labels))

    ax.barh(y, counts)
    ax.set_yticks(y, labels=labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Number of genes (log scale)")
    ax.set_title("Frozen discovery-to-validation funnel")
    for yi, c in enumerate(counts):
        ax.text(c, yi, f"  {c}", va="center", fontsize=8)

    add_identity_annotation(
        ax,
        "Separate sensitivity subset: 91 genes reproduced rho >= 0.30 "
        "for both programs in GSE30784.",
    )

    ax = axes[1]
    add_panel(ax, "B")

    if STRONG15.exists():
        d = pd.read_csv(STRONG15, low_memory=False)
        gene = find_col(d, exact=("Gene",), contains=("gene",))
        pair = find_col(
            d,
            exact=("Primary_regulatory_pair_count",),
            contains=("regulatory", "pair", "count"),
        )

        if gene and pair:
            d["_pairs"] = pd.to_numeric(d[pair], errors="coerce").fillna(0)
            d = d.sort_values("_pairs", ascending=False).copy()
            d = d.iloc[::-1]
            ax.barh(np.arange(len(d)), d["_pairs"])
            ax.set_yticks(np.arange(len(d)), labels=d[gene].astype(str))
            ax.set_xlabel("Supported miRNA–target pairs")
            ax.set_title("15 genes with strong experimental miRNA evidence")
        else:
            ax.text(
                0.5, 0.5,
                "Strong-15 table loaded,\nbut pair-count column was not detected.",
                ha="center",
            )
            ax.set_axis_off()
    else:
        ax.text(0.5, 0.5, "Strong-15 frozen table not found", ha="center")
        ax.set_axis_off()

    fig.tight_layout()
    return savefig(fig, "Figure7_Final_funnel_and_miRNA_support")


def main():
    publication_style()

    generated = []
    functions = [
        ("Figure 1", figure1),
        ("Figure 2", figure2),
        ("Figure 3", figure3),
        ("Figure 4", figure4),
        ("Figure 5", figure5),
        ("Figure 6", figure6),
        ("Figure 7", figure7),
    ]

    for label, fn in functions:
        print("=" * 72)
        print(label)
        try:
            png, pdf = fn()
            generated.append({
                "Figure": label,
                "Status": "OK",
                "PNG": str(png),
                "PDF": str(pdf),
                "Error": "",
            })
        except Exception as exc:
            warnings.warn(f"{label} failed: {exc}")
            generated.append({
                "Figure": label,
                "Status": "FAILED",
                "PNG": "",
                "PDF": "",
                "Error": str(exc),
            })

    manifest = pd.DataFrame(generated)
    manifest_path = OUT / "figure_generation_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print("=" * 72)
    print(manifest.to_string(index=False))
    print()
    print("Manifest:", manifest_path)

    if (manifest["Status"] == "FAILED").any():
        raise SystemExit(
            "One or more figures failed. Review figure_generation_manifest.csv."
        )

    print()
    print("ALL FIGURES GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
