#!/usr/bin/env python3
"""
Paper 1 — scientifically meaningful key-paper-style figures (v4)
=================================================================

Visual benchmark:
Simkin et al., Nature Genetics (2026)
DOI: 10.1038/s41588-026-02723-7

IMPORTANT:
This version does NOT try to copy the spatial-paper panel content.
Instead, it borrows only the visual grammar:
  - compact lower-case panel labels
  - restrained pastel palette
  - thin axes / white background
  - one dominant biological result per panel
  - no decorative workflow cartoons
  - no redundant QC panels in main figures

Every main figure answers one biological question in the OSCC bulk-multiomics
study.

Figure 1: Is Angio–EMT a coherent transcriptional state in TCGA-OSCC?
Figure 2: Which genes bridge both programs and what biology do they encode?
Figure 3: How much persists after accounting for TME programs?
Figure 4: Which candidates have coherent regulatory multiomic support?
Figure 5: Which effects reproduce in independent GSE30784?
Figure 6: Which genes show the strongest convergence of independent evidence?

Outputs:
  figures/paper1_meaningful_v4/
    Figure1_Angio_EMT_state.png/.pdf
    Figure2_Bridge_biology.png/.pdf
    Figure3_TME_robustness.png/.pdf
    Figure4_Regulatory_multiomics.png/.pdf
    Figure5_External_validation.png/.pdf
    Figure6_Integrated_prioritization.png/.pdf
    figure_manifest.csv
    detected_inputs.txt

PNG: 600 dpi
PDF: vector where practical
No seaborn.
No new binary biological thresholds are introduced.
The frozen 146-gene primary set is not modified.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"
OUT = ROOT / "figures" / "paper1_meaningful_v4"
OUT.mkdir(parents=True, exist_ok=True)

RNA_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"
TCGA_SCORES = TABLES / "program_scores.csv"
TME_SCORES = TABLES / "tme_patient_scores.csv"
FINAL146 = V2 / "final146_separate_tme_residualization.csv"
METH = V2 / "methylation_regulatory_gene_summary.csv"
MIRNA = TABLES / "mirna_gene_level_summary.csv"
CNV = TABLES / "cnv_expression_associations.csv"
GEO_VALID = TABLES / "GSE30784_stringent_candidate_validation.csv"

# Restrained palette inspired by the benchmark paper, not copied artwork.
BLUE = "#88CCEE"
ORANGE = "#FD8D3C"
PINK = "#FC9272"
GREEN = "#74C476"
PURPLE = "#7A5195"
YELLOW = "#DDCC77"
RED = "#D95F59"
GREY = "#BDBDBD"
LGREY = "#E9E9E9"
DARK = "#333333"


def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def clean_gene(x):
    if pd.isna(x):
        return np.nan
    return re.sub(r"\.\d+$", "", str(x).strip().upper())


def tcga_patient(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    m = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", s)
    return m.group(1) if m else s[:12]


def read(path):
    if not Path(path).exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)


def find_col(df, exact=(), contains=(), excludes=()):
    mp = {norm(c): c for c in df.columns}
    for x in exact:
        k = norm(x)
        if k in mp:
            return mp[k]
    for c in df.columns:
        n = norm(c)
        if contains and all(t in n for t in contains) and not any(e in n for e in excludes):
            return c
    return None


def gene_col(df):
    return find_col(df, exact=("Gene", "Gene_Symbol", "gene"), contains=("gene",))


def num(x):
    return pd.to_numeric(x, errors="coerce")


def as_bool(x):
    if pd.api.types.is_bool_dtype(x):
        return x.fillna(False)
    return x.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "t"])


def theme():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 7.2,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.8,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def clean_ax(ax, grid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=.6, length=2.5)
    if grid:
        ax.grid(axis="y", color="#EEEEEE", linewidth=.45, zorder=0)


def panel(ax, label, x=-0.10, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="top", ha="left")


def save(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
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
                d = pd.read_csv(p, nrows=5, low_memory=False)
                a = find_col(d, contains=("angio", "rho"))
                e = find_col(d, contains=("emt", "rho"))
                if a and e:
                    return p
            except Exception:
                pass
    # fallback
    for p in sorted(TABLES.glob("*.csv")):
        try:
            d = pd.read_csv(p, nrows=5, low_memory=False)
        except Exception:
            continue
        a = find_col(d, contains=("angio", "rho"))
        e = find_col(d, contains=("emt", "rho"))
        if a and e:
            try:
                nrows = sum(1 for _ in open(p, "rb")) - 1
            except Exception:
                nrows = 0
            if nrows > 1000:
                return p
    return None


def locate_pathway_table():
    preferred = [
        TABLES / "pathway_enrichment.csv",
        TABLES / "bridge_pathway_enrichment.csv",
        RESULTS / "pathway_enrichment.csv",
    ]
    for p in preferred:
        if p.exists():
            return p
    for p in sorted(TABLES.glob("*.csv")):
        n = norm(p.name)
        if "pathway" in n or "enrich" in n:
            return p
    return None


BRIDGE_FILE = locate_bridge_table()
PATHWAY_FILE = locate_pathway_table()


def load_rna():
    d = read(RNA_FILE)
    first = d.columns[0]
    genes = d[first].map(clean_gene)
    x = d.drop(columns=[first]).apply(pd.to_numeric, errors="coerce")
    x.index = genes
    x = x.loc[x.index.notna()].groupby(level=0).median()
    x.columns = [tcga_patient(c) for c in x.columns]
    x = x.T.groupby(level=0).median().T
    return x


def load_tcga_scores():
    d = read(TCGA_SCORES)
    pid = find_col(d, exact=("Patient", "patient_id", "sample", "sample_id", "bcr_patient_barcode"))
    if pid is None:
        pid = d.columns[0]
    a = find_col(d, exact=("Angio_score", "Angiogenesis_score"), contains=("angio",))
    e = find_col(d, exact=("EMT_score",), contains=("emt",))
    i = find_col(d, exact=("Interface_score",), contains=("interface",))
    if a is None or e is None:
        raise ValueError("Angio/EMT score columns not detected in program_scores.csv")
    out = pd.DataFrame({
        "Patient": d[pid].map(tcga_patient),
        "Angio": num(d[a]),
        "EMT": num(d[e]),
    })
    if i:
        out["Interface"] = num(d[i])
    else:
        raw = (out["Angio"] + out["EMT"]) / 2
        out["Interface"] = (raw - raw.mean()) / raw.std(ddof=1)
    return out.drop_duplicates("Patient")


def load_signatures():
    p = V2 / "signature_gene_sets.csv"
    d = read(p)
    pc = find_col(d, exact=("Program",), contains=("program",))
    gc = gene_col(d)
    ang = d.loc[d[pc].astype(str).str.contains("angio", case=False, na=False), gc].map(clean_gene).tolist()
    emt = d.loc[d[pc].astype(str).str.fullmatch("EMT", case=False, na=False), gc].map(clean_gene).tolist()
    return ang, emt


def load_bridge():
    if BRIDGE_FILE is None:
        raise FileNotFoundError("Genome-wide Angio/EMT correlation table not detected.")
    d = read(BRIDGE_FILE)
    gc = gene_col(d)
    if gc is None:
        gc = d.columns[0]
    a = find_col(d, exact=("Angio_rho", "rho_Angio"), contains=("angio", "rho"))
    e = find_col(d, exact=("EMT_rho", "rho_EMT"), contains=("emt", "rho"))
    d["Gene"] = d[gc].map(clean_gene)
    d["Angio_rho_plot"] = num(d[a])
    d["EMT_rho_plot"] = num(d[e])
    d["min_rho"] = d[["Angio_rho_plot", "EMT_rho_plot"]].min(axis=1)
    return d


def load_final146():
    d = read(FINAL146)
    gc = gene_col(d)
    d["Gene"] = d[gc].map(clean_gene)
    return d


def get_discovery_cols(d):
    a = find_col(d, exact=("Angio_rho", "Discovery_Angio_rho"),
                 contains=("angio", "rho"), excludes=("residual", "geo", "gse", "external"))
    e = find_col(d, exact=("EMT_rho", "Discovery_EMT_rho"),
                 contains=("emt", "rho"), excludes=("residual", "geo", "gse", "external"))
    return a, e


def get_external_cols(d):
    a = None
    e = None
    for c in d.columns:
        n = norm(c)
        if "rho" in n and "angio" in n and any(t in n for t in ["geo", "gse", "external", "validation"]):
            a = c
            break
    for c in d.columns:
        n = norm(c)
        if "rho" in n and "emt" in n and any(t in n for t in ["geo", "gse", "external", "validation"]):
            e = c
            break
    # final freeze often stores external effects simply as rho_Angio/rho_EMT
    if a is None:
        a = find_col(d, exact=("rho_Angio",), contains=("rho", "angio"))
    if e is None:
        e = find_col(d, exact=("rho_EMT",), contains=("rho", "emt"))
    return a, e


def merge_evidence():
    d = load_final146()

    # GEO
    if GEO_VALID.exists():
        g = read(GEO_VALID)
        gg = gene_col(g)
        if gg:
            g["Gene"] = g[gg].map(clean_gene)
            keep = ["Gene"]
            for c in g.columns:
                n = norm(c)
                if c == "Gene":
                    continue
                if ("rho" in n or "fdr" in n or "dual" in n) and \
                   ("angio" in n or "emt" in n or "interface" in n or "dual" in n):
                    keep.append(c)
            keep = list(dict.fromkeys(keep))
            ren = {}
            for c in keep[1:]:
                if c in d.columns:
                    ren[c] = "GEO_" + c
            d = d.merge(g[keep].rename(columns=ren).drop_duplicates("Gene"), on="Gene", how="left")

    # regulatory methylation
    if METH.exists():
        m = read(METH)
        m["Gene"] = m["Gene"].map(clean_gene)
        keep = ["Gene"] + [c for c in [
            "Regulatory_methylation_support", "Best_regulatory_strength",
            "Best_CpG", "Best_CpG_Interface_rho", "Best_Meth_RNA_rho",
            "Best_Meth_RNA_FDR"
        ] if c in m.columns]
        for c in keep[1:]:
            if c in d.columns:
                d = d.drop(columns=c)
        d = d.merge(m[keep].drop_duplicates("Gene"), on="Gene", how="left")

    # miRNA
    if MIRNA.exists():
        m = read(MIRNA)
        mg = gene_col(m)
        if mg:
            m["Gene"] = m[mg].map(clean_gene)
            keep = ["Gene"]
            for c in m.columns:
                n = norm(c)
                if any(t in n for t in [
                    "best_inverse_rho", "best_inverse_fdr",
                    "mirna_gene_support", "strong_evidence", "supporting_mirna"
                ]):
                    keep.append(c)
            keep = list(dict.fromkeys(keep))
            for c in keep[1:]:
                if c in d.columns:
                    d = d.drop(columns=c)
            d = d.merge(m[keep].drop_duplicates("Gene"), on="Gene", how="left")

    # CNV
    if CNV.exists():
        cdf = read(CNV)
        cg = gene_col(cdf)
        if cg:
            cdf["Gene"] = cdf[cg].map(clean_gene)
            keep = ["Gene"]
            for c in cdf.columns:
                n = norm(c)
                if ("rho" in n or "fdr" in n) and "cnv" in n:
                    keep.append(c)
            if len(keep) == 1:
                for c in cdf.columns:
                    n = norm(c)
                    if "rho" in n or "fdr" in n:
                        keep.append(c)
            keep = list(dict.fromkeys(keep))
            ren = {}
            for c in keep[1:]:
                if c in d.columns:
                    ren[c] = "CNV_" + c
            d = d.merge(cdf[keep].rename(columns=ren).drop_duplicates("Gene"), on="Gene", how="left")
    return d


def best_mirna_rho_col(d):
    for c in d.columns:
        n = norm(c)
        if "inverse" in n and "rho" in n:
            return c
    return None


def cnv_rho_col(d):
    for c in d.columns:
        n = norm(c)
        if "cnv" in n and "rho" in n and "interface" not in n:
            return c
    for c in d.columns:
        if c.startswith("CNV_") and "rho" in norm(c):
            return c
    return None


def evidence_components(d):
    w = pd.DataFrame({"Gene": d["Gene"]})
    da, de = get_discovery_cols(d)
    ea, ee = get_external_cols(d)

    if da and de:
        w["Discovery"] = pd.concat([num(d[da]), num(d[de])], axis=1).min(axis=1)
    else:
        w["Discovery"] = np.nan

    if ea and ee:
        w["External"] = pd.concat([num(d[ea]), num(d[ee])], axis=1).min(axis=1)
    else:
        w["External"] = np.nan

    if "Residual_Angio_rho" in d.columns and "Residual_EMT_rho" in d.columns:
        w["TME residual"] = pd.concat([
            num(d["Residual_Angio_rho"]), num(d["Residual_EMT_rho"])
        ], axis=1).min(axis=1)
    else:
        w["TME residual"] = np.nan

    cc = cnv_rho_col(d)
    w["CNV"] = num(d[cc]).clip(lower=0) if cc else np.nan

    if "Best_regulatory_strength" in d.columns:
        w["Methylation"] = num(d["Best_regulatory_strength"]).fillna(0)
    else:
        w["Methylation"] = 0.0

    mc = best_mirna_rho_col(d)
    w["miRNA"] = (-num(d[mc])).clip(lower=0) if mc else np.nan

    comps = ["Discovery", "External", "TME residual", "CNV", "Methylation", "miRNA"]
    for c in comps:
        w[c + "_pct"] = w[c].rank(pct=True, method="average")
    w["Consensus"] = w[[c + "_pct" for c in comps]].mean(axis=1, skipna=True)
    return w


# ==============================================================
# FIGURE 1
# ==============================================================
def figure1():
    """
    QUESTION: Is Angio–EMT a coherent transcriptional state in TCGA-OSCC?
    """
    scores = load_tcga_scores()
    rna = load_rna()
    ang, emt = load_signatures()

    common = [p for p in scores["Patient"] if p in rna.columns]
    ss = scores.set_index("Patient").loc[common].sort_values("Interface")
    genes = [g for g in ang + emt if g in rna.index]

    x = rna.loc[genes, ss.index]
    z = x.sub(x.mean(axis=1), axis=0).div(
        x.std(axis=1, ddof=1).replace(0, np.nan), axis=0
    ).clip(-2.5, 2.5)

    fig = plt.figure(figsize=(9.0, 6.0))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.55, 1.0], wspace=.38)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a", x=-.07)
    im = ax.imshow(
        z.to_numpy(),
        aspect="auto",
        cmap="RdBu_r",
        vmin=-2.5,
        vmax=2.5,
        interpolation="nearest",
        rasterized=True,
    )
    ax.set_yticks(np.arange(len(genes)), labels=genes, fontsize=5.3)
    ax.set_xticks([])
    ax.set_xlabel("TCGA-OSCC patients ordered by Interface score")
    n_ang = sum(g in genes for g in ang)
    ax.axhline(n_ang - .5, color="black", lw=.8)
    ax.text(-.02, .78, "Angiogenesis", transform=ax.transAxes,
            rotation=90, ha="right", va="center", fontsize=6.2, fontweight="bold")
    ax.text(-.02, .25, "EMT", transform=ax.transAxes,
            rotation=90, ha="right", va="center", fontsize=6.2, fontweight="bold")
    ax.set_title("Coordinated expression of non-overlapping Angio and EMT signatures",
                 loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015)
    cb.set_label("Gene-wise z score")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    clean_ax(ax)
    rho, p = spearmanr(ss["Angio"], ss["EMT"])
    ax.scatter(ss["Angio"], ss["EMT"], s=15, c=PURPLE, alpha=.55,
               edgecolors="none", rasterized=True)
    # trend line only as visual guide
    m = ss[["Angio", "EMT"]].dropna()
    if len(m) > 2:
        coef = np.polyfit(m["Angio"], m["EMT"], 1)
        xx = np.linspace(m["Angio"].min(), m["Angio"].max(), 100)
        ax.plot(xx, coef[0] * xx + coef[1], color=DARK, lw=.8)
    ax.set_xlabel("Angiogenesis score")
    ax.set_ylabel("EMT score")
    ax.set_title("Patient-level program coupling", loc="left", fontweight="bold")
    ax.text(.04, .96,
            f"n = {len(m)}\nSpearman ρ = {rho:.3f}\nP = {p:.2e}",
            transform=ax.transAxes, va="top")

    fig.subplots_adjust(left=.10, right=.98, top=.94, bottom=.10)
    return save(fig, "Figure1_Angio_EMT_state")


# ==============================================================
# FIGURE 2
# ==============================================================
def figure2():
    """
    QUESTION: Which genes bridge both programs, and what biology do they encode?
    """
    d = load_bridge()
    bridge = (d["Angio_rho_plot"] >= .30) & (d["EMT_rho_plot"] >= .30)

    fig = plt.figure(figsize=(9.5, 6.1))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1.0],
                  width_ratios=[1.05, .95], hspace=.50, wspace=.42)

    ax = fig.add_subplot(gs[:, 0])
    panel(ax, "a")
    clean_ax(ax)
    ax.scatter(
        d.loc[~bridge, "Angio_rho_plot"],
        d.loc[~bridge, "EMT_rho_plot"],
        s=5, c=LGREY, alpha=.55, edgecolors="none", rasterized=True
    )
    ax.scatter(
        d.loc[bridge, "Angio_rho_plot"],
        d.loc[bridge, "EMT_rho_plot"],
        s=7, c=PURPLE, alpha=.65, edgecolors="none", rasterized=True
    )
    ax.axvline(.30, ls="--", lw=.6, color=DARK)
    ax.axhline(.30, ls="--", lw=.6, color=DARK)
    ax.set_xlabel("Gene association with angiogenesis (ρ)")
    ax.set_ylabel("Gene association with EMT (ρ)")
    ax.set_title("Genome-wide dual-program bridge screen", loc="left", fontweight="bold")
    ax.text(.04, .96, f"{int(bridge.sum()):,} dual-program genes",
            transform=ax.transAxes, va="top")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    clean_ax(ax)
    top = d.loc[bridge].nlargest(25, "min_rho").sort_values("min_rho")
    y = np.arange(len(top))
    for yi, (_, r) in zip(y, top.iterrows()):
        ax.plot([r["Angio_rho_plot"], r["EMT_rho_plot"]], [yi, yi],
                color=GREY, lw=.8)
    ax.scatter(top["Angio_rho_plot"], y, s=18, c=BLUE,
               edgecolor="black", linewidth=.2, label="Angiogenesis")
    ax.scatter(top["EMT_rho_plot"], y, s=18, c=PINK,
               edgecolor="black", linewidth=.2, label="EMT")
    ax.set_yticks(y, labels=top["Gene"])
    ax.set_xlabel("Spearman ρ")
    ax.set_title("Strongest dual-program bridge genes", loc="left", fontweight="bold")
    ax.legend(loc="lower right")

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "c")
    clean_ax(ax)
    if PATHWAY_FILE and PATHWAY_FILE.exists():
        p = read(PATHWAY_FILE)
        term = find_col(p, exact=("Term", "Pathway", "Description", "Name"))
        fdr = find_col(p, exact=("FDR", "padj", "Adjusted P-value", "adjusted_p_value"),
                       contains=("fdr",))
        count = find_col(p, contains=("count",))
        if term and fdr:
            q = num(p[fdr])
            z = p.assign(_q=q).dropna(subset=["_q"]).sort_values("_q").head(12).copy()
            z["_score"] = -np.log10(np.clip(z["_q"], 1e-300, 1))
            z["_count"] = num(z[count]).fillna(1) if count else 1
            z = z.iloc[::-1]
            y = np.arange(len(z))
            ax.scatter(z["_score"], y,
                       s=20 + 4 * np.sqrt(z["_count"]),
                       c=z["_score"], cmap="magma",
                       edgecolor="black", linewidth=.25)
            ax.set_yticks(y, labels=z[term].astype(str))
            ax.set_xlabel("−log10(FDR)")
            ax.set_title("Bridge-gene pathway enrichment", loc="left", fontweight="bold")
        else:
            ax.text(.5, .5, "Pathway columns not detected", ha="center", va="center")
            ax.set_axis_off()
    else:
        ax.text(.5, .5, "Pathway table not detected", ha="center", va="center")
        ax.set_axis_off()

    fig.subplots_adjust(left=.09, right=.98, top=.94, bottom=.09)
    return save(fig, "Figure2_Bridge_biology")


# ==============================================================
# FIGURE 3
# ==============================================================
def figure3():
    """
    QUESTION: How much of the candidate signal persists after accounting for TME?
    """
    scores = load_tcga_scores()
    t = read(TME_SCORES)
    pid = t.columns[0]
    t["Patient"] = t[pid].map(tcga_patient)
    x = t.merge(scores, on="Patient", how="inner")

    names = ["CAF", "Endothelial", "Macrophage", "Immune", "Hypoxia"]
    cols = {}
    for name in names:
        c = find_col(x, exact=(name,), contains=(name.lower(),))
        if c:
            cols[name] = c

    final = load_final146()
    rx = num(final["Residual_Angio_rho"])
    ry = num(final["Residual_EMT_rho"])
    robust = as_bool(final["Dual_TME_robust_FDR05_rho020"]) \
        if "Dual_TME_robust_FDR05_rho020" in final.columns else ((rx >= .20) & (ry >= .20))

    fig = plt.figure(figsize=(9.6, 5.7))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[.95, 1.25, .95], wspace=.48)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")
    clean_ax(ax)
    rows = []
    for name, c in cols.items():
        for prog in ["Angio", "EMT", "Interface"]:
            z = x[[c, prog]].dropna()
            r = spearmanr(num(z[c]), num(z[prog]))
            rows.append({"TME": name, "Program": prog, "rho": r.statistic})
    cor = pd.DataFrame(rows)
    ypos = np.arange(len(cols))
    offsets = {"Angio": -.16, "EMT": 0, "Interface": .16}
    colors = {"Angio": BLUE, "EMT": PINK, "Interface": PURPLE}
    for prog in ["Angio", "EMT", "Interface"]:
        tmp = cor[cor.Program == prog].set_index("TME").reindex(cols.keys())
        ax.scatter(tmp["rho"], ypos + offsets[prog], s=24,
                   color=colors[prog], edgecolor="black", linewidth=.2, label=prog)
    ax.axvline(0, color=DARK, lw=.6)
    ax.set_yticks(ypos, labels=list(cols.keys()))
    ax.set_xlabel("Spearman ρ")
    ax.set_title("TME association with each program", loc="left", fontweight="bold")
    ax.legend(loc="lower right")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    clean_ax(ax)
    ax.scatter(rx[~robust], ry[~robust], s=14, c=LGREY,
               alpha=.65, edgecolors="none")
    ax.scatter(rx[robust], ry[robust], s=20, c=GREEN,
               alpha=.80, edgecolor="black", linewidth=.2)
    ax.axvline(.20, ls="--", lw=.6, color=DARK)
    ax.axhline(.20, ls="--", lw=.6, color=DARK)
    ax.set_xlabel("ρ with residualized angiogenesis")
    ax.set_ylabel("ρ with residualized EMT")
    ax.set_title("Dual-program association after separate TME residualization",
                 loc="left", fontweight="bold")
    ax.text(.04, .96, f"{int(robust.sum())}/146 retain dual support",
            transform=ax.transAxes, va="top")

    ax = fig.add_subplot(gs[0, 2])
    panel(ax, "c")
    clean_ax(ax)
    final2 = final.copy()
    final2["res_min"] = pd.concat([rx, ry], axis=1).min(axis=1)
    top = final2.nlargest(20, "res_min").sort_values("res_min")
    y = np.arange(len(top))
    ax.barh(y, top["res_min"], color=GREEN, edgecolor="black", linewidth=.25)
    ax.set_yticks(y, labels=top["Gene"])
    ax.axvline(.20, ls="--", lw=.6, color=DARK)
    ax.set_xlabel("min residual ρ")
    ax.set_title("Strongest TME-robust candidates", loc="left", fontweight="bold")

    fig.subplots_adjust(left=.08, right=.98, top=.93, bottom=.10)
    return save(fig, "Figure3_TME_robustness")


# ==============================================================
# FIGURE 4
# ==============================================================
def figure4():
    """
    QUESTION: Which candidates have coherent regulatory multiomic support?
    """
    final = merge_evidence()
    mc = best_mirna_rho_col(final)
    cc = cnv_rho_col(final)

    fig = plt.figure(figsize=(9.6, 6.5))
    gs = GridSpec(2, 2, figure=fig, hspace=.50, wspace=.45)

    # methylation
    ax = fig.add_subplot(gs[0, :])
    panel(ax, "a", x=-.05)
    clean_ax(ax)
    m = read(METH)
    m = m[as_bool(m["Regulatory_methylation_support"])].sort_values(
        "Best_regulatory_strength", ascending=False
    )
    y = np.arange(len(m))
    for yi, (_, r) in zip(y, m.iterrows()):
        ax.plot([r["Best_CpG_Interface_rho"], r["Best_Meth_RNA_rho"]],
                [yi, yi], color=GREY, lw=.75)
    ax.scatter(m["Best_CpG_Interface_rho"], y, s=20, c=PURPLE,
               edgecolor="black", linewidth=.2, label="promoter CpG ↔ Interface")
    ax.scatter(m["Best_Meth_RNA_rho"], y, s=20, c=PINK,
               edgecolor="black", linewidth=.2, label="promoter CpG ↔ gene RNA")
    ax.axvline(-.20, ls="--", lw=.6, color=DARK)
    ax.set_yticks(y, labels=m["Gene"], fontsize=6.0)
    ax.set_xlabel("Spearman ρ")
    ax.set_title("Canonical promoter-regulatory methylation support",
                 loc="left", fontweight="bold")
    ax.legend(ncol=2, loc="lower left")

    # miRNA
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "b")
    clean_ax(ax)
    if mc:
        z = final[["Gene", mc]].copy()
        z[mc] = num(z[mc])
        z = z.dropna().sort_values(mc).head(18).iloc[::-1]
        y = np.arange(len(z))
        ax.hlines(y, 0, z[mc], color=GREY, lw=.7)
        ax.scatter(z[mc], y, s=20, c=PINK, edgecolor="black", linewidth=.2)
        ax.axvline(-.20, ls="--", lw=.6, color=DARK)
        ax.set_yticks(y, labels=z["Gene"])
        ax.set_xlabel("Strongest inverse miRNA–RNA ρ")
        ax.set_title("Gene-resolved inverse miRNA regulation",
                     loc="left", fontweight="bold")
    else:
        ax.text(.5, .5, "miRNA inverse-effect column not detected", ha="center")
        ax.set_axis_off()

    # CNV
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "c")
    clean_ax(ax)
    if cc:
        z = final[["Gene", cc]].copy()
        z[cc] = num(z[cc])
        z = z.dropna()
        # emphasize dosage-consistent positive CNV-RNA associations
        z = z.sort_values(cc, ascending=False).head(18).iloc[::-1]
        y = np.arange(len(z))
        ax.hlines(y, 0, z[cc], color=GREY, lw=.7)
        ax.scatter(z[cc], y, s=20, c=ORANGE, edgecolor="black", linewidth=.2)
        ax.axvline(0, lw=.6, color=DARK)
        ax.set_yticks(y, labels=z["Gene"])
        ax.set_xlabel("CNV–RNA Spearman ρ")
        ax.set_title("Copy-number dosage support", loc="left", fontweight="bold")
    else:
        ax.text(.5, .5, "CNV–RNA effect column not detected", ha="center")
        ax.set_axis_off()

    fig.subplots_adjust(left=.10, right=.98, top=.94, bottom=.09)
    return save(fig, "Figure4_Regulatory_multiomics")


# ==============================================================
# FIGURE 5
# ==============================================================
def figure5():
    """
    QUESTION: Which effects reproduce in independent GSE30784?
    """
    final = merge_evidence()
    da, de = get_discovery_cols(final)
    ea, ee = get_external_cols(final)

    if da is None or de is None:
        # attach discovery from genome-wide bridge table
        b = load_bridge()[["Gene", "Angio_rho_plot", "EMT_rho_plot"]]
        final = final.merge(b, on="Gene", how="left")
        da, de = "Angio_rho_plot", "EMT_rho_plot"

    if ea is None or ee is None:
        raise ValueError("External GSE30784 Angio/EMT rho columns were not detected.")

    disc = pd.concat([num(final[da]), num(final[de])], axis=1).min(axis=1)
    ext = pd.concat([num(final[ea]), num(final[ee])], axis=1).min(axis=1)

    fig = plt.figure(figsize=(9.2, 5.8))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.3, .75, .95], wspace=.50)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a")
    clean_ax(ax)
    z = pd.DataFrame({"Gene": final["Gene"], "Discovery": disc, "External": ext}).dropna()
    ax.scatter(z["Discovery"], z["External"], s=15, c=GREY,
               alpha=.55, edgecolors="none")
    z["joint"] = np.minimum(z["Discovery"], z["External"])
    top = z.nlargest(15, "joint")
    ax.scatter(top["Discovery"], top["External"], s=22, c=ORANGE,
               edgecolor="black", linewidth=.25)
    for _, r in top.iterrows():
        ax.annotate(r["Gene"], (r["Discovery"], r["External"]),
                    xytext=(2, 2), textcoords="offset points", fontsize=5.7)
    rho, p = spearmanr(z["Discovery"], z["External"])
    ax.axhline(.20, ls="--", lw=.6, color=DARK)
    ax.set_xlabel("Discovery min(ρAngio, ρEMT)")
    ax.set_ylabel("GSE30784 min(ρAngio, ρEMT)")
    ax.set_title("Discovery-to-validation effect concordance",
                 loc="left", fontweight="bold")
    ax.text(.04, .96, f"Spearman ρ = {rho:.2f}\nP = {p:.2e}",
            transform=ax.transAxes, va="top")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    clean_ax(ax)
    counts = [302, 166, 146, 91]
    labels = ["measurable", "dual FDR", "primary\nρ≥0.20", "stringent\nρ≥0.30"]
    ax.bar(np.arange(4), counts,
           color=[GREY, YELLOW, ORANGE, PURPLE],
           edgecolor="black", linewidth=.35)
    ax.set_xticks(np.arange(4), labels=labels, rotation=35, ha="right")
    ax.set_ylabel("Genes")
    ax.set_title("Replication yield", loc="left", fontweight="bold")
    for i, c in enumerate(counts):
        ax.text(i, c + 5, str(c), ha="center", fontsize=6.0)

    ax = fig.add_subplot(gs[0, 2])
    panel(ax, "c")
    clean_ax(ax)
    effects = np.array([0.756753, 0.875449, 0.850432])
    pvals = [7.016e-15, 2.150e-19, 2.172286e-18]
    labels = ["Angiogenesis", "EMT", "Interface"]
    y = np.arange(3)
    ax.barh(y, effects, color=[BLUE, PINK, PURPLE],
            edgecolor="black", linewidth=.35)
    ax.set_yticks(y, labels=labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Rank-biserial effect\n(OSCC vs normal)")
    ax.set_title("Programs elevated in OSCC", loc="left", fontweight="bold")
    for yi, (v, p0) in enumerate(zip(effects, pvals)):
        ax.text(v, yi, f"  P={p0:.1e}", va="center", fontsize=5.6)

    fig.subplots_adjust(left=.08, right=.98, top=.93, bottom=.15)
    return save(fig, "Figure5_External_validation")


# ==============================================================
# FIGURE 6
# ==============================================================
def figure6():
    """
    QUESTION: Which genes show the strongest convergence of independent evidence?
    """
    final = merge_evidence()
    ev = evidence_components(final)
    d = final.merge(ev, on="Gene", how="left", suffixes=("", "_EV"))

    comps = ["Discovery", "External", "TME residual", "CNV", "Methylation", "miRNA"]
    pctcols = [c + "_pct" for c in comps]
    top = d.sort_values("Consensus", ascending=False).head(25).copy()

    fig = plt.figure(figsize=(9.5, 6.2))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=.40)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "a", x=-.07)
    mat = top[pctcols].to_numpy(float)
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(np.arange(len(top)), labels=top["Gene"])
    ax.set_xticks(np.arange(len(comps)), labels=comps,
                  rotation=40, ha="right")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Evidence convergence among top frozen primary candidates",
                 loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
    cb.set_label("Within-evidence-layer percentile")

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b")
    clean_ax(ax)
    # use independent dimensions as axes; methylation as color; miRNA as size
    x = d["External"]
    y = d["TME residual"]
    meth = d["Methylation"].fillna(0)
    mir = d["miRNA"].fillna(0)
    size = 18 + 150 * (mir / mir.max()) if mir.max() > 0 else np.repeat(18, len(d))
    sc = ax.scatter(x, y, c=meth, s=size, cmap="magma",
                    alpha=.72, edgecolor="black", linewidth=.2)
    ax.axvline(.20, ls="--", lw=.6, color=DARK)
    ax.axhline(.20, ls="--", lw=.6, color=DARK)
    for _, r in d.nlargest(12, "Consensus").iterrows():
        ax.annotate(r["Gene"], (r["External"], r["TME residual"]),
                    xytext=(2, 2), textcoords="offset points", fontsize=5.7)
    ax.set_xlabel("Independent validation min dual ρ")
    ax.set_ylabel("TME-residual min dual ρ")
    ax.set_title("Convergence of validation, robustness and regulation",
                 loc="left", fontweight="bold")
    cb = fig.colorbar(sc, ax=ax, fraction=.045, pad=.02)
    cb.set_label("Regulatory methylation strength")
    ax.text(.03, .03, "Point size ∝ strongest inverse miRNA effect",
            transform=ax.transAxes, fontsize=5.8)

    fig.subplots_adjust(left=.09, right=.98, top=.93, bottom=.11)
    return save(fig, "Figure6_Integrated_prioritization")


def write_detected_inputs():
    lines = [
        "Detected inputs for meaningful v4 figures",
        "========================================",
        f"Bridge table: {BRIDGE_FILE}",
        f"Pathway table: {PATHWAY_FILE}",
        f"RNA: {RNA_FILE} | {RNA_FILE.exists()}",
        f"TCGA program scores: {TCGA_SCORES} | {TCGA_SCORES.exists()}",
        f"TME scores: {TME_SCORES} | {TME_SCORES.exists()}",
        f"Final146 v2: {FINAL146} | {FINAL146.exists()}",
        f"Regulatory methylation: {METH} | {METH.exists()}",
        f"miRNA gene summary: {MIRNA} | {MIRNA.exists()}",
        f"CNV: {CNV} | {CNV.exists()}",
        f"GEO validation: {GEO_VALID} | {GEO_VALID.exists()}",
        "",
        "Visual benchmark only:",
        "Simkin et al., Nature Genetics 2026",
        "DOI: 10.1038/s41588-026-02723-7",
    ]
    (OUT / "detected_inputs.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    theme()
    write_detected_inputs()

    figures = [
        ("Figure 1", figure1),
        ("Figure 2", figure2),
        ("Figure 3", figure3),
        ("Figure 4", figure4),
        ("Figure 5", figure5),
        ("Figure 6", figure6),
    ]

    rows = []
    for name, fn in figures:
        print("=" * 72)
        print(name)
        try:
            png, pdf = fn()
            print("OK:", png)
            rows.append({
                "Figure": name,
                "Status": "OK",
                "PNG": str(png),
                "PDF": str(pdf),
                "Error": "",
            })
        except Exception as exc:
            warnings.warn(f"{name} failed: {exc}")
            print("FAILED:", exc)
            rows.append({
                "Figure": name,
                "Status": "FAILED",
                "PNG": "",
                "PDF": "",
                "Error": str(exc),
            })

    m = pd.DataFrame(rows)
    m.to_csv(OUT / "figure_manifest.csv", index=False)
    print("\n" + m.to_string(index=False))

    if (m["Status"] == "FAILED").any():
        raise SystemExit("One or more figures failed. Inspect the manifest.")
    print("\nALL SIX MEANINGFUL FIGURES GENERATED")


if __name__ == "__main__":
    main()
