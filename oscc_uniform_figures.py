#!/usr/bin/env python3
"""
Uniform redraw of Figures 1-13 for the OSCC angiogenesis-EMT Interface manuscript.

Every panel is redrawn from the result tables in the project, in one shared style:
the same figure size (183 mm wide, 2 x 2 panels), fonts, colours, panel letters,
number formats and colour scales. Values are read from the tables, never typed in.

Where the reviewer-resolution step (V6) corrected a result, the corrected table is
used first: CPTAC tumour-only profiles (n = 110), the single-cell compartments with
"-Fibroblast" merged into "Fibroblast", and the stage/nodal tests.

Usage (on HiPerGator):
    python oscc_uniform_figures.py --root /blue/rcstudents/sr.das/oscc_project
    python oscc_uniform_figures.py --root ... --figures 4,10 --out figures/uniform_v8

Outputs in --out (default <root>/figures/uniform_v8):
    Figure01_Discovery.png (600 dpi) and .pdf (vector), ... Figure13_Pathways_QC
    SourceData/FigXX_Y.csv   the numbers drawn in each panel
    figure_build_log.csv     the input file used by each panel and any panel that could not be drawn

Requires numpy, pandas, scipy and matplotlib >= 3.5. No dashed lines, no significance stars.
"""
from __future__ import annotations

import argparse
import logging
import sys
import textwrap
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# =============================================================================
# Inputs (paths relative to the project root; the first file that exists is used)
# =============================================================================
V4 = "github_release/FINAL_PACKAGE_FIGURES_V4_SCIENTIFIC/"
REV = "results/reviewer_resolution_master/"
SRC = {
    "scores_tcga": ["tables/paper1_nature/program_scores.csv", V4 + "SourceData/Figure1__Fig1A_TCGA_coupling.csv"],
    "landscape": [V4 + "SourceData/Figure2__Fig2A_bridge_landscape.csv", V4 + "SourceData_V4/Figure2__Fig2A_bridge_landscape.csv"],
    "perm_summary": ["results/06_permutation/tcga_bridge_permutation_summary.csv",
                     "github_release/FINAL_13_FIGURES_V7_VISUAL_POLISH/SourceData/tcga_bridge_permutation_summary.csv"],
    "perm_null": ["results/06_permutation/tcga_bridge_null_survivor_counts.csv",
                  "github_release/FINAL_13_FIGURES_V7_VISUAL_POLISH/SourceData/tcga_bridge_null_survivor_counts.csv"],
    "orientation": ["results/paper1_publication_v2/score_orientation_audit.csv"],
    "geneset": ["tables/paper1_nature/pathway_enrichment.csv", V4 + "SourceData/Figure2__Fig2C_pathway_enrichment.csv"],
    "bootstrap": ["tables/paper1_nature/bootstrap_stability.csv", V4 + "SourceData_RESTYLED/Figure2__Fig2D_bootstrap_stability.csv"],
    "tme_corr": ["tables/paper1_nature/tme_program_correlations.csv"],
    "tme_bridge": ["tables/paper1_nature/bridge_genes_after_tme_adjustment.csv"],
    "coupling_adj": ["results/01_estimate/raw_vs_partial_coupling.csv", V4 + "SourceData/Upgrade1_ESTIMATE__U1A_coupling_adjustment.csv"],
    "cand_purity": ["results/01_estimate/candidate_purity_only_partial_correlations.csv"],
    "cand_purity_all": ["results/01_estimate/candidate_purity_marker_adjusted_partial_correlations.csv",
                        V4 + "SourceData/Upgrade1_ESTIMATE__U1B_candidate_adjusted_support.csv"],
    "puram_dist": [REV + "01_puram_dominant_distribution_CORRECTED.csv"],
    "puram_dom_genes": [REV + "01_puram_dominant_compartment_CORRECTED.csv"],
    "puram_by_comp": ["results/02_puram/candidate_compartment_expression.csv",
                      REV + "01_Fig4B_focused_compartment_expression_CORRECTED.csv"],
    "epi_coupling": ["results/02_puram/epithelial_only_coupling_comparison.csv",
                     V4 + "SourceData/Upgrade2_Puram__U2C_epithelial_restricted_coupling.csv"],
    "frac_retention": ["results/03_deconvolution/fraction_adjusted_candidate_retention.csv",
                       V4 + "SourceData/Upgrade3_Deconvolution__U3A_fraction_adjusted_support.csv"],
    "frac_purity": ["results/03_deconvolution/fraction_vs_estimate_purity.csv",
                    V4 + "SourceData/Upgrade3_Deconvolution__U3B_fraction_vs_purity.csv"],
    "pemt_pair": ["results/03_deconvolution/interface_purity_pemt_pairwise.csv"],
    "pemt_partial": ["results/03_deconvolution/interface_purity_pemt_partial.csv"],
    "final146": ["results/paper1_publication_v2/final146_separate_tme_residualization.csv",
                 "results/paper1_frozen/final_candidates/paper1_final_candidate_freeze_146.csv"],
    "cnv": ["tables/paper1_nature/cnv_expression_associations.csv", V4 + "SourceData/CNV__CNV_A_top_dosage_expression.csv"],
    "meth_pairs": ["results/paper1_publication_v2/methylation_cpg_gene_expression_tests.csv",
                   V4 + "SourceData/Methylation__METH_A_promoter_landscape.csv"],
    "meth_genes": ["results/paper1_publication_v2/methylation_regulatory_gene_summary.csv",
                   V4 + "SourceData/Methylation__METH_B_top_regulatory_genes.csv"],
    "meth_hc": ["tables/paper1_nature/methylation_high_confidence.csv",
                "results/paper1_frozen/methylation/methylation_high_confidence.csv",
                "analysis/paper1_nature_runs/methylation_high_confidence.csv"],
    "mirna_tested": ["tables/paper1_nature/mirna_interface_correlations_tested.csv",
                     V4 + "SourceData/miRNA__miRNA_A_interface_distribution.csv"],
    "mimat_names": ["tables/paper1_nature/mirna_mimat_to_mature_name.csv", "data_raw/mirna_targets/mimat_to_name_v22.csv"],
    "mirna_genes": [V4 + "SourceData/miRNA__miRNA_C_gene_support.csv", "tables/paper1_nature/mirna_gene_level_supported.csv"],
    "mirna_pairs": ["tables/paper1_nature/mirna_target_pair_regulatory_support.csv",
                    V4 + "SourceData_RESTYLED/miRNA__miRNA_D_top_regulatory_pairs.csv"],
    "network": [V4 + "SourceData_RESTYLED/Networks__miRNA_target_network.csv"],
    "gse_scores": ["tables/paper1_nature/GSE30784_program_scores.csv", V4 + "SourceData/Figure5__Fig5A_GSE30784_coupling.csv"],
    "gse_effects": ["tables/paper1_nature/GSE30784_tumor_normal_program_effects.csv",
                    V4 + "SourceData/Figure5__Fig5B_OSCC_normal_effects.csv"],
    "gse_summary": ["tables/paper1_nature/GSE30784_stringent_validation_summary.csv"],
    "cross_cohort": ["results/step_20_REAL_cross_cancer/cross_cancer_cross_cohort_angio_emt.csv",
                     V4 + "SourceData/CrossCancer__CrossCancer_A_coupling.csv"],
    "cptac_rep": [REV + "03_CPTAC_tumor_only_candidate_replication.csv"],
    "cptac_protein": [REV + "03_CPTAC_tumor_only_core_protein.csv"],
    "cptac_coupling": [REV + "03_CPTAC_tumor_only_coupling.csv"],
    "sig_def": ["results/05_signature_robustness/custom_vs_hallmark_coupling.csv",
                V4 + "SourceData/Upgrade5_SignatureRobustness__U5A_signature_definition_coupling.csv"],
    "loo": ["results/05_signature_robustness/leave_one_gene_out_coupling.csv",
            V4 + "SourceData/Upgrade5_SignatureRobustness__U5B_leave_one_gene_out.csv"],
    "null_sig": ["results/05_signature_robustness/random_signature_null.csv",
                 V4 + "SourceData/Upgrade5_SignatureRobustness__U5C_random_signature_null.csv"],
    "persist": ["results/05_signature_robustness/candidate_persistence_hallmark.csv",
                V4 + "SourceData/Upgrade5_SignatureRobustness__U5D_candidate_persistence.csv"],
    "clin_stage": [V4 + "SourceData/Clinical__Clinical_A_interface_by_stage.csv"],
    "clin_nodal": [V4 + "SourceData/Clinical__Clinical_B_interface_by_nodal_status.csv"],
    "km": ["tables/paper1_nature/interface_km_patient_groups.csv", V4 + "SourceData/Clinical__Clinical_C_kaplan_meier.csv"],
    "cox": ["tables/paper1_nature/interface_cox_models.csv",
            "github_release/FINAL_13_FIGURES_V7_VISUAL_POLISH/SourceData/interface_cox_models.csv"],
    "ph": [V4 + "SourceData/Clinical__Clinical_E_PH_assumption_QC.csv",
           V4 + "SourceData_RESTYLED/Clinical__Clinical_E_PH_assumption_QC.csv"],
    "kegg_bridge": [V4 + "SourceData/KEGG__KEGG_A_bridge_pathways.csv"],
    "kegg_146": [V4 + "SourceData/KEGG__KEGG_B_final146_pathways.csv", "results/07_kegg_enrichment/KEGG_final146_enrichment_FDR05.csv"],
    "kegg_conc": [V4 + "SourceData/Validation__KEGG_software_concordance.csv",
                  V4 + "SourceData_V4/Validation__KEGG_software_concordance.csv"],
}

FOCUSED = ["OSMR", "MICAL2", "LHFPL2"]

# =============================================================================
# House style
# =============================================================================
COL = {
    "angio": "#0072B2",      # Okabe-Ito blue
    "emt": "#D55E00",        # vermillion
    "interface": "#009E73",  # bluish green
    "accent": "#CC79A7",     # reddish purple
    "bar": "#4C78A8",        # default bar colour
    "muted": "#9DB4CF",      # secondary bars
    "grey": "#C8C8C8",       # not retained / background points
    "ref": "#8C8C8C",        # reference lines
    "text": "#222222",
}
SEQ = "viridis"   # every sequential colour scale
DIV = "RdBu_r"    # every correlation heatmap, fixed at -1 to 1
FIG_W, FIG_H = 7.2, 6.8   # inches; 183 mm = double-column width

PRETTY = {
    "Angiogenesis_score": "Angiogenesis", "EMT_score": "EMT", "Interface_score": "Interface",
    "CAF_marker_score": "CAF", "Endothelial_marker_score": "Endothelial", "Macrophage_marker_score": "Macrophage",
    "Immune_marker_score": "Immune", "Hypoxia_marker_score": "Hypoxia",
    "TGFbeta": "TGF-β", "TGF_beta": "TGF-β", "ECM_remodeling": "ECM remodeling", "ECM remodeling": "ECM remodeling",
    "Angiogenesis": "Angiogenesis signature", "EMT": "EMT signature",
    "Advanced_stage": "Advanced stage", "Nodal_positive": "Node positive", "Age_per_10y": "Age (per 10 y)",
    "Male": "Male sex", "Interface": "Interface score", "Interface_score_z": "Interface score",
    "myocyte": "Myocyte",
}

def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3,
        "axes.linewidth": 0.6, "axes.edgecolor": COL["text"], "axes.labelcolor": COL["text"],
        "xtick.color": COL["text"], "ytick.color": COL["text"],
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.visible": False, "ytick.minor.visible": False, "xtick.top": False, "ytick.right": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.0, "patch.linewidth": 0.0, "hatch.linewidth": 0.5,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.unicode_minus": True, "figure.dpi": 100,
        "mathtext.default": "regular",
    })

# ---- number formats ---------------------------------------------------------
def num(x, d=2):
    """Fixed decimals with a true minus sign."""
    return f"{x:.{d}f}".replace("-", "−")

def fmt_p(p, label="P"):
    """P = 0.214, or P = 2.7 × 10⁻⁸⁰ below 0.001 (the style used in the text)."""
    if p is None or not np.isfinite(p):
        return f"{label} = NA"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{label} = {m} × 10$^{{{int(e)}}}$"   # mathtext in the text font (see set_style)
    return f"{label} = {p:.3f}"

def fmt_int(n):
    return f"{int(n):,}"

def pretty(s):
    return PRETTY.get(str(s), str(s).replace("_", " "))

# =============================================================================
# Data access
# =============================================================================
class MissingInput(Exception):
    pass

class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}
        self.used = {}

    def path(self, key):
        for rel in SRC[key]:
            p = self.root / rel
            if p.exists():
                return p
        raise MissingInput(f"{key}: none of " + "; ".join(SRC[key]))

    def has(self, key):
        try:
            self.path(key)
            return True
        except MissingInput:
            return False

    def csv(self, key):
        if key not in self.cache:
            p = self.path(key)
            self.cache[key] = pd.read_csv(p, low_memory=False)
            self.used[key] = str(p.relative_to(self.root))
        return self.cache[key].copy()

def zscore(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    return (x - x.mean()) / x.std(ddof=1)

def as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])

def first_col(df, *cands, contains=None):
    for c in cands:
        if c in df.columns:
            return c
    if contains:
        for c in df.columns:
            if all(t.lower() in c.lower() for t in contains):
                return c
    raise MissingInput(f"none of the columns {cands or contains} in table")

# =============================================================================
# Drawing helpers
# =============================================================================
def new_ax(sf, title):
    ax = sf.add_subplot()
    ax.set_title(title, fontweight="bold", pad=4)
    return ax

def ref_line(ax, x=None, y=None, color=None, lw=0.6, z=0):
    color = color or COL["ref"]
    if x is not None:
        ax.axvline(x, color=color, lw=lw, zorder=z)
    if y is not None:
        ax.axhline(y, color=color, lw=lw, zorder=z)

def hbar(ax, labels, values, color=None, annot=None, xlim=None, fs=6.2, height=0.68, inside=False):
    """Horizontal bars, first label on top; value labels never leave the axes."""
    y = np.arange(len(labels))
    colors = color if isinstance(color, (list, tuple, np.ndarray)) else [color or COL["bar"]] * len(labels)
    ax.barh(y, values, color=colors, height=height, zorder=2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if annot is not None:
        for yi, v, t in zip(y, values, annot):
            if inside:
                ax.text(v - (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.015, yi, t, ha="right", va="center",
                        fontsize=fs, color="white", fontweight="bold", zorder=3)
            else:
                off = 2.5 if v >= 0 else -2.5
                ax.annotate(t, (v, yi), xytext=(off, 0), textcoords="offset points",
                            ha="left" if v >= 0 else "right", va="center", fontsize=fs, zorder=3)
    return y

def heatmap(sf, ax, M, rows, cols, cmap, vmin, vmax, cbar_label, fmt="{:.2f}", fs=6.0, rot=0, outline=None):
    M = np.asarray(M, dtype=float)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=rot, ha="right" if rot else "center",
                  rotation_mode="anchor" if rot else "default")
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    norm = plt.Normalize(vmin, vmax)
    cm = plt.get_cmap(cmap)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            r, g, b, _ = cm(norm(v))
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            ax.text(j, i, fmt.format(v).replace("-", "−"), ha="center", va="center", fontsize=fs,
                    color="white" if lum < 0.45 else "black")
    if outline:
        for (i, j) in outline:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.2, ec="black", zorder=3))
    cb = sf.colorbar(im, ax=ax, shrink=0.85, aspect=22, pad=0.03)
    cb.set_label(cbar_label, fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    return im

def colorbar(sf, mappable, ax, label):
    cb = sf.colorbar(mappable, ax=ax, shrink=0.85, aspect=22, pad=0.03)
    cb.set_label(label, fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    return cb

def corner_text(ax, text, loc="upper left", fs=6.3):
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, linespacing=1.35, zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

def stacked_labels(ax, pts, side="right", min_gap=0.075, fs=6.0, x_text=None):
    """Label points in a tidy column at one edge with thin leader lines (no overlaps)."""
    if not pts:
        return
    to_ax = ax.transData + ax.transAxes.inverted()
    items = [(to_ax.transform((x, y))[1], x, y, lab) for x, y, lab in pts]
    items.sort(key=lambda t: t[0])
    ys = [min(max(t[0], 0.05), 0.95) for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    over = ys[-1] - 0.95
    if over > 0:
        ys = [y - over for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - min_gap)
    xt = x_text if x_text is not None else (1.02 if side == "right" else -0.02)
    for (yax, x, y, lab), yl in zip(items, ys):
        ax.annotate(lab, xy=(x, y), xycoords="data", xytext=(xt, yl), textcoords="axes fraction",
                    ha="left" if side == "right" else "right", va="center", fontsize=fs, annotation_clip=False,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555", shrinkA=0, shrinkB=1.5))

def near_labels(ax, pts, fs=6.0):
    """Label a few highlighted points right next to them; labels are nudged apart, never stacked."""
    if not pts:
        return
    to_ax = ax.transData + ax.transAxes.inverted()
    bb = ax.get_window_extent()
    w_pt, h_pt = bb.width * 72 / ax.figure.dpi, bb.height * 72 / ax.figure.dpi
    items = sorted([(*to_ax.transform((x, y)), x, y, lab) for x, y, lab in pts], key=lambda t: t[1])
    placed = []
    for fx, fy, x, y, lab in items:
        left = fx > 0.68
        dx, dy = (-9 if left else 9), 7
        lx, ly = fx * w_pt + dx, fy * h_pt + dy
        while any(abs(ly - py) < 8.5 and abs(lx - px) < 48 for px, py in placed):
            ly += 8.5
            dy += 8.5
        placed.append((lx, ly))
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha="right" if left else "left",
                    va="center", fontsize=fs, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#444444", shrinkA=0, shrinkB=1.5))

def mark_focused_ticks(ax, genes):
    for t in ax.get_yticklabels():
        if t.get_text() in genes:
            t.set_color(COL["interface"])
            t.set_fontweight("bold")

def dual_scatter(sf, ax, x, y, keep, cval, xlabel, ylabel, thr=0.20, cbar_label="Minimum ρ", vmin=0.2, vmax=None,
                 labels=None, count_text=None):
    """Two-program candidate scatter used in Figs 3D, 4D, 10A and 11D."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.asarray(keep, bool)
    ax.scatter(x[~keep], y[~keep], s=9, color=COL["grey"], lw=0, zorder=2, label="Not retained")
    sc = ax.scatter(x[keep], y[keep], s=11, c=np.asarray(cval, float)[keep], cmap=SEQ, vmin=vmin,
                    vmax=vmax or np.nanmax(np.asarray(cval, float)[keep]), lw=0, zorder=3)
    ref_line(ax, x=thr)
    ref_line(ax, y=thr)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    colorbar(sf, sc, ax, cbar_label)
    if count_text:
        corner_text(ax, count_text, "upper left")
    if labels:
        near_labels(ax, labels)
    return sc

def placeholder(sf, title, msg):
    ax = sf.add_subplot()
    ax.set_title(title, fontweight="bold", pad=4)
    ax.axis("off")
    ax.text(0.5, 0.5, "Panel not drawn: input not found\n\n" + textwrap.fill(msg, 58), ha="center", va="center",
            fontsize=6, color="#B00020", transform=ax.transAxes)

# =============================================================================
# Figure 1  Discovery
# =============================================================================
def tcga_scores(D):
    s = D.csv("scores_tcga")
    s = s.rename(columns={s.columns[0]: "Sample"}) if "Angiogenesis_score" not in s.columns[:1] else s
    return s

def fig1A(sf, D):
    s = tcga_scores(D)
    a, e, i = s["Angiogenesis_score"], s["EMT_score"], s["Interface_score"]
    rho, p = stats.spearmanr(a, e)
    ax = new_ax(sf, "Angiogenesis–EMT coupling in TCGA-OSCC")
    za, ze = zscore(a), zscore(e)
    sc = ax.scatter(za, ze, c=i, cmap=SEQ, s=8, lw=0, zorder=2)
    b1, b0 = np.polyfit(za, ze, 1)
    xx = np.linspace(za.min(), za.max(), 50)
    ax.plot(xx, b0 + b1 * xx, color=COL["text"], lw=0.8, zorder=3)
    ax.set_xlabel("Angiogenesis score (z)")
    ax.set_ylabel("EMT score (z)")
    colorbar(sf, sc, ax, "Interface score")
    corner_text(ax, f"n = {len(s)}\nρ = {num(rho, 3)}\n{fmt_p(p)}")
    return pd.DataFrame({"Angiogenesis_z": za, "EMT_z": ze, "Interface_score": i})

def fig1B(sf, D):
    d = D.csv("landscape")
    ax = new_ax(sf, "Gene correlations with both programs")
    bridge = as_bool(d["Bridge_bool"]) if "Bridge_bool" in d else d["Bridge"].astype(str).str.contains("Bridge|True", case=False)
    hb = ax.hexbin(d.loc[~bridge, "Angio_rho"], d.loc[~bridge, "EMT_rho"], gridsize=55, cmap="Greys", mincnt=1,
                   bins="log", lw=0, zorder=1, vmax=200)
    hb.set_alpha(0.75)
    bb = d[bridge].sort_values("Bridge_score")
    sc = ax.scatter(bb["Angio_rho"], bb["EMT_rho"], c=bb["Bridge_score"], cmap=SEQ, s=3, lw=0, zorder=2)
    ref_line(ax, x=0.30)
    ref_line(ax, y=0.30)
    ax.set_xlabel("Gene–angiogenesis Spearman ρ")
    ax.set_ylabel("Gene–EMT Spearman ρ")
    ax.set_xlim(-0.65, 1.0)
    ax.set_ylim(-0.65, 1.0)
    colorbar(sf, sc, ax, "Bridge score (mean ρ)")
    top = bb.nlargest(5, "Bridge_score")
    stacked_labels(ax, [(r.Angio_rho, r.EMT_rho, r.Gene) for r in top.itertuples()], side="left", x_text=0.50,
                   min_gap=0.07)
    corner_text(ax, f"{fmt_int(bridge.sum())} bridge genes of {fmt_int(len(d))}", "lower right")
    return d.loc[bridge, ["Gene", "Angio_rho", "EMT_rho", "Bridge_score"]]

def fig1C(sf, D):
    d = D.csv("landscape")
    bridge = as_bool(d["Bridge_bool"]) if "Bridge_bool" in d else d["Bridge"].astype(str).str.contains("Bridge|True", case=False)
    top = d[bridge].nlargest(15, "Bridge_score").reset_index(drop=True)
    ax = new_ax(sf, "Top 15 bridge genes")
    y = np.arange(len(top))
    for yi, (ra, re_) in enumerate(zip(top["Angio_rho"], top["EMT_rho"])):
        ax.plot([ra, re_], [yi, yi], color=COL["grey"], lw=1.2, zorder=1)
    ax.scatter(top["Angio_rho"], y, color=COL["angio"], s=16, zorder=3, label="Angiogenesis ρ")
    ax.scatter(top["EMT_rho"], y, color=COL["emt"], marker="s", s=14, zorder=3, label="EMT ρ")
    ax.set_yticks(y, top["Gene"])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Spearman ρ with program score")
    lo = np.floor(min(top["Angio_rho"].min(), top["EMT_rho"].min()) * 20) / 20 - 0.02
    ax.set_xlim(lo, 0.95)
    ax.legend(loc="lower left", handletextpad=0.2)
    return top[["Gene", "Angio_rho", "EMT_rho", "Bridge_score"]]

def fig1D(sf, D):
    smry = D.csv("perm_summary").iloc[0]
    null = D.csv("perm_null")
    obs = int(smry["observed_survivors"])
    nperm = int(smry.get("n_permutations", len(null)))
    nmax = int(null["survivor_count"].max())
    p = float(smry["permutation_P_count_ge_observed"])
    ax = new_ax(sf, "Bridge genes: observed vs permutation null")
    labels = ["Observed (TCGA-OSCC)", f"Permuted scores\n(maximum of {fmt_int(nperm)})"]
    vals = [obs, nmax]
    hbar(ax, labels, vals, color=[COL["interface"], COL["grey"]], annot=[fmt_int(v) for v in vals],
         xlim=(0, obs * 1.22), height=0.42)
    ax.set_xlabel("Number of bridge genes")
    corner_text(ax, f"Monte Carlo P = {p:.3g}, the minimum attainable\n"
                    f"with {fmt_int(nperm)} permutations (no permutation\nreached the observed count)", "lower right")
    return pd.DataFrame({"Condition": ["Observed", "Permutation maximum"], "Bridge_genes": vals,
                         "n_permutations": nperm, "P": p})

# =============================================================================
# Figure 2  Bridge characterisation
# =============================================================================
def fig2A(sf, D):
    o = D.csv("orientation")
    ax = new_ax(sf, "Score orientation")
    labels = [f"{r.Program}\n({int(r.Signature_genes_in_RNA)}/{int(r.Signature_genes_defined)} genes)" for r in o.itertuples()]
    vals = o["Spearman_score_vs_mean_zexpr"].to_numpy()
    cols = [COL["angio"] if "ngio" in pr else COL["emt"] for pr in o["Program"]]
    hbar(ax, labels, vals, color=cols, annot=[f"ρ = {num(v, 3)}" for v in vals], xlim=(0, 1.0), inside=True, height=0.42)
    ax.set_xlabel("Spearman ρ, score vs mean z-scored signature expression")
    return o

def fig2B(sf, D):
    s = tcga_scores(D)
    ax = new_ax(sf, "Program score distributions")
    cols = ["Angiogenesis_score", "EMT_score", "Interface_score"]
    data = [zscore(s[c]).dropna().to_numpy() for c in cols]
    parts = ax.violinplot(data, positions=[1, 2, 3], widths=0.75, showextrema=False)
    for body, c in zip(parts["bodies"], [COL["angio"], COL["emt"], COL["interface"]]):
        body.set_facecolor(c)
        body.set_alpha(0.35)
        body.set_edgecolor(c)
        body.set_linewidth(0.6)
    for k, (v, c) in enumerate(zip(data, [COL["angio"], COL["emt"], COL["interface"]]), start=1):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([k, k], [q1, q3], color=c, lw=3.5, solid_capstyle="butt", zorder=3)
        ax.scatter([k], [med], color="white", edgecolor=c, s=14, zorder=4, lw=0.8)
    ref_line(ax, y=0)
    ax.set_xticks([1, 2, 3], ["Angiogenesis", "EMT", "Interface"])
    ax.set_ylabel("Standardized score (z)")
    corner_text(ax, f"n = {len(s)} tumors", "upper right")
    return pd.DataFrame({pretty(c): zscore(s[c]) for c in cols})

def fig2C(sf, D):
    g = D.csv("geneset").copy()
    g["mlog"] = -np.log10(g["FDR"].clip(lower=1e-300))
    g = g.sort_values("mlog", ascending=False)
    ax = new_ax(sf, "Gene-set over-representation (bridge genes)")
    labels = [pretty(x) for x in g["Pathway"]]
    thr = -np.log10(0.05)
    v = g["mlog"].to_numpy()
    hbar(ax, labels, v, color=COL["bar"], xlim=(0, v.max() * 1.35))
    for yi, (x, b, n) in enumerate(zip(v, g["Bridge_genes"], g["Pathway_genes"])):
        ax.annotate(f"{int(b)}/{int(n)} genes", (max(x, thr), yi), xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=6.2)
    ref_line(ax, x=thr)
    ax.text(-np.log10(0.05), 1.0, " FDR = 0.05", transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=5.8, color=COL["ref"])
    ax.set_xlabel("−log$_{10}$(FDR)")
    return g

def fig2D(sf, D):
    b = D.csv("bootstrap")
    v = b["Bootstrap_stability"].to_numpy()
    ax = new_ax(sf, "Bootstrap stability (top 50 bridge genes)")
    bins = np.linspace(0, 1, 21)
    ax.hist(np.clip(v, 0, 0.9999), bins=bins, color=COL["bar"], zorder=2)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Proportion of 1,000 resamples meeting both criteria")
    ax.set_ylabel("Bridge genes")
    med = np.median(v)
    corner_text(ax, f"{(v >= 0.999).sum()} of {len(v)} genes selected in every resample\n"
                    f"median = {num(med, 2)}; IQR = {num(np.percentile(v, 25), 2)}–{num(np.percentile(v, 75), 2)}",
                "upper left")
    return b

# =============================================================================
# Figure 3  TME
# =============================================================================
def fig3A(sf, D):
    t = D.csv("tme_corr")
    order_r = ["CAF_marker_score", "Endothelial_marker_score", "Macrophage_marker_score", "Immune_marker_score",
               "Hypoxia_marker_score"]
    order_c = ["Angiogenesis_score", "EMT_score", "Interface_score"]
    M = t.pivot(index="TME_feature", columns="Outcome", values="rho").reindex(index=order_r, columns=order_c)
    ax = new_ax(sf, "TME marker scores vs program scores")
    heatmap(sf, ax, M.to_numpy(), [pretty(r) for r in order_r], [pretty(c) for c in order_c], DIV, -1, 1, "Spearman ρ")
    ax.set_ylabel("Marker score")
    return M.reset_index()

def fig3B(sf, D):
    t = D.csv("tme_bridge")
    r = t["Residual_Interface_rho"]
    sup = as_bool(t["Residual_support"])
    pos, neg = sup & (r > 0), sup & (r < 0)
    ax = new_ax(sf, "Bridge genes after TME adjustment")
    ax.scatter(t.loc[~sup, "Bridge_score"], r[~sup], s=4, color=COL["grey"], lw=0, zorder=1,
               label=f"Not retained (n = {fmt_int((~sup).sum())})")
    ax.scatter(t.loc[pos, "Bridge_score"], r[pos], s=5, color=COL["interface"], lw=0, zorder=2,
               label=f"Positive, retained (n = {fmt_int(pos.sum())})")
    ax.scatter(t.loc[neg, "Bridge_score"], r[neg], s=6, color=COL["accent"], lw=0, zorder=3,
               label=f"Negative, retained (n = {fmt_int(neg.sum())})")
    for yv in (0.20, -0.20):
        ref_line(ax, y=yv)
    ax.set_xlabel("Bridge score before adjustment")
    ax.set_ylabel("ρ with TME-adjusted Interface score")
    ax.set_ylim(min(-0.45, r.min() - 0.05), max(0.65, r.max() + 0.05))
    ax.legend(loc="lower right", markerscale=2.2)
    return t[["Gene", "Bridge_score", "Residual_Interface_rho", "Residual_support"]]

def fig3C(sf, D):
    c = D.csv("coupling_adj")
    names = {"raw": "Unadjusted", "purity": "Purity", "stromal_immune": "Stromal + immune",
             "purity_stromal_immune": "Purity + stromal + immune"}
    c["Label"] = c["model"].map(names).fillna(c["model"])
    c = c.set_index("model").reindex([k for k in names if k in set(c["model"])]).reset_index()
    ax = new_ax(sf, "Coupling after composition adjustment")
    raw = float(c.loc[c["model"] == "raw", "rho"].iloc[0])
    cols = [COL["text"] if m == "raw" else COL["bar"] for m in c["model"]]
    annot = [f"ρ = {num(r, 3)} ({100 * f:.0f}%)" for r, f in zip(c["rho"], c["retention_fraction"])]
    hbar(ax, c["Label"].tolist(), c["rho"].to_numpy(), color=cols, annot=annot, xlim=(0, 1.0), height=0.55, inside=True)
    ref_line(ax, x=raw)
    ax.set_xlabel("Angiogenesis–EMT Spearman ρ (partial)\n(% = share of the unadjusted ρ retained)")
    return c

def fig3D(sf, D):
    d = D.csv("cand_purity")
    keep = as_bool(d["retained_dual"])
    minr = np.minimum(d["rho_A"], d["rho_E"])
    n_all = None
    if D.has("cand_purity_all"):
        n_all = int(as_bool(D.csv("cand_purity_all")["retained_dual"]).sum())
    txt = f"Retained after purity: {keep.sum()}/{len(d)}"
    if n_all is not None:
        txt += f"\nafter purity + stromal + immune: {n_all}/{len(d)}"
    ax = new_ax(sf, "Final candidates after purity adjustment")
    dual_scatter(sf, ax, d["rho_A"], d["rho_E"], keep, minr, "Partial ρ with angiogenesis score",
                 "Partial ρ with EMT score", count_text=txt, cbar_label="Minimum partial ρ")
    return d

# =============================================================================
# Figure 4  Cellular context
# =============================================================================
def merged_compartments(D):
    """Per-gene, per-compartment expression with '-Fibroblast' merged into 'Fibroblast' (cell-weighted)."""
    d = D.csv("puram_by_comp")
    if "Ncells" not in d.columns or not (d["Compartment"] == "-Fibroblast").any():
        return d  # already the corrected table
    d["Compartment"] = d["Compartment"].replace({"-Fibroblast": "Fibroblast"})
    d["pos"] = d["PctExpressing"] / 100 * d["Ncells"]
    d["sum"] = d["MeanExpression"] * d["Ncells"]
    g = d.groupby(["Gene", "Compartment"], as_index=False)[["pos", "sum", "Ncells"]].sum()
    g["PctExpressing"] = 100 * g["pos"] / g["Ncells"]
    g["MeanExpression"] = g["sum"] / g["Ncells"]
    return g[["Gene", "Compartment", "MeanExpression", "PctExpressing", "Ncells"]]

def fig4A(sf, D):
    d = D.csv("puram_dist").sort_values("N", ascending=False)
    ax = new_ax(sf, "Dominant compartment of the 146 candidates")
    labels = [pretty(c) for c in d["Compartment"]]
    annot = [f"{int(n)} ({p:.1f}%)" for n, p in zip(d["N"], d["Percent"])]
    hbar(ax, labels, d["N"].to_numpy(), color=COL["bar"], annot=annot, xlim=(0, d["N"].max() * 1.3))
    ax.set_xlabel("Final candidates (n)")
    return d

def fig4B(sf, D):
    g = merged_compartments(D)
    g = g[g["Gene"].isin(FOCUSED)]
    P = g.pivot_table(index="Gene", columns="Compartment", values="PctExpressing").reindex(FOCUSED)
    order = ["Malignant", "Fibroblast", "Endothelial", "Macrophage", "Dendritic", "Mast", "B cell", "T cell", "myocyte"]
    order = [c for c in order if c in P.columns] + [c for c in P.columns if c not in order]
    P = P[order]
    if D.has("puram_dom_genes"):
        dg = D.csv("puram_dom_genes").set_index("Gene")["DominantCompartment"]
        dom_name = {gname: dg.get(gname) for gname in FOCUSED}
    else:
        E = g.pivot_table(index="Gene", columns="Compartment", values="MeanExpression").reindex(FOCUSED)[order]
        dom_name = {gname: E.loc[gname].idxmax() for gname in FOCUSED}
    dom = [(i, order.index(dom_name[gname])) for i, gname in enumerate(FOCUSED) if dom_name.get(gname) in order]
    ax = new_ax(sf, "Focused candidates across cell compartments")
    heatmap(sf, ax, P.to_numpy(), FOCUSED, [pretty(c) for c in order], SEQ, 0, 100,
            "% of cells expressing", fmt="{:.0f}", rot=40, outline=dom)
    ax.set_xlabel("Black box = compartment with highest mean expression", fontsize=6)
    out = P.reset_index().melt(id_vars="Gene", var_name="Compartment", value_name="PctExpressing")
    return out

def fig4C(sf, D):
    c = D.csv("epi_coupling")
    ax = new_ax(sf, "Coupling with an epithelial-restricted EMT score")
    lab = []
    for r in c.itertuples():
        nm = "All EMT signature genes" if "original" in str(r.EMT_definition) else "Epithelial-restricted"
        lab.append(f"{nm}\n({int(r.n_genes)} genes)")
    annot = [f"ρ = {num(r, 3)} ({100 * f:.1f}%)" for r, f in zip(c["rho"], c["retention_fraction"])]
    cols = [COL["text"], COL["bar"]][: len(c)]
    hbar(ax, lab, c["rho"].to_numpy(), color=cols, annot=annot, xlim=(0, 1.0), height=0.42, inside=True)
    ref_line(ax, x=float(c["rho"].iloc[0]))
    ax.set_xlabel("Angiogenesis–EMT Spearman ρ\n(% = share of the original ρ retained)")
    return c

def fig4D(sf, D):
    d = D.csv("frac_retention")
    keep = as_bool(d["retained_fraction_adjusted"])
    minr = np.minimum(d["rho_A_resid"], d["rho_E_resid"])
    lab = [(r.rho_A_resid, r.rho_E_resid, r.Gene) for r in d[d["Gene"].isin(FOCUSED)].itertuples()]
    ax = new_ax(sf, "Final candidates after cell-fraction adjustment")
    dual_scatter(sf, ax, d["rho_A_resid"], d["rho_E_resid"], keep, minr, "Adjusted ρ with angiogenesis score",
                 "Adjusted ρ with EMT score", count_text=f"Retained: {keep.sum()}/{len(d)}", labels=lab,
                 cbar_label="Minimum adjusted ρ")
    return d

# =============================================================================
# Figure 5  Deconvolution and purity
# =============================================================================
def fig5A(sf, D):
    d = D.csv("frac_purity").sort_values("rho_vs_ESTIMATE_purity", ascending=False)
    ax = new_ax(sf, "Deconvolved fractions vs ESTIMATE purity")
    v = d["rho_vs_ESTIMATE_purity"].to_numpy()
    cols = [COL["emt"] if x > 0 else COL["angio"] for x in v]
    hbar(ax, [pretty(x) for x in d["Fraction"]], v, color=cols, annot=[num(x, 2) for x in v], xlim=(-1.15, 1.15))
    ref_line(ax, x=0, color=COL["text"])
    ax.set_xlabel("Spearman ρ with ESTIMATE purity")
    return d

def fig5B(sf, D):
    pw = D.csv("pemt_pair")
    pt = D.csv("pemt_partial")
    get = lambda a, b: float(pw.loc[((pw["A"] == a) & (pw["B"] == b)) | ((pw["A"] == b) & (pw["B"] == a)), "rho"].iloc[0])
    rows = [("Interface–pEMT", get("Interface", "pEMT"), float(pt.loc[pt["comparison"].str.contains("pEMT \\| Purity"), "rho"].iloc[0]), "controlling for purity"),
            ("Interface–purity", get("Interface", "Purity"), float(pt.loc[pt["comparison"].str.contains("Purity \\| pEMT"), "rho"].iloc[0]), "controlling for pEMT"),
            ("pEMT–purity", get("Purity", "pEMT"), np.nan, "")]
    ax = new_ax(sf, "Interface score, pEMT score and purity")
    y = np.arange(len(rows))
    h = 0.36
    ax.barh(y - h / 2, [r[1] for r in rows], height=h, color=COL["bar"], label="Pairwise", zorder=2)
    ax.barh(y + h / 2, [r[2] for r in rows], height=h, color=COL["accent"], label="Partial", zorder=2)
    for yi, r in zip(y, rows):
        for off, v in ((-h / 2, r[1]), (h / 2, r[2])):
            if np.isfinite(v):
                ax.annotate(num(v, 2), (v, yi + off), xytext=(2.5 if v > 0 else -2.5, 0), textcoords="offset points",
                            ha="left" if v > 0 else "right", va="center", fontsize=6)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-1.0, 1.0)
    ref_line(ax, x=0, color=COL["text"])
    ax.set_xlabel("Spearman ρ")
    ax.legend(loc="lower right", ncol=1)
    return pd.DataFrame(rows, columns=["Comparison", "Pairwise_rho", "Partial_rho", "Partial_control"])

def final146(D):
    return D.csv("final146")

def fig5C(sf, D):
    f = final146(D)
    top = f.nlargest(15, "Integrated_rank_score").sort_values("Min_dual_rho", ascending=False).reset_index(drop=True)
    tme = "Residual_min_rho" if "Residual_min_rho" in top else "Residual_Interface_rho"
    ax = new_ax(sf, "External vs TME-residual support (top 15)")
    y = np.arange(len(top))
    for yi, (a, b) in enumerate(zip(top["Min_dual_rho"], top[tme])):
        ax.plot([a, b], [yi, yi], color=COL["grey"], lw=1.2, zorder=1)
    ax.scatter(top["Min_dual_rho"], y, color=COL["interface"], s=16, zorder=3, label="External cohort, minimum ρ")
    ax.scatter(top[tme], y, color=COL["accent"], marker="s", s=14, zorder=3, label="TME-residual, minimum ρ")
    ax.set_yticks(y, top["Gene"])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Spearman ρ")
    ax.legend(loc="lower right")
    return top[["Gene", "Min_dual_rho", tme, "Integrated_rank_score"]]

def fig5D(sf, D):
    f = final146(D)
    ax = new_ax(sf, "External vs TME-adjusted support (146 candidates)")
    sc = ax.scatter(f["Min_dual_rho"], f["Residual_Interface_rho"], c=f["Integrated_rank_score"], cmap=SEQ, s=11,
                    lw=0, zorder=2)
    ref_line(ax, y=0)
    ax.set_xlabel("External cohort (GSE30784), minimum ρ")
    ax.set_ylabel("ρ with TME-adjusted Interface score")
    colorbar(sf, sc, ax, "Integrated rank score")
    lab = [(r.Min_dual_rho, r.Residual_Interface_rho, r.Gene) for r in f[f["Gene"].isin(FOCUSED)].itertuples()]
    near_labels(ax, lab)
    return f[["Gene", "Min_dual_rho", "Residual_Interface_rho", "Integrated_rank_score"]]

# =============================================================================
# Figure 6  CNV and methylation
# =============================================================================
def cnv_top(D, n=15):
    c = D.csv("cnv")
    sup = as_bool(c["CNV_support"]) if "CNV_support" in c else c["FDR"] < 0.05
    return c[sup].nlargest(n, "CNV_expression_rho").reset_index(drop=True), int(sup.sum()), len(c)

def fig6A(sf, D):
    top, nsup, ntest = cnv_top(D)
    ax = new_ax(sf, "CNV–expression association (top 15)")
    v = top["CNV_expression_rho"].to_numpy()
    hbar(ax, top["Gene"].tolist(), v, color=COL["bar"], annot=[num(x, 2) for x in v], xlim=(0, v.max() * 1.2))
    ax.set_xlabel(f"Spearman ρ, copy number vs expression\n({fmt_int(nsup)} of {fmt_int(ntest)} tested genes with "
                  f"ρ > 0.20 and FDR < 0.05)")
    return top

def fig6B(sf, D):
    top, _, _ = cnv_top(D)
    cols = ["Amplification_fraction", "Gain_fraction", "Deletion_fraction", "Deep_deletion_fraction"]
    labels = ["Amplification\n(+2)", "Gain\n(≥ +1)", "Deletion\n(≤ −1)", "Deep deletion\n(−2)"]
    ax = new_ax(sf, "CNV event frequency (same 15 genes)")
    heatmap(sf, ax, 100 * top[cols].to_numpy(), top["Gene"].tolist(), labels, SEQ, 0,
            max(40, np.ceil(100 * top[cols].to_numpy().max() / 10) * 10), "% of tumors", fmt="{:.0f}", fs=5.6)
    return top[["Gene"] + cols]

def fig6C(sf, D):
    m = D.csv("meth_pairs")
    sup = as_bool(m["Canonical_promoter_repression"])
    ax = new_ax(sf, "Promoter CpG associations")
    ax.scatter(m.loc[~sup, "CpG_Interface_rho"], m.loc[~sup, "Meth_RNA_rho"], s=8, color=COL["grey"], lw=0, zorder=1)
    sc = ax.scatter(m.loc[sup, "CpG_Interface_rho"], m.loc[sup, "Meth_RNA_rho"], c=m.loc[sup, "Meth_RNA_rho"].abs(),
                    cmap=SEQ, s=12, lw=0, zorder=2)
    ref_line(ax, x=-0.20)
    ref_line(ax, y=-0.20)
    ref_line(ax, x=0, color="#DDDDDD")
    ref_line(ax, y=0, color="#DDDDDD")
    ax.set_xlabel("CpG methylation vs Interface score, ρ")
    ax.set_ylabel("CpG methylation vs gene expression, ρ")
    colorbar(sf, sc, ax, "|ρ| methylation vs expression")
    corner_text(ax, f"{sup.sum()} of {len(m)} promoter CpG–gene pairs:\nρ ≤ −0.20 and FDR < 0.05 for both", "upper right")
    return m

def fig6D(sf, D):
    g = D.csv("meth_genes")
    g = g[as_bool(g["Regulatory_methylation_support"])].nlargest(15, "Best_regulatory_strength")
    ax = new_ax(sf, "Promoter-methylation support (top 15)")
    v = g["Best_regulatory_strength"].to_numpy()
    cols = [COL["interface"] if x in FOCUSED else COL["bar"] for x in g["Gene"]]
    hbar(ax, g["Gene"].tolist(), v, color=cols, annot=[num(x, 2) for x in v], xlim=(0, v.max() * 1.2))
    mark_focused_ticks(ax, FOCUSED)
    ax.set_xlabel("|ρ|, strongest promoter CpG vs Interface score\n(green = focused candidate)")
    return g

# =============================================================================
# Figure 7  Methylation and miRNA distributions
# =============================================================================
def signed_hist(ax, v, bins):
    v = np.asarray(v, float)
    ax.hist(v[v < 0], bins=bins, color=COL["angio"], zorder=2, label="Negative")
    ax.hist(v[v >= 0], bins=bins, color=COL["emt"], zorder=2, label="Positive")
    ref_line(ax, x=0, color=COL["text"])

def fig7A(sf, D):
    h = D.csv("meth_hc")
    col = first_col(h, "Methylation_Interface_rho", "CpG_Interface_rho", "Interface_rho", "rho", contains=["rho"])
    v = pd.to_numeric(h[col], errors="coerce").dropna().to_numpy()
    ax = new_ax(sf, "CpG–Interface associations (high confidence)")
    signed_hist(ax, v, np.arange(-0.65, 0.66, 0.025))
    ax.set_xlim(-0.65, 0.65)
    ax.set_xlabel("Spearman ρ, CpG methylation vs Interface score")
    ax.set_ylabel("CpGs")
    corner_text(ax, f"{fmt_int(len(v))} CpGs with FDR < 0.05 and |ρ| ≥ 0.20\n"
                    f"positive: {fmt_int((v > 0).sum())}; negative: {fmt_int((v < 0).sum())}", "upper left")
    return pd.DataFrame({"rho": v})

def fig7B(sf, D):
    m = D.csv("mirna_tested")
    v = m["Interface_rho"].to_numpy(float)
    ax = new_ax(sf, f"miRNA–Interface associations ({fmt_int(len(v))} tested)")
    signed_hist(ax, v, np.arange(-0.6, 0.61, 0.025))
    ax.set_xlim(-0.62, 0.62)
    ax.set_xlabel("Spearman ρ, miRNA vs Interface score")
    ax.set_ylabel("miRNAs")
    corner_text(ax, f"median ρ = {num(np.median(v), 2)}\nnegative: {fmt_int((v < 0).sum())}; positive: {fmt_int((v > 0).sum())}",
                "upper right")
    return m[["miRNA", "Interface_rho"]]

def mimat_map(D):
    if not D.has("mimat_names"):
        return {}
    t = D.csv("mimat_names")
    a = first_col(t, "MIMAT", contains=["mimat"])
    b = first_col(t, "Mature_miRNA", "Name", contains=["name"])
    return dict(zip(t[a].astype(str), t[b].astype(str)))

def fig7C(sf, D):
    m = D.csv("mirna_tested")
    hc = as_bool(m["High_confidence"]) if "High_confidence" in m else m["FDR"] < 0.05
    q = m[hc].copy()
    neg = q.nsmallest(9, "Interface_rho")
    pos = q.nlargest(3, "Interface_rho")
    q = pd.concat([pos, neg]).sort_values("Interface_rho", ascending=False)
    mp = mimat_map(D)
    q["Label"] = [mp.get(str(x), str(x)) for x in q["miRNA"]]
    ax = new_ax(sf, "Strongest miRNA–Interface associations")
    v = q["Interface_rho"].to_numpy()
    cols = [COL["emt"] if x > 0 else COL["angio"] for x in v]
    hbar(ax, q["Label"].tolist(), v, color=cols, annot=[num(x, 2) for x in v], xlim=(-0.75, 0.75))
    ref_line(ax, x=0, color=COL["text"])
    ax.set_xlabel("Spearman ρ, miRNA vs Interface score")
    return q

def fig7D(sf, D):
    g = D.csv("mirna_genes").nlargest(15, "Inverse_FDR05_pair_count")
    ax = new_ax(sf, "Genes with inverse miRNA–target pairs")
    v = g["Inverse_FDR05_pair_count"].to_numpy()
    cols = [COL["interface"] if x in FOCUSED else COL["bar"] for x in g["Gene"]]
    hbar(ax, g["Gene"].tolist(), v, color=cols, annot=[f"best ρ = {num(r, 2)}" for r in g["Best_inverse_rho"]],
         xlim=(0, v.max() * 1.45))
    mark_focused_ticks(ax, FOCUSED)
    ax.set_xlabel("Inverse miRNA–target pairs (ρ ≤ −0.20, FDR < 0.05)\n(green = focused candidate)")
    return g

# =============================================================================
# Figure 8  miRNA multi-omics
# =============================================================================
NAMED_PAIRS = [("hsa-miR-200b-3p", "ETS1"), ("hsa-miR-17-5p", "JAK1"), ("hsa-miR-17-5p", "ABCA1"),
               ("hsa-miR-19a-3p", "ABCA1"), ("hsa-miR-93-5p", "LATS2")]

def fig8A(sf, D):
    p = D.csv("mirna_pairs")
    if "Inverse_FDR05" in p:
        p = p[as_bool(p["Inverse_FDR05"])]
    p["mlog"] = -np.log10(p["miRNA_target_FDR"].clip(lower=1e-300))
    strong = as_bool(p["Strong_experimental_evidence"])
    ax = new_ax(sf, "Inverse miRNA–target pairs")
    ax.scatter(p.loc[~strong, "miRNA_target_rho"], p.loc[~strong, "mlog"], s=6, color=COL["grey"], lw=0, zorder=1,
               label=f"Other pairs (n = {fmt_int((~strong).sum())})")
    ax.scatter(p.loc[strong, "miRNA_target_rho"], p.loc[strong, "mlog"], s=12, color=COL["accent"], lw=0, zorder=2,
               label=f"Strong experimental evidence (n = {fmt_int(strong.sum())})")
    ax.set_xlabel("Spearman ρ, miRNA vs target expression")
    ax.set_ylabel("−log$_{10}$(FDR)")
    lab = []
    for mi, ge in NAMED_PAIRS:
        r = p[(p["Mature_miRNA"] == mi) & (p["Gene"] == ge)]
        if len(r):
            lab.append((float(r["miRNA_target_rho"].iloc[0]), float(r["mlog"].iloc[0]), f"{mi} – {ge}"))
    ax.set_xlim(p["miRNA_target_rho"].min() - 0.03, -0.05)
    stacked_labels(ax, lab, side="right", x_text=0.40, min_gap=0.07, fs=5.6)
    ax.legend(loc="center right", markerscale=1.5)
    return p[["Mature_miRNA", "Gene", "miRNA_target_rho", "miRNA_target_FDR", "Strong_experimental_evidence"]]

def fig8B(sf, D):
    n = D.csv("network")
    mi_col = first_col(n, "Mature_miRNA", "source")
    ge_col = first_col(n, "Gene", "target")
    w_col = "miRNA_target_rho" if "miRNA_target_rho" in n else first_col(n, "weight")
    deg_m = n[mi_col].value_counts()
    deg_g = n[ge_col].value_counts()
    mirs = list(deg_m.sort_values(ascending=False).index)
    genes = list(deg_g.sort_values(ascending=False).index)
    ym = {m: 1 - k / max(len(mirs) - 1, 1) for k, m in enumerate(mirs)}
    yg = {g: 1 - k / max(len(genes) - 1, 1) for k, g in enumerate(genes)}
    ax = new_ax(sf, "miRNA–target network (strong experimental evidence)")
    w = n[w_col].abs()
    wn = (w - w.min()) / (w.max() - w.min() + 1e-9)
    for (_, r), a in zip(n.iterrows(), wn):
        ax.plot([0, 1], [ym[r[mi_col]], yg[r[ge_col]]], color="#7F7F7F", lw=0.5 + 0.9 * a, alpha=0.35 + 0.45 * a,
                zorder=1, solid_capstyle="round")
    ax.scatter([0] * len(mirs), [ym[m] for m in mirs], s=[14 + 9 * deg_m[m] for m in mirs], color=COL["accent"],
               zorder=3, lw=0)
    ax.scatter([1] * len(genes), [yg[g] for g in genes], s=[14 + 9 * deg_g[g] for g in genes], color=COL["interface"],
               zorder=3, lw=0)
    for m in mirs:
        ax.text(-0.05, ym[m], m, ha="right", va="center", fontsize=5.4)
    for g in genes:
        ax.text(1.05, yg[g], g, ha="left", va="center", fontsize=6)
    ax.set_xlim(-0.75, 1.35)
    ax.set_ylim(-0.06, 1.13)
    ax.axis("off")
    ax.text(0, 1.065, "miRNAs", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.text(1, 1.065, "Target genes", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax.text(0.5, -0.07, "Edge width = |ρ| between miRNA and target expression", ha="center", va="top", fontsize=5.8,
            color="#555555", transform=ax.transAxes)
    return n

EVIDENCE_COLS = [("Bridge_score", "Bridge\nscore"), ("Min_dual_rho", "External\nmin ρ"),
                 ("Residual_Interface_rho", "TME-\nresidual ρ"), ("CNV_expression_rho", "CNV–RNA\nρ"),
                 ("Best_inverse_rho", "miRNA\n|ρ|"), ("Methylation_best_abs_rho", "Methylation\n|ρ|")]

def evidence_matrix(f, genes):
    q = f.set_index("Gene").reindex(genes)
    M = []
    for c, _ in EVIDENCE_COLS:
        v = pd.to_numeric(q[c], errors="coerce")
        M.append(v.abs() if c in ("Best_inverse_rho",) else v)
    return np.vstack(M).T

def evidence_vmax(f):
    return float(np.nanmax(evidence_matrix(f, f["Gene"].tolist())))

def fig8C(sf, D):
    f = final146(D)
    others = [g for g in f.sort_values("Integrated_rank_score", ascending=False)["Gene"] if g not in FOCUSED][:9]
    genes = FOCUSED + others
    M = evidence_matrix(f, genes)
    ax = new_ax(sf, "Evidence by layer: focused and top-ranked candidates")
    heatmap(sf, ax, M, genes, [c[1] for c in EVIDENCE_COLS], SEQ, 0, evidence_vmax(f), "Value (ρ or score)", fs=5.6)
    ax.axhline(len(FOCUSED) - 0.5, color="white", lw=1.5)
    return pd.DataFrame(M, index=genes, columns=[c[0] for c in EVIDENCE_COLS]).reset_index(names="Gene")

def fig8D(sf, D):
    f = final146(D)
    mir = as_bool(f["miRNA_gene_support"])
    n4, n3, n = int(mir.sum()), int((~mir).sum()), len(f)
    ax = new_ax(sf, f"Evidence layers among the {n} final candidates")
    labels = ["RNA + CNV + methylation\n+ inverse miRNA support", "RNA + CNV + methylation\n(no miRNA support)"]
    hbar(ax, labels, [n4, n3], color=[COL["interface"], COL["muted"]],
         annot=[f"{n4} ({100 * n4 / n:.1f}%)", f"{n3} ({100 * n3 / n:.1f}%)"], xlim=(0, n * 1.0), height=0.42)
    ax.set_xlabel("Final candidates (n)")
    return pd.DataFrame({"Layers": ["4", "3"], "N": [n4, n3]})

# =============================================================================
# Figure 9  External cohort and cross-cohort coupling
# =============================================================================
def fig9A(sf, D):
    s = D.csv("gse_scores")
    rho, p = stats.spearmanr(s["Angiogenesis_score"], s["EMT_score"])
    za, ze = zscore(s["Angiogenesis_score"]), zscore(s["EMT_score"])
    ax = new_ax(sf, "Angiogenesis–EMT coupling in GSE30784 (OSCC)")
    sc = ax.scatter(za, ze, c=s["Interface_score"], cmap=SEQ, s=9, lw=0, zorder=2)
    b1, b0 = np.polyfit(za, ze, 1)
    xx = np.linspace(za.min(), za.max(), 50)
    ax.plot(xx, b0 + b1 * xx, color=COL["text"], lw=0.8, zorder=3)
    ax.set_xlabel("Angiogenesis score (z)")
    ax.set_ylabel("EMT score (z)")
    colorbar(sf, sc, ax, "Interface score")
    corner_text(ax, f"n = {len(s)}\nρ = {num(rho, 3)}\n{fmt_p(p)}")
    return s

def fig9B(sf, D):
    e = D.csv("gse_effects")
    order = ["Angiogenesis_score", "EMT_score", "Interface_score"]
    e = e.set_index("Program").reindex(order).reset_index()
    ax = new_ax(sf, "OSCC vs normal mucosa (GSE30784)")
    v = e["Rank_biserial_correlation"].to_numpy()
    annot = [f"r = {num(r, 2)};  {fmt_p(q, 'FDR')}" for r, q in zip(v, e["FDR"])]
    hbar(ax, [pretty(x) for x in e["Program"]], v, color=[COL["angio"], COL["emt"], COL["interface"]], annot=annot,
         xlim=(0, 1.0), inside=True, height=0.55, fs=5.8)
    n1, n2 = int(e["OSCC_N"].iloc[0]), int(e["Normal_N"].iloc[0])
    ax.set_xlabel(f"Rank-biserial correlation, OSCC (n = {n1}) vs normal mucosa (n = {n2})")
    return e

def fig9C(sf, D):
    s = D.csv("gse_summary").iloc[0]
    steps = [("Evaluated candidates", "Candidates_requested"), ("Mapped to the array", "Candidates_mapped"),
             ("Dual FDR < 0.05", "Dual_FDR05"), ("Dual FDR < 0.05, min ρ ≥ 0.20\n(final candidates)", "Dual_FDR05_minrho020"),
             ("Min ρ ≥ 0.30 (stricter subset)", "Exact_bridge_replication_minrho030")]
    vals = [int(s[c]) for _, c in steps]
    ax = new_ax(sf, "Candidate selection in GSE30784")
    cols = [COL["muted"]] * len(vals)
    cols[3] = COL["interface"]
    hbar(ax, [l for l, _ in steps], vals, color=cols, annot=[str(v) for v in vals], xlim=(0, max(vals) * 1.15))
    ax.set_xlabel("Genes (n)")
    corner_text(ax, "GSE30784 contributed to selection;\nnot an independent validation", "lower right", fs=5.6)
    return pd.DataFrame({"Step": [l.replace("\n", " ") for l, _ in steps], "N": vals})

def fig9D(sf, D):
    c = D.csv("cross_cohort").sort_values("Angio_EMT_rho", ascending=False)
    oscc = c["Type"].astype(str).str.contains("OSCC|HNSC|GEO", case=False) | c["Dataset"].astype(str).str.contains(
        "OSCC|GSE", case=False)
    lab = []
    for d, t in zip(c["Dataset"], c["Type"]):
        d = str(d)
        lab.append(d.replace("TCGA_OSCC", "TCGA-OSCC") if d.startswith(("GSE", "TCGA")) else f"TCGA-{d}")
    ax = new_ax(sf, "Angiogenesis–EMT coupling across 12 cohorts")
    v = c["Angio_EMT_rho"].to_numpy()
    cols = [COL["interface"] if o else COL["muted"] for o in oscc]
    hbar(ax, lab, v, color=cols, annot=[num(x, 2) for x in v], xlim=(0, 1.0))
    ax.set_xlabel("Spearman ρ")
    handles = [Line2D([], [], marker="s", ls="", color=COL["interface"], label="Oral cancer cohorts"),
               Line2D([], [], marker="s", ls="", color=COL["muted"], label="Other TCGA cancer types")]
    ax.legend(handles=handles, loc="lower right")
    out = c.copy()
    out["Label"] = lab
    return out

# =============================================================================
# Figure 10  CPTAC-HNSCC and integrated ranking
# =============================================================================
def fig10A(sf, D):
    d = D.csv("cptac_rep")
    keep = as_bool(d["replicates_dual"])
    minr = np.minimum(d["rho_A"], d["rho_E"])
    n = int(d["n_A"].max())
    lab = [(r.rho_A, r.rho_E, r.Gene) for r in d[d["Gene"].isin(FOCUSED)].itertuples()]
    ax = new_ax(sf, "Candidate RNA correlations in CPTAC-HNSCC")
    dual_scatter(sf, ax, d["rho_A"], d["rho_E"], keep, minr, "ρ with CPTAC angiogenesis score", "ρ with CPTAC EMT score",
                 count_text=f"{keep.sum()} of {len(d)} measurable candidates\nρ ≥ 0.20 and FDR < 0.05 for both\n(n = {n} tumors)",
                 labels=lab, cbar_label="Minimum ρ")
    return d

def fig10B(sf, D):
    c = D.csv("cptac_coupling").iloc[0]
    p = D.csv("cptac_protein").set_index("Gene").reindex(FOCUSED)
    M = p[["rho_protein_Interface", "rho_protein_mRNA"]].to_numpy(float)
    rows = [f"{g} (n = {int(n)})" for g, n in zip(FOCUSED, p["n_protein_Interface"])]
    ax = new_ax(sf, "CPTAC-HNSCC: program coupling and protein data")
    heatmap(sf, ax, M, rows, ["Protein vs\nInterface score", "Protein vs\nown mRNA"], DIV, -1, 1, "Spearman ρ", fmt="{:.2f}")
    ax.set_xlabel(f"RNA program coupling: ρ = {num(float(c['rho']), 3)}, n = {int(c['n'])}, {fmt_p(float(c['p']))}\n"
                  "Mixed-site HNSCC comparison cohort, not an independent OSCC validation", fontsize=6)
    out = p.reset_index()
    out["coupling_rho"], out["coupling_n"], out["coupling_p"] = c["rho"], c["n"], c["p"]
    return out

def fig10C(sf, D):
    f = final146(D)
    top = f.nlargest(15, "Integrated_rank_score")
    ax = new_ax(sf, "Top 15 candidates by integrated rank")
    v = top["Integrated_rank_score"].to_numpy()
    cols = [COL["interface"] if g in FOCUSED else COL["bar"] for g in top["Gene"]]
    hbar(ax, top["Gene"].tolist(), v, color=cols, annot=[num(x, 2) for x in v], xlim=(0, 1.0))
    mark_focused_ticks(ax, FOCUSED)
    ax.set_xlabel("Integrated rank score (green = focused candidate)")
    return top[["Gene", "Integrated_rank_score", "Integrated_rank"]]

def fig10D(sf, D):
    f = final146(D)
    genes = f.nlargest(15, "Integrated_rank_score")["Gene"].tolist()
    M = evidence_matrix(f, genes)
    ax = new_ax(sf, "Evidence by layer (top 15 candidates)")
    heatmap(sf, ax, M, genes, [c[1] for c in EVIDENCE_COLS], SEQ, 0, evidence_vmax(f), "Value (ρ or score)", fs=5.4)
    return pd.DataFrame(M, index=genes, columns=[c[0] for c in EVIDENCE_COLS]).reset_index(names="Gene")

# =============================================================================
# Figure 11  Signature robustness
# =============================================================================
def fig11A(sf, D):
    s = D.csv("sig_def")
    key = {"CustomA_CustomE": (0, 0), "CustomA_HallmarkE": (0, 1), "HallmarkA_CustomE": (1, 0),
           "HallmarkA_HallmarkE": (1, 1)}
    M = np.full((2, 2), np.nan)
    for r in s.itertuples():
        if r.definition in key:
            M[key[r.definition]] = r.rho
    ax = new_ax(sf, "Coupling with Hallmark signatures")
    heatmap(sf, ax, M, ["Custom", "Hallmark"], ["Custom", "Hallmark"], DIV, -1, 1, "Spearman ρ", fmt="ρ = {:.3f}", fs=6.3)
    ax.set_ylabel("Angiogenesis signature")
    ax.set_xlabel("EMT signature")
    return s

def fig11B(sf, D):
    l = D.csv("loo")
    base = float(D.csv("sig_def").query("definition == 'CustomA_CustomE'")["rho"].iloc[0]) if D.has("sig_def") else np.nan
    ax = new_ax(sf, "Leave-one-gene-out coupling")
    groups = [("Angio", "Angiogenesis gene\nremoved", COL["angio"]), ("EMT", "EMT gene\nremoved", COL["emt"])]
    rng = np.random.default_rng(42)
    for k, (key, _, c) in enumerate(groups, start=1):
        v = l.loc[l["dropped_from"].astype(str).str.startswith(key), "rho"].to_numpy()
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(Rectangle((k - 0.22, q1), 0.44, q3 - q1, fc=c, alpha=0.18, ec=c, lw=0.6, zorder=1))
        ax.plot([k - 0.22, k + 0.22], [med, med], color=c, lw=1.2, zorder=2)
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=c, lw=0, zorder=3)
    if np.isfinite(base):
        ref_line(ax, y=base)
        ax.text(2.88, base, f"all 40 genes:\nρ = {num(base, 3)}", va="bottom", ha="right", fontsize=5.8, color=COL["ref"])
    ax.set_xticks([1, 2], [g[1] for g in groups])
    ax.set_xlim(0.5, 2.9)
    ax.set_ylabel("Angiogenesis–EMT Spearman ρ")
    v = l["rho"]
    corner_text(ax, f"{len(l)} iterations; range {num(v.min(), 3)}–{num(v.max(), 3)}\nmedian ρ = {num(v.median(), 3)}",
                "lower left")
    return l

def fig11C(sf, D):
    n = D.csv("null_sig")["rho"].to_numpy(float)
    obs = float(D.csv("sig_def").query("definition == 'CustomA_CustomE'")["rho"].iloc[0])
    p = (1 + (n >= obs).sum()) / (len(n) + 1)
    ax = new_ax(sf, "Expression-matched random signatures")
    ax.hist(n, bins=np.arange(-0.7, 0.91, 0.04), color=COL["muted"], zorder=2)
    ax.axvline(obs, color=COL["emt"], lw=1.2, zorder=3)
    ax.text(obs - 0.02, 0.97, f"Observed\nρ = {num(obs, 3)}", transform=ax.get_xaxis_transform(), ha="right",
            va="top", fontsize=6, color=COL["emt"])
    ax.set_xlim(-0.7, 0.9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_xlabel("Angiogenesis–EMT ρ, random signature pairs")
    ax.set_ylabel("Random signature pairs")
    corner_text(ax, f"{fmt_int(len(n))} pairs; mean ρ = {num(n.mean(), 3)}\nmax ρ = {num(n.max(), 3)}; empirical P = {p:.3f}",
                "upper left")
    return pd.DataFrame({"null_rho": n})

def fig11D(sf, D):
    d = D.csv("persist")
    keep = as_bool(d["persists_hallmark"])
    minr = np.minimum(d["rho_A"], d["rho_E"])
    lab = [(r.rho_A, r.rho_E, r.Gene) for r in d[d["Gene"].isin(FOCUSED)].itertuples()]
    ax = new_ax(sf, "Candidates under Hallmark signatures")
    dual_scatter(sf, ax, d["rho_A"], d["rho_E"], keep, minr, "ρ with Hallmark angiogenesis score",
                 "ρ with Hallmark EMT score", count_text=f"Retained: {keep.sum()}/{len(d)}", labels=lab)
    return d

# =============================================================================
# Figure 12  Clinical
# =============================================================================
def box_strip(ax, groups, labels, colors):
    rng = np.random.default_rng(42)
    for k, (v, c) in enumerate(zip(groups, colors), start=1):
        v = np.asarray(v, float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color=c, alpha=0.45, lw=0, zorder=1)
        ax.add_patch(Rectangle((k - 0.25, q1), 0.5, iqr, fc="none", ec=COL["text"], lw=0.7, zorder=3))
        ax.plot([k - 0.25, k + 0.25], [med, med], color=COL["text"], lw=1.3, zorder=4)
        ax.plot([k, k], [lo, q1], color=COL["text"], lw=0.6, zorder=2)
        ax.plot([k, k], [q3, hi], color=COL["text"], lw=0.6, zorder=2)
    ax.set_xticks(range(1, len(groups) + 1), labels)
    ax.set_xlim(0.4, len(groups) + 0.6)
    allv = np.concatenate([np.asarray(v, float) for v in groups])
    ax.set_ylim(allv.min() - 0.3, allv.max() + 0.32 * (allv.max() - allv.min()))

def fig12A(sf, D):
    d = D.csv("clin_stage").dropna()
    roman = {1: "I", 2: "II", 3: "III", 4: "IV"}
    st = d["Stage_ordinal"].astype(int)
    groups = [d.loc[st == k, "Interface_score"] for k in sorted(st.unique())]
    labels = [f"{roman[k]}\n(n = {(st == k).sum()})" for k in sorted(st.unique())]
    h, p = stats.kruskal(*groups)
    ax = new_ax(sf, "Interface score by pathologic stage")
    box_strip(ax, groups, labels, [COL["bar"]] * len(groups))
    ax.set_xlabel("Pathologic stage")
    ax.set_ylabel("Interface score")
    corner_text(ax, f"Kruskal–Wallis, n = {len(d)}\n{fmt_p(p)}", "upper right")
    return d

def fig12B(sf, D):
    d = D.csv("clin_nodal").dropna()
    npos = d["N_positive"].astype(int)
    g0, g1 = d.loc[npos == 0, "Interface_score"], d.loc[npos == 1, "Interface_score"]
    u, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
    ax = new_ax(sf, "Interface score by nodal status")
    box_strip(ax, [g0, g1], [f"N0\n(n = {len(g0)})", f"N+\n(n = {len(g1)})"], [COL["bar"], COL["emt"]])
    ax.set_xlabel("Pathologic nodal status")
    ax.set_ylabel("Interface score")
    corner_text(ax, f"Mann–Whitney U, n = {len(d)}\n{fmt_p(p)}", "upper right")
    return d

def km_curve(t, e):
    t, e = np.asarray(t, float), np.asarray(e, int)
    times, surv, s = [0.0], [1.0], 1.0
    for u in np.unique(t[e == 1]):
        n_at = (t >= u).sum()
        d_ = ((t == u) & (e == 1)).sum()
        s *= 1 - d_ / n_at
        times.append(u)
        surv.append(s)
    return np.array(times), np.array(surv)

def logrank(t1, e1, t2, e2):
    t = np.r_[t1, t2].astype(float)
    e = np.r_[e1, e2].astype(int)
    g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    o1 = e1_ = v = 0.0
    for u in np.unique(t[e == 1]):
        at = t >= u
        n_, n1 = at.sum(), (at & (g == 0)).sum()
        d_ = ((t == u) & (e == 1)).sum()
        d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        o1 += d1
        e1_ += d_ * n1 / n_
        if n_ > 1:
            v += d_ * (n1 / n_) * (1 - n1 / n_) * (n_ - d_) / (n_ - 1)
    chi = (o1 - e1_) ** 2 / v
    return chi, stats.chi2.sf(chi, 1)

def fig12C(sf, D):
    k = D.csv("km").dropna(subset=["OS_time_months", "OS_event"])
    gs = sf.add_gridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.05)
    ax = sf.add_subplot(gs[0])
    ax.set_title("Overall survival by Interface group", fontweight="bold", pad=4)
    risk = sf.add_subplot(gs[1], sharex=ax)
    grp = [("High Interface", COL["emt"]), ("Low Interface", COL["angio"])]
    data = {}
    for name, c in grp:
        q = k[k["Interface_group"] == name]
        t, e = q["OS_time_months"].to_numpy(float), q["OS_event"].to_numpy(int)
        data[name] = (t, e)
        tt, ss = km_curve(t, e)
        ax.step(tt, ss, where="post", color=c, lw=1.0, label=f"{name.split()[0]} (n = {len(q)})")
        cens = t[e == 0]
        idx = np.searchsorted(tt, cens, side="right") - 1
        ax.scatter(cens, ss[idx], marker="|", s=12, color=c, lw=0.6, zorder=3)
    chi, p = logrank(*data["High Interface"], *data["Low Interface"])
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Overall survival probability")
    ax.legend(loc="lower left", title="Interface score (median split)", title_fontsize=6.3)
    corner_text(ax, f"Log-rank {fmt_p(p)}", "upper right")
    plt.setp(ax.get_xticklabels(), visible=False)
    ticks = np.arange(0, np.nanmax(k["OS_time_months"]) + 1, 50)
    risk.set_xlim(-5, ticks.max() + 15)
    for j, (name, c) in enumerate(grp):
        t, _ = data[name]
        for x in ticks:
            risk.text(x, 1 - j, str(int((t >= x).sum())), ha="center", va="center", fontsize=5.8, color=c)
    risk.set_yticks([1, 0], ["High", "Low"])
    risk.set_ylim(-0.6, 1.6)
    risk.tick_params(axis="y", length=0)
    risk.spines["left"].set_visible(False)
    risk.set_xticks(ticks)
    risk.set_xlabel("Months")
    risk.text(0.0, 1.0, "Number at risk", transform=risk.transAxes, fontsize=5.8, ha="left", va="bottom")
    return k

def fig12D(sf, D):
    c = D.csv("cox")
    c = c[c["Term"].astype(str).str.contains("Interface")].reset_index(drop=True)
    names = {"Interface_univariable": "Univariable", "Interface_multivariable_stage": "Adjusted for stage",
             "Interface_multivariable_nodal": "Adjusted for nodal status"}
    c["Label"] = [f"{names.get(m, pretty(m))}\nn = {int(n)}; {int(ev)} events" for m, n, ev in zip(c["Model"], c["N"], c["Events"])]
    gs = sf.add_gridspec(1, 2, width_ratios=[1.0, 0.85], wspace=0.0)
    ax = sf.add_subplot(gs[0])
    tab = sf.add_subplot(gs[1], sharey=ax)
    ax.set_title("Interface score and overall survival", fontweight="bold", pad=4)
    y = np.arange(len(c))
    ax.errorbar(c["HR"], y, xerr=[c["HR"] - c["CI95_low"], c["CI95_high"] - c["HR"]], fmt="o", color=COL["bar"],
                ms=4, lw=1.0, capsize=2, zorder=3)
    ref_line(ax, x=1.0)
    ax.set_yticks(y, c["Label"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Hazard ratio per 1-SD increase")
    lo, hi = c["CI95_low"].min(), c["CI95_high"].max()
    ax.set_xlim(min(0.75, lo - 0.03), max(1.15, hi + 0.03))
    ax.set_ylim(len(c) - 0.4, -1.0)
    tab.set_xlim(0, 1)
    tab.axis("off")
    tab.text(0.06, -0.8, "HR (95% CI)", fontweight="bold", fontsize=6.3, va="center")
    tab.text(0.97, -0.8, "P", fontweight="bold", fontsize=6.3, va="center", ha="right")
    for yi, r in zip(y, c.itertuples()):
        tab.text(0.06, yi, f"{num(r.HR, 2)} ({num(r.CI95_low, 2)}–{num(r.CI95_high, 2)})", fontsize=6.3, va="center")
        tab.text(0.97, yi, f"{r.pvalue:.3f}", fontsize=6.3, va="center", ha="right")
    return c

# =============================================================================
# Figure 13  QC and pathways
# =============================================================================
def fig13A(sf, D):
    q = D.csv("ph")
    q["mlog"] = -np.log10(q["p"].clip(lower=1e-300))
    models = list(dict.fromkeys(q["Model"]))
    q["Label"] = [f"{pretty(v)} ({'stage' if 'tage' in m else 'nodal'} model)" for v, m in zip(q["Variable"], q["Model"])]
    q = q.sort_values(["Model", "mlog"], ascending=[False, False]).reset_index(drop=True)
    ax = new_ax(sf, "Proportional-hazards checks (Schoenfeld)")
    y = np.arange(len(q))
    cols = [COL["angio"] if "tage" in m else COL["emt"] for m in q["Model"]]
    ax.hlines(y, 0, q["mlog"], color=cols, lw=1.2, zorder=2)
    ax.scatter(q["mlog"], y, color=cols, s=16, zorder=3)
    ax.set_yticks(y, q["Label"])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    thr = -np.log10(0.05)
    ref_line(ax, x=thr)
    ax.text(thr, 1.0, " P = 0.05", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=5.8, color=COL["ref"])
    ax.set_xlim(0, thr * 1.35)
    ax.set_xlabel("−log$_{10}$(P), proportional-hazards test")
    corner_text(ax, f"all P > 0.05 (smallest P = {q['p'].min():.2f})", "lower right", fs=5.8)
    return q

def kegg_panel(sf, D, key, title):
    k = D.csv(key)
    if k["FDR"].iloc[0] > k["FDR"].iloc[-1]:   # saved bottom-to-top for barh; show the strongest on top
        k = k.iloc[::-1].reset_index(drop=True)
    ax = new_ax(sf, title)
    v = k["Enrichment_ratio"].to_numpy()
    annot = [f"n = {int(n)};  {fmt_p(f, 'FDR')}" for n, f in zip(k["Overlap_count"], k["FDR"])]
    labels = [textwrap.fill(str(x), 24) for x in k["Pathway"]]   # official KEGG names, wrapped
    hbar(ax, labels, v, color=COL["bar"], annot=annot, xlim=(0, v.max() * 2.05), fs=5.5)
    ax.set_xlabel("Enrichment ratio (observed / expected)")
    return k

def fig13B(sf, D):
    return kegg_panel(sf, D, "kegg_bridge", "KEGG: bridge genes (10 of 107 pathways)")

def fig13C(sf, D):
    return kegg_panel(sf, D, "kegg_146", "KEGG: final 146 candidates")

def fig13D(sf, D):
    c = D.csv("kegg_conc")
    names = {"Bridge_2396": "Bridge genes\n(2,396)", "Final_146": "Final candidates\n(146)"}
    union = c["Common"] + c["Custom_only"] + c["GSEApy_only"]
    pct = (100 * c["Common"] / union).to_numpy()
    ax = new_ax(sf, "KEGG results reproduced with GSEApy")
    annot = [f"{int(cm)} of {int(u)} pathways in both" for cm, u in zip(c["Common"], union)]
    hbar(ax, [names.get(g, pretty(g)) for g in c["Gene_set"]], pct, color=COL["interface"], annot=annot,
         xlim=(0, 100), inside=True, height=0.42)
    ax.set_xlabel("Significant pathways (FDR < 0.05) found by both, %\n"
                  f"custom test only: {', '.join(str(int(x)) for x in c['Custom_only'])}; "
                  f"GSEApy only: {', '.join(str(int(x)) for x in c['GSEApy_only'])}")
    return c

# =============================================================================
# Assembly
# =============================================================================
FIGURES = {
    1: ("Figure01_Discovery", [("A", fig1A, "Angiogenesis–EMT coupling in TCGA-OSCC"), ("B", fig1B, "Gene correlations with both programs"),
                               ("C", fig1C, "Top 15 bridge genes"), ("D", fig1D, "Bridge genes: observed vs permutation null")]),
    2: ("Figure02_Bridge_Characterization", [("A", fig2A, "Score orientation"), ("B", fig2B, "Program score distributions"),
                                             ("C", fig2C, "Gene-set over-representation"), ("D", fig2D, "Bootstrap stability")]),
    3: ("Figure03_TME_Robustness", [("A", fig3A, "TME marker scores"), ("B", fig3B, "Bridge genes after TME adjustment"),
                                    ("C", fig3C, "Coupling after composition adjustment"), ("D", fig3D, "Candidates after purity adjustment")]),
    4: ("Figure04_Cellular_Context", [("A", fig4A, "Dominant compartment"), ("B", fig4B, "Focused candidates by compartment"),
                                      ("C", fig4C, "Epithelial-restricted EMT"), ("D", fig4D, "Cell-fraction adjustment")]),
    5: ("Figure05_Deconvolution", [("A", fig5A, "Fractions vs purity"), ("B", fig5B, "Interface, pEMT and purity"),
                                   ("C", fig5C, "External vs TME-residual"), ("D", fig5D, "External vs TME-adjusted")]),
    6: ("Figure06_CNV_Methylation", [("A", fig6A, "CNV–expression"), ("B", fig6B, "CNV events"),
                                     ("C", fig6C, "Promoter CpGs"), ("D", fig6D, "Promoter-methylation support")]),
    7: ("Figure07_Methylation_miRNA", [("A", fig7A, "CpG–Interface associations"), ("B", fig7B, "miRNA–Interface associations"),
                                       ("C", fig7C, "Strongest miRNAs"), ("D", fig7D, "Inverse miRNA–target pairs")]),
    8: ("Figure08_miRNA_Multiomics", [("A", fig8A, "Inverse miRNA–target pairs"), ("B", fig8B, "miRNA–target network"),
                                      ("C", fig8C, "Evidence by layer"), ("D", fig8D, "Evidence layers")]),
    9: ("Figure09_External_Validation", [("A", fig9A, "GSE30784 coupling"), ("B", fig9B, "OSCC vs normal"),
                                         ("C", fig9C, "Candidate selection"), ("D", fig9D, "Coupling across cohorts")]),
    10: ("Figure10_CPTAC_Candidates", [("A", fig10A, "CPTAC candidate RNA"), ("B", fig10B, "CPTAC coupling and protein"),
                                       ("C", fig10C, "Integrated rank"), ("D", fig10D, "Evidence by layer")]),
    11: ("Figure11_Signature_Robustness", [("A", fig11A, "Hallmark signatures"), ("B", fig11B, "Leave-one-gene-out"),
                                           ("C", fig11C, "Random signatures"), ("D", fig11D, "Hallmark persistence")]),
    12: ("Figure12_Clinical", [("A", fig12A, "Stage"), ("B", fig12B, "Nodal status"), ("C", fig12C, "Overall survival"),
                               ("D", fig12D, "Cox models")]),
    13: ("Figure13_Pathways_QC", [("A", fig13A, "Proportional hazards"), ("B", fig13B, "KEGG bridge genes"),
                                  ("C", fig13C, "KEGG final candidates"), ("D", fig13D, "GSEApy concordance")]),
}

def new_figure():
    try:
        fig = plt.figure(figsize=(FIG_W, FIG_H), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.03, h_pad=0.04, wspace=0.02, hspace=0.02)
    except (TypeError, AttributeError):  # matplotlib < 3.6
        fig = plt.figure(figsize=(FIG_W, FIG_H), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.03, h_pad=0.04, wspace=0.02, hspace=0.02)
    return fig

def build_figure(no, D, out, log):
    name, panels = FIGURES[no]
    fig = new_figure()
    sfs = fig.subfigures(2, 2, wspace=0.03, hspace=0.03)
    for sf, (letter, func, short) in zip(np.ravel(sfs), panels):
        before = set(D.used)
        try:
            src = func(sf, D)
            status, note = "drawn", ""
            if isinstance(src, pd.DataFrame):
                (out / "SourceData").mkdir(parents=True, exist_ok=True)
                src.to_csv(out / "SourceData" / f"Fig{no:02d}{letter}.csv", index=False)
        except MissingInput as e:
            for a in list(sf.axes):
                a.remove()
            placeholder(sf, short, str(e))
            status, note = "missing input", str(e)
        except Exception as e:  # keep going; report the problem
            for a in list(sf.axes):
                a.remove()
            placeholder(sf, short, f"{type(e).__name__}: {e}")
            status, note = "error", traceback.format_exc(limit=2)
        sf.text(0.0, 1.0, letter, fontsize=11, fontweight="bold", ha="left", va="top")
        files = sorted(set(D.used) - before) or sorted(D.used)
        log.append({"Figure": no, "Panel": letter, "Status": status,
                    "Inputs": "; ".join(D.used[k] for k in files if k in D.used), "Note": note})
    png, pdf = out / f"{name}.png", out / f"{name}.pdf"
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return png

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/blue/rcstudents/sr.das/oscc_project", help="project root")
    ap.add_argument("--out", default=None, help="output folder (default <root>/figures/uniform_v8)")
    ap.add_argument("--figures", default="1-13", help="e.g. 1-13, or 4,10")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "figures" / "uniform_v8"
    out.mkdir(parents=True, exist_ok=True)
    sel = []
    for part in a.figures.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            sel += list(range(int(lo), int(hi) + 1))
        elif part.strip():
            sel.append(int(part))
    set_style()
    D = Data(root)
    log = []
    for no in sel:
        png = build_figure(no, D, out, log)
        print(f"Figure {no:2d}: {png}")
    lg = pd.DataFrame(log)
    lg.to_csv(out / "figure_build_log.csv", index=False)
    bad = lg[lg["Status"] != "drawn"]
    if len(bad):
        print("\nPanels not drawn:")
        for r in bad.itertuples():
            print(f"  Fig {r.Figure}{r.Panel}: {r.Status} - {r.Note.splitlines()[-1] if r.Note else ''}")
    print(f"\nLog: {out / 'figure_build_log.csv'}")
    return 0 if not len(bad) else 1

if __name__ == "__main__":
    sys.exit(main())