#!/usr/bin/env python3
"""
Paper 1 — Key-paper-style publication figures
===============================================

Visual benchmark:
Simkin D, Barrett TF, et al.
"Spatial analysis of head and neck cancer identifies two ecosystems with
distinct modes of epithelial-to-mesenchymal transition."
Nature Genetics (2026). DOI: 10.1038/s41588-026-02723-7

This script adapts the SAME PANEL GRAMMAR used in that paper's main figures:
- dense multi-panel layouts
- lower-case panel labels
- compact sans-serif typography
- thin axes
- box/violin/scatter/ridge-like plots
- diverging heatmaps
- restrained pastel + dark accent palette
- no giant presentation titles
- no decorative workflow icons

It DOES NOT copy their artwork or data. It maps your OSCC bulk multiomics
analyses into analogous panel structures.

Outputs:
  figures/paper1_keypaper_style/
    Figure1_KeyPaperStyle.png/.pdf
    Figure2_KeyPaperStyle.png/.pdf
    Figure3_KeyPaperStyle.png/.pdf
    Figure4_KeyPaperStyle.png/.pdf
    Figure5_KeyPaperStyle.png/.pdf
    Figure6_KeyPaperStyle.png/.pdf
    figure_manifest.csv
    detected_inputs.txt

PNG: 600 dpi
PDF: vector where practical
No seaborn.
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
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.stats import spearmanr, gaussian_kde

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"
OUT = ROOT / "figures" / "paper1_keypaper_style"
OUT.mkdir(parents=True, exist_ok=True)

RNA = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"
TCGA_SCORES = TABLES / "program_scores.csv"
TME_SCORES = TABLES / "tme_patient_scores.csv"
GEO_VALID = TABLES / "GSE30784_stringent_candidate_validation.csv"
GEO_SCORES = TABLES / "GSE30784_program_scores.csv"
FINAL146 = V2 / "final146_separate_tme_residualization.csv"
METH = V2 / "methylation_regulatory_gene_summary.csv"
MIRNA = TABLES / "mirna_gene_level_summary.csv"
CNV = TABLES / "cnv_expression_associations.csv"

# Palette adapted from the public figure code / visual grammar in Simkin et al.
PINK = "#FC9272"
ORANGE = "#FD8D3C"
YELLOW = "#DDCC77"
BLUE = "#88CCEE"
GREEN = "#74C476"
PURPLE = "#51127C"
MAGENTA = "#C73D73"
PALE = "#FCF2B4"
GREY = "#BDBDBD"
LGREY = "#E6E6E6"
DARK = "#333333"
WHITE = "#FFFFFF"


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
        if norm(x) in mp:
            return mp[norm(x)]
    for c in df.columns:
        n = norm(c)
        if contains and all(t in n for t in contains) and not any(e in n for e in excludes):
            return c
    return None


def gene_col(df):
    return find_col(df, exact=("Gene","Gene_Symbol","gene"), contains=("gene",))


def num(x):
    return pd.to_numeric(x, errors="coerce")


def as_bool(x):
    if pd.api.types.is_bool_dtype(x):
        return x.fillna(False)
    return x.astype(str).str.strip().str.lower().isin(["true","1","yes","y","t"])


def theme():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 6.7,
        "axes.titlesize": 7.4,
        "axes.labelsize": 7.0,
        "axes.linewidth": 0.55,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 5.8,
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
    ax.tick_params(width=.55, length=2.2)
    if grid:
        ax.grid(axis="y", color="#EEEEEE", linewidth=.45, zorder=0)


def panel(ax, label, x=-0.12, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="top", ha="left")


def save(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf


def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def locate_bridge_table():
    preferred = [
        TABLES/"gene_program_correlations.csv",
        TABLES/"bridge_gene_correlations.csv",
        TABLES/"bridge_genes_filtered_strict.csv",
        TABLES/"bridge_genes.csv",
        RESULTS/"gene_program_correlations.csv",
    ]
    for p in preferred:
        if p.exists():
            try:
                d = pd.read_csv(p, nrows=5, low_memory=False)
                a = find_col(d, contains=("angio","rho"))
                e = find_col(d, contains=("emt","rho"))
                if a and e:
                    return p
            except Exception:
                pass
    for p in sorted(TABLES.glob("*.csv")):
        try:
            d = pd.read_csv(p, nrows=5, low_memory=False)
        except Exception:
            continue
        a = find_col(d, contains=("angio","rho"))
        e = find_col(d, contains=("emt","rho"))
        if a and e:
            try:
                n = sum(1 for _ in open(p, "rb")) - 1
            except Exception:
                n = 0
            if n > 1000:
                return p
    return None


def locate_pathway_table():
    preferred = [
        TABLES/"pathway_enrichment.csv",
        TABLES/"bridge_pathway_enrichment.csv",
        RESULTS/"pathway_enrichment.csv",
    ]
    for p in preferred:
        if p.exists():
            return p
    for p in sorted(TABLES.glob("*.csv")):
        n = norm(p.name)
        if "pathway" in n or "enrich" in n:
            return p
    return None


BRIDGE = locate_bridge_table()
PATHWAY = locate_pathway_table()


def load_rna():
    d = read(RNA)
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
    pid = find_col(d, exact=("Patient","patient_id","sample","sample_id","bcr_patient_barcode"))
    if pid is None:
        pid = d.columns[0]
    d["Patient"] = d[pid].map(tcga_patient)
    a = find_col(d, exact=("Angio_score","Angiogenesis_score"), contains=("angio",))
    e = find_col(d, exact=("EMT_score",), contains=("emt",))
    i = find_col(d, exact=("Interface_score",), contains=("interface",))
    if not a or not e:
        raise ValueError("Could not detect Angio/EMT scores.")
    out = pd.DataFrame({"Patient":d["Patient"],
                        "Angio":num(d[a]),
                        "EMT":num(d[e])})
    if i:
        out["Interface"] = num(d[i])
    else:
        raw = (out["Angio"]+out["EMT"])/2
        out["Interface"] = (raw-raw.mean())/raw.std(ddof=1)
    return out.drop_duplicates("Patient")


def load_final146():
    d = read(FINAL146)
    g = gene_col(d)
    d["Gene"] = d[g].map(clean_gene)
    return d


def load_bridge():
    if BRIDGE is None:
        raise FileNotFoundError("No genome-wide Angio/EMT correlation table detected.")
    d = read(BRIDGE)
    g = gene_col(d)
    if g is None:
        g = d.columns[0]
    d["Gene"] = d[g].map(clean_gene)
    a = find_col(d, exact=("Angio_rho","rho_Angio"), contains=("angio","rho"))
    e = find_col(d, exact=("EMT_rho","rho_EMT"), contains=("emt","rho"))
    d["Angio_rho_plot"] = num(d[a])
    d["EMT_rho_plot"] = num(d[e])
    d["min_rho_plot"] = d[["Angio_rho_plot","EMT_rho_plot"]].min(axis=1)
    return d


def get_ext_cols(d):
    a = None
    e = None
    # prefer explicit GEO/GSE columns
    for c in d.columns:
        n = norm(c)
        if "rho" in n and "angio" in n and any(t in n for t in ["geo","gse","external","validation"]):
            a = c; break
    for c in d.columns:
        n = norm(c)
        if "rho" in n and "emt" in n and any(t in n for t in ["geo","gse","external","validation"]):
            e = c; break
    if a is None:
        a = find_col(d, exact=("rho_Angio",), contains=("rho","angio"))
    if e is None:
        e = find_col(d, exact=("rho_EMT",), contains=("rho","emt"))
    return a, e


def merge_evidence():
    d = load_final146()

    # GEO validation
    if GEO_VALID.exists():
        g = read(GEO_VALID)
        gg = gene_col(g)
        if gg:
            g["Gene"] = g[gg].map(clean_gene)
            ren = {}
            keep = ["Gene"]
            for c in g.columns:
                n = norm(c)
                if c == "Gene":
                    continue
                if ("rho" in n or "fdr" in n or "dual" in n) and ("angio" in n or "emt" in n or "interface" in n or "dual" in n):
                    keep.append(c)
                    if c in d.columns:
                        ren[c] = "GEO_" + c
            d = d.merge(g[list(dict.fromkeys(keep))].rename(columns=ren).drop_duplicates("Gene"), on="Gene", how="left")

    # Methylation
    if METH.exists():
        m = read(METH)
        m["Gene"] = m["Gene"].map(clean_gene)
        keep = ["Gene"] + [c for c in [
            "Regulatory_methylation_support","Best_regulatory_strength",
            "Best_CpG","Best_CpG_Interface_rho","Best_Meth_RNA_rho",
            "Canonical_regulatory_pairs","Promoter_pairs_tested"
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
                    "best_inverse_rho","best_inverse_fdr",
                    "mirna_gene_support","strong_evidence","supporting_mirna"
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
        if "rho" in n and "cnv" in n and "interface" not in n:
            return c
    # in some source tables the rho column is generic after merge
    for c in d.columns:
        n = norm(c)
        if c.startswith("CNV_") and "rho" in n:
            return c
    return None


def discovery_cols(d):
    a = find_col(d, exact=("Angio_rho","Discovery_Angio_rho"), contains=("angio","rho"), excludes=("residual","geo","gse"))
    e = find_col(d, exact=("EMT_rho","Discovery_EMT_rho"), contains=("emt","rho"), excludes=("residual","geo","gse"))
    return a, e


def evidence_components(d):
    w = pd.DataFrame({"Gene":d["Gene"]})
    da,de = discovery_cols(d)
    ea,ee = get_ext_cols(d)
    if da and de:
        w["Discovery"] = pd.concat([num(d[da]),num(d[de])],axis=1).min(axis=1)
    else:
        w["Discovery"] = np.nan
    if ea and ee:
        w["External"] = pd.concat([num(d[ea]),num(d[ee])],axis=1).min(axis=1)
    else:
        w["External"] = np.nan
    if "Residual_Angio_rho" in d.columns and "Residual_EMT_rho" in d.columns:
        w["TME residual"] = pd.concat([num(d["Residual_Angio_rho"]),num(d["Residual_EMT_rho"])],axis=1).min(axis=1)
    else:
        w["TME residual"] = np.nan
    cc = cnv_rho_col(d)
    w["CNV"] = num(d[cc]).clip(lower=0) if cc else np.nan
    w["Methylation"] = num(d["Best_regulatory_strength"]).fillna(0) if "Best_regulatory_strength" in d.columns else 0
    mc = best_mirna_rho_col(d)
    w["miRNA"] = (-num(d[mc])).clip(lower=0) if mc else np.nan

    comps = ["Discovery","External","TME residual","CNV","Methylation","miRNA"]
    for c in comps:
        w[c+"_pct"] = w[c].rank(pct=True, method="average")
    w["Consensus"] = w[[c+"_pct" for c in comps]].mean(axis=1, skipna=True)
    return w


def violin(ax, arrays, positions, colors, width=.75):
    parts = ax.violinplot(arrays, positions=positions, widths=width,
                          showmeans=False, showmedians=False, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(.45)
        body.set_alpha(.8)
    for arr,pos in zip(arrays,positions):
        arr=np.asarray(arr,float)
        arr=arr[np.isfinite(arr)]
        if len(arr):
            q1,med,q3=np.percentile(arr,[25,50,75])
            ax.plot([pos,pos],[q1,q3],lw=2.2,color="black",solid_capstyle="butt")
            ax.scatter([pos],[med],s=7,color="white",edgecolor="black",linewidth=.35,zorder=4)


# ------------------------------------------------------------------
# FIGURE 1 — architecture adapted from Simkin Fig. 1
# ------------------------------------------------------------------
def figure1():
    scores = load_tcga_scores()
    rna = load_rna()

    # 20+20 signature genes recovered from source audit output
    sig_file = V2/"signature_gene_sets.csv"
    sig = read(sig_file)
    prog_col = find_col(sig, exact=("Program",), contains=("program",))
    gene = find_col(sig, exact=("Gene",), contains=("gene",))
    ang = sig.loc[sig[prog_col].astype(str).str.contains("Angio",case=False),gene].map(clean_gene).tolist()
    emt = sig.loc[sig[prog_col].astype(str).str.fullmatch("EMT",case=False,na=False),gene].map(clean_gene).tolist()
    genes = [g for g in ang+emt if g in rna.index]

    common = [p for p in scores.Patient if p in rna.columns]
    ss = scores.set_index("Patient").loc[common]
    order = ss.sort_values("Interface").index.tolist()
    x = rna.loc[genes, order]
    z = x.sub(x.mean(axis=1),axis=0).div(x.std(axis=1,ddof=1).replace(0,np.nan),axis=0).clip(-2.5,2.5)

    fig = plt.figure(figsize=(10.6,7.7))
    gs = GridSpec(3,4,figure=fig,height_ratios=[.75,1.2,1.45],
                  width_ratios=[1.25,1.25,1.0,1.0],wspace=.70,hspace=.80)

    # a workflow, top
    ax=fig.add_subplot(gs[0,0:3]); panel(ax,"a",x=-.04); ax.axis("off")
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    boxes=[
        (0.02,.58,.15,.27,"TCGA-OSCC\nRNA + multiomics",BLUE),
        (.23,.58,.15,.27,"Angiogenesis\n20 genes",GREEN),
        (.44,.58,.15,.27,"EMT\n20 genes",PINK),
        (.65,.58,.15,.27,"Dual bridge\nscreen",YELLOW),
        (.84,.58,.14,.27,"GSE30784\nvalidation",ORANGE),
    ]
    for x0,y0,w,h,txt,col in boxes:
        ax.add_patch(Rectangle((x0,y0),w,h,facecolor=col,edgecolor="black",linewidth=.6,alpha=.85))
        ax.text(x0+w/2,y0+h/2,txt,ha="center",va="center",fontsize=6.2,fontweight="bold")
    for i in range(len(boxes)-1):
        x1=boxes[i][0]+boxes[i][2]
        x2=boxes[i+1][0]
        ax.add_patch(FancyArrowPatch((x1,.715),(x2,.715),arrowstyle="-|>",
                                     mutation_scale=8,linewidth=.55,color=DARK))
    ax.text(.02,.23,"Secondary layers:",fontsize=6.1,fontweight="bold")
    ax.text(.18,.23,"CNV     promoter methylation     miRNA     TME sensitivity     clinical QC",
            fontsize=6.1)

    # b compact cohort availability
    ax=fig.add_subplot(gs[0,3]); panel(ax,"b"); clean_ax(ax)
    modalities=["RNA","miRNA","CNV","Methyl.","Clinical"]
    n=[342,314,342,342,342]
    ax.bar(np.arange(5),n,color=[BLUE,PINK,YELLOW,PURPLE,GREEN],edgecolor="black",linewidth=.4)
    ax.set_xticks(np.arange(5),labels=modalities,rotation=45,ha="right")
    ax.set_ylabel("Patients")
    ax.set_ylim(0,370)
    ax.set_title("Matched discovery data",loc="left",fontweight="bold")
    for i,v in enumerate(n): ax.text(i,v+5,str(v),ha="center",fontsize=5.5)

    # c heatmap
    ax=fig.add_subplot(gs[1:,0:2]); panel(ax,"c",x=-.08)
    im=ax.imshow(z.to_numpy(),aspect="auto",cmap="RdBu_r",vmin=-2.5,vmax=2.5,interpolation="nearest",rasterized=True)
    ax.set_yticks(np.arange(len(genes)),labels=genes,fontsize=5.0)
    ax.set_xticks([])
    ax.set_xlabel("TCGA-OSCC patients ordered by Interface score")
    ax.set_title("Angiogenesis and EMT signature expression",loc="left",fontweight="bold")
    # boundary between gene sets
    nang=sum(g in genes for g in ang)
    ax.axhline(nang-.5,color="black",lw=.7)
    cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.015)
    cb.set_label("Gene-wise z score",fontsize=6.0); cb.ax.tick_params(labelsize=5.5)

    # d score scatter
    ax=fig.add_subplot(gs[1,2:4]); panel(ax,"d"); clean_ax(ax)
    rho,p=spearmanr(ss["Angio"],ss["EMT"])
    ax.scatter(ss["Angio"],ss["EMT"],s=10,c=PURPLE,alpha=.45,edgecolors="none",rasterized=True)
    ax.set_xlabel("Angiogenesis score"); ax.set_ylabel("EMT score")
    ax.set_title("Coupled transcriptional programs",loc="left",fontweight="bold")
    ax.text(.03,.96,f"Spearman ρ = {rho:.3f}\nP = {p:.2e}",transform=ax.transAxes,va="top")

    # e ordered program-score tracks
    ax=fig.add_subplot(gs[2,2]); panel(ax,"e"); clean_ax(ax)
    ords=ss.sort_values("Interface")
    xx=np.arange(len(ords))
    ax.plot(xx,ords["Angio"],lw=.7,color=BLUE,label="Angio")
    ax.plot(xx,ords["EMT"],lw=.7,color=PINK,label="EMT")
    ax.plot(xx,ords["Interface"],lw=.9,color=PURPLE,label="Interface")
    ax.set_xticks([]); ax.set_ylabel("Score")
    ax.set_title("Patient score ordering",loc="left",fontweight="bold")
    ax.legend(ncol=1,loc="upper left")

    # f signature audit
    ax=fig.add_subplot(gs[2,3]); panel(ax,"f"); ax.axis("off")
    audit=read(V2/"scoring_audit_summary.csv").iloc[0]
    orient=read(V2/"score_orientation_audit.csv")
    rows=[
        ("Angio genes",int(audit.Angio_genes_defined)),
        ("EMT genes",int(audit.EMT_genes_defined)),
        ("Overlap",int(audit.Signature_overlap_N)),
        ("Jaccard",f"{audit.Signature_Jaccard:.2f}"),
        ("Angio orientation ρ",f"{orient.iloc[0].Spearman_score_vs_mean_zexpr:.3f}"),
        ("EMT orientation ρ",f"{orient.iloc[1].Spearman_score_vs_mean_zexpr:.3f}"),
    ]
    y=.92
    for name,val in rows:
        ax.text(.03,y,name,fontsize=6.0)
        ax.text(.98,y,str(val),ha="right",fontsize=6.0,fontweight="bold")
        ax.plot([.03,.98],[y-.04,y-.04],color=LGREY,lw=.6)
        y-=.14
    ax.set_title("Score construction audit",loc="left",fontweight="bold")

    fig.subplots_adjust(left=.07,right=.98,top=.97,bottom=.06)
    return save(fig,"Figure1_KeyPaperStyle")


# ------------------------------------------------------------------
# FIGURE 2 — architecture adapted from Simkin Fig. 2
# ------------------------------------------------------------------
def figure2():
    b=load_bridge()
    final=merge_evidence()
    ev=evidence_components(final)

    fig=plt.figure(figsize=(10.5,8.0))
    gs=GridSpec(3,4,figure=fig,height_ratios=[1.35,.9,1.1],
                width_ratios=[1.1,1.0,1.0,1.0],wspace=.78,hspace=.88)

    # a dominant heatmap, top
    ax=fig.add_subplot(gs[0,0:4]); panel(ax,"a",x=-.035)
    z=b.dropna(subset=["Angio_rho_plot","EMT_rho_plot"]).copy()
    z=z.sort_values("min_rho_plot",ascending=False).head(70)
    mat=z[["Angio_rho_plot","EMT_rho_plot","min_rho_plot"]].to_numpy()
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=-max(.6,np.nanmax(abs(mat))),vmax=max(.6,np.nanmax(abs(mat))))
    ax.set_yticks(np.arange(len(z)),labels=z["Gene"],fontsize=4.3)
    ax.set_xticks([0,1,2],labels=["ρ Angio","ρ EMT","min ρ"])
    ax.set_title("Top dual-program bridge associations",loc="left",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.012,pad=.01); cb.set_label("Spearman ρ")

    # b Angio vs EMT genome-wide scatter
    ax=fig.add_subplot(gs[1,0]); panel(ax,"b"); clean_ax(ax)
    bridge=(b["Angio_rho_plot"]>=.30)&(b["EMT_rho_plot"]>=.30)
    ax.scatter(b.loc[~bridge,"Angio_rho_plot"],b.loc[~bridge,"EMT_rho_plot"],
               s=3,c=LGREY,alpha=.45,edgecolors="none",rasterized=True)
    ax.scatter(b.loc[bridge,"Angio_rho_plot"],b.loc[bridge,"EMT_rho_plot"],
               s=5,c=PURPLE,alpha=.6,edgecolors="none",rasterized=True)
    ax.axvline(.30,ls="--",lw=.5,color=DARK); ax.axhline(.30,ls="--",lw=.5,color=DARK)
    ax.set_xlabel("ρ Angio"); ax.set_ylabel("ρ EMT")
    ax.set_title("Genome-wide bridge screen",loc="left",fontweight="bold")

    # c evidence-set overlap matrix
    ax=fig.add_subplot(gs[1,1]); panel(ax,"c")
    flags={}
    flags["TME"]=as_bool(final["Dual_TME_robust_FDR05_rho020"]) if "Dual_TME_robust_FDR05_rho020" in final.columns else pd.Series(False,index=final.index)
    flags["Meth"]=as_bool(final["Regulatory_methylation_support"]) if "Regulatory_methylation_support" in final.columns else pd.Series(False,index=final.index)
    mc=best_mirna_rho_col(final)
    flags["miRNA"]=(num(final[mc])<=-.20) if mc else pd.Series(False,index=final.index)
    cc=cnv_rho_col(final)
    flags["CNV"]=(num(final[cc])>0) if cc else pd.Series(False,index=final.index)
    labs=list(flags)
    jac=np.zeros((4,4))
    for i,a in enumerate(labs):
        for j,c in enumerate(labs):
            A=flags[a];B=flags[c]
            jac[i,j]=(A&B).sum()/max(1,(A|B).sum())
    im=ax.imshow(jac,cmap="magma",vmin=0,vmax=1)
    ax.set_xticks(range(4),labs,rotation=45,ha="right"); ax.set_yticks(range(4),labs)
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f"{jac[i,j]:.2f}",ha="center",va="center",fontsize=5.4,
                    color="white" if jac[i,j]>.55 else "black")
    ax.set_title("Evidence-set Jaccard",loc="left",fontweight="bold")

    # d evidence layer count
    ax=fig.add_subplot(gs[1,2]); panel(ax,"d"); clean_ax(ax)
    layer_count=sum(v.astype(int) for v in flags.values())
    cnt=layer_count.value_counts().sort_index()
    ax.bar(cnt.index,cnt.values,color=YELLOW,edgecolor="black",linewidth=.4)
    ax.set_xlabel("Additional evidence layers"); ax.set_ylabel("Genes")
    ax.set_title("Frozen 146 evidence depth",loc="left",fontweight="bold")

    # e bridge strength vs evidence depth
    ax=fig.add_subplot(gs[1,3]); panel(ax,"e"); clean_ax(ax)
    work=ev.copy(); work["Layers"]=layer_count.values
    arrays=[work.loc[work.Layers==k,"Discovery"].dropna().values for k in sorted(work.Layers.unique())]
    pos=list(range(1,len(arrays)+1))
    if arrays:
        bp=ax.boxplot(arrays,positions=pos,widths=.65,patch_artist=True,showfliers=False)
        for patch in bp["boxes"]: patch.set_facecolor(BLUE); patch.set_linewidth(.5)
        for med in bp["medians"]: med.set_color("black"); med.set_linewidth(.8)
        ax.set_xticks(pos,labels=sorted(work.Layers.unique()))
    ax.set_xlabel("Additional layers"); ax.set_ylabel("Discovery min ρ")
    ax.set_title("Bridge strength by evidence depth",loc="left",fontweight="bold")

    # f pathway dot plot spanning bottom left 3 cols
    ax=fig.add_subplot(gs[2,0:3]); panel(ax,"f"); clean_ax(ax)
    if PATHWAY and PATHWAY.exists():
        p=read(PATHWAY)
        term=find_col(p,exact=("Term","Pathway","Description","Name"))
        fdr=find_col(p,exact=("FDR","padj","Adjusted P-value"),contains=("fdr",))
        size=find_col(p,contains=("count",))
        if term and fdr:
            q=num(p[fdr]); tmp=p.assign(_q=q).dropna(subset=["_q"]).sort_values("_q").head(18).copy()
            tmp["_score"]=-np.log10(np.clip(tmp["_q"],1e-300,1))
            if size: tmp["_size"]=num(tmp[size]).fillna(1)
            else: tmp["_size"]=1
            tmp=tmp.iloc[::-1]
            yy=np.arange(len(tmp))
            ax.scatter(tmp["_score"],yy,s=12+tmp["_size"].clip(upper=100)*.7,
                       c=tmp["_score"],cmap="magma",edgecolor="black",linewidth=.25)
            ax.set_yticks(yy,labels=tmp[term].astype(str))
            ax.set_xlabel("-log10(FDR)")
            ax.set_title("Bridge-gene pathway enrichment",loc="left",fontweight="bold")
        else:
            ax.text(.5,.5,"Pathway columns not detected",ha="center")
    else:
        ax.text(.5,.5,"Pathway enrichment table not detected",ha="center")

    # g final primary set compact composition
    ax=fig.add_subplot(gs[2,3]); panel(ax,"g"); clean_ax(ax)
    vals=[2396,467,308,146,116,26]
    labs2=["Bridge","3-layer","TME robust\n3-layer","External","Separate TME\nrobust","Reg. meth."]
    y=np.arange(len(vals))
    ax.barh(y,vals,color=[GREY,YELLOW,BLUE,ORANGE,GREEN,PURPLE],edgecolor="black",linewidth=.35)
    ax.set_xscale("log"); ax.set_yticks(y,labels=labs2); ax.invert_yaxis()
    ax.set_xlabel("Genes (log scale)")
    ax.set_title("Analysis contraction",loc="left",fontweight="bold")

    fig.subplots_adjust(left=.08,right=.98,top=.97,bottom=.07)
    return save(fig,"Figure2_KeyPaperStyle")


# ------------------------------------------------------------------
# FIGURE 3 — architecture adapted from Simkin Fig. 3
# ------------------------------------------------------------------
def figure3():
    scores=load_tcga_scores()
    t=read(TME_SCORES)
    pid=t.columns[0]
    t["Patient"]=t[pid].map(tcga_patient)
    x=t.merge(scores,on="Patient",how="inner")
    tme_names=["CAF","Endothelial","Macrophage","Immune","Hypoxia"]
    cols={}
    for name in tme_names:
        c=find_col(x,exact=(name,),contains=(name.lower(),))
        if c: cols[name]=c

    # correlations
    programs=["Angio","EMT","Interface"]+list(cols)
    mat=pd.DataFrame(index=programs,columns=programs,dtype=float)
    data=pd.DataFrame(index=x.index)
    for p in ["Angio","EMT","Interface"]: data[p]=x[p]
    for name,c in cols.items(): data[name]=num(x[c])
    for a in programs:
        for b in programs:
            # Diagonal of a correlation matrix is exactly 1.
            # Avoid duplicated-column behavior when a == b.
            if a == b:
                mat.loc[a,b] = 1.0
                continue

            z = data[[a,b]].dropna()

            if len(z) >= 20:
                r = spearmanr(
                    z[a].to_numpy(dtype=float),
                    z[b].to_numpy(dtype=float)
                ).statistic
                mat.loc[a,b] = float(r)
            else:
                mat.loc[a,b] = np.nan

    fig=plt.figure(figsize=(10.4,7.5))
    gs=GridSpec(3,4,figure=fig,height_ratios=[1.25,1.0,1.0],wspace=.78,hspace=.90)

    # a correlation network-like plot
    ax=fig.add_subplot(gs[0,0:2]); panel(ax,"a"); ax.axis("off")
    coords={"Interface":(.50,.55),"Angio":(.25,.78),"EMT":(.75,.78),
            "CAF":(.10,.20),"Endothelial":(.30,.15),"Macrophage":(.50,.12),
            "Immune":(.70,.15),"Hypoxia":(.90,.20)}
    for name,(xx,yy) in coords.items():
        col=PURPLE if name=="Interface" else (BLUE if name=="Angio" else (PINK if name=="EMT" else PALE))
        ax.scatter([xx],[yy],s=700 if name=="Interface" else 450,c=col,edgecolor="black",linewidth=.65,zorder=3)
        ax.text(xx,yy,name,ha="center",va="center",fontsize=6.1,fontweight="bold")
    for tme in cols:
        r=mat.loc["Interface",tme]
        lw=.5+2.5*abs(r)
        color=ORANGE if r>=0 else BLUE
        ax.plot([coords["Interface"][0],coords[tme][0]],[coords["Interface"][1],coords[tme][1]],
                lw=lw,color=color,alpha=.75,zorder=1)
        mx=(coords["Interface"][0]+coords[tme][0])/2
        my=(coords["Interface"][1]+coords[tme][1])/2
        ax.text(mx,my,f"{r:.2f}",fontsize=5.0,bbox=dict(fc="white",ec="none",pad=.3))
    ax.plot([coords["Angio"][0],coords["EMT"][0]],[coords["Angio"][1],coords["EMT"][1]],
            lw=2.5,color=PURPLE,alpha=.7)
    ax.text(.50,.84,f"ρ={mat.loc['Angio','EMT']:.2f}",ha="center",fontsize=5.4)
    ax.set_xlim(0,1);ax.set_ylim(0,1)
    ax.set_title("Program–microenvironment association network",loc="left",fontweight="bold")

    # b correlation matrix
    ax=fig.add_subplot(gs[0,2:4]); panel(ax,"b")
    im=ax.imshow(mat.astype(float).to_numpy(),cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(programs)),programs,rotation=45,ha="right")
    ax.set_yticks(range(len(programs)),programs)
    ax.set_title("Pairwise program correlations",loc="left",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.035,pad=.02);cb.set_label("Spearman ρ")

    # c-e violin high vs low Interface for TME programs
    q1=x["Interface"].quantile(.25); q3=x["Interface"].quantile(.75)
    groups={"Low":x["Interface"]<=q1,"High":x["Interface"]>=q3}
    for idx,name in enumerate(list(cols)[:3]):
        ax=fig.add_subplot(gs[1,idx]); panel(ax,chr(ord("c")+idx)); clean_ax(ax)
        arr=[num(x.loc[groups[g],cols[name]]).dropna().values for g in ["Low","High"]]
        violin(ax,arr,[1,2],[BLUE,ORANGE])
        ax.set_xticks([1,2],["Low","High"]); ax.set_ylabel(name+" score")
        ax.set_title(name,loc="left",fontweight="bold")

    # f-g remaining programs
    remaining=list(cols)[3:]
    for j,name in enumerate(remaining):
        ax=fig.add_subplot(gs[1,3] if j==0 else gs[2,0]); panel(ax,chr(ord("f")+j)); clean_ax(ax)
        arr=[num(x.loc[groups[g],cols[name]]).dropna().values for g in ["Low","High"]]
        violin(ax,arr,[1,2],[BLUE,ORANGE])
        ax.set_xticks([1,2],["Low","High"]); ax.set_ylabel(name+" score")
        ax.set_title(name,loc="left",fontweight="bold")

    # h residual scatter large
    final=load_final146()
    ax=fig.add_subplot(gs[2,1:3]); panel(ax,"h"); clean_ax(ax)
    rx=num(final["Residual_Angio_rho"]); ry=num(final["Residual_EMT_rho"])
    robust=as_bool(final["Dual_TME_robust_FDR05_rho020"]) if "Dual_TME_robust_FDR05_rho020" in final.columns else ((rx>=.2)&(ry>=.2))
    ax.scatter(rx[~robust],ry[~robust],s=11,c=LGREY,alpha=.5,edgecolors="none")
    ax.scatter(rx[robust],ry[robust],s=15,c=GREEN,alpha=.75,edgecolor="black",linewidth=.2)
    ax.axvline(.2,ls="--",lw=.5,color=DARK);ax.axhline(.2,ls="--",lw=.5,color=DARK)
    ax.set_xlabel("ρ residualized Angio");ax.set_ylabel("ρ residualized EMT")
    ax.set_title("Dual-program signal after separate TME residualization",loc="left",fontweight="bold")
    ax.text(.03,.96,f"{robust.sum()}/146 retain dual support",transform=ax.transAxes,va="top")

    # i model R2 bars
    ax=fig.add_subplot(gs[2,3]); panel(ax,"i"); clean_ax(ax)
    report=(V2/"audit_report.txt").read_text()
    ma=re.search(r"Angiogenesis model R2:\s*([0-9.]+)",report)
    me=re.search(r"EMT model R2:\s*([0-9.]+)",report)
    vals=[float(ma.group(1)) if ma else np.nan,float(me.group(1)) if me else np.nan]
    ax.bar([0,1],vals,color=[BLUE,PINK],edgecolor="black",linewidth=.4)
    ax.set_xticks([0,1],["Angio","EMT"]);ax.set_ylim(0,1);ax.set_ylabel("R²")
    ax.set_title("Variance associated with TME scores",loc="left",fontweight="bold")

    fig.subplots_adjust(left=.07,right=.98,top=.97,bottom=.07)
    return save(fig,"Figure3_KeyPaperStyle")


# ------------------------------------------------------------------
# FIGURE 4 — architecture adapted from Simkin Fig. 4
# ------------------------------------------------------------------
def figure4():
    final=merge_evidence()
    da,de=discovery_cols(final)
    if da is None or de is None:
        # try bridge table merge
        b=load_bridge()[["Gene","Angio_rho_plot","EMT_rho_plot"]]
        final=final.merge(b,on="Gene",how="left")
        da="Angio_rho_plot"; de="EMT_rho_plot"

    work=final[["Gene",da,de,"Residual_Angio_rho","Residual_EMT_rho"]].copy()
    work["raw_min"]=pd.concat([num(work[da]),num(work[de])],axis=1).min(axis=1)
    work["res_min"]=pd.concat([num(work["Residual_Angio_rho"]),num(work["Residual_EMT_rho"])],axis=1).min(axis=1)
    top=work.nlargest(30,"raw_min").copy()

    fig=plt.figure(figsize=(10.4,7.5))
    gs=GridSpec(3,4,figure=fig,height_ratios=[1.1,1.0,1.1],wspace=.78,hspace=.88)

    # a trajectory plot Angio raw->residual
    ax=fig.add_subplot(gs[0,0:2]); panel(ax,"a"); clean_ax(ax)
    y=np.arange(len(top))
    for yi,(_,r) in zip(y,top.iterrows()):
        ax.plot([0,1],[r[da],r["Residual_Angio_rho"]],color=GREY,lw=.55,alpha=.8)
        ax.scatter([0],[r[da]],s=8,c=BLUE)
        ax.scatter([1],[r["Residual_Angio_rho"]],s=8,c=GREEN)
    ax.set_xticks([0,1],["Raw Angio","TME-residual Angio"])
    ax.set_ylabel("Gene–program ρ")
    ax.set_title("Effect trajectories after TME residualization",loc="left",fontweight="bold")

    # b EMT raw->residual
    ax=fig.add_subplot(gs[0,2:4]); panel(ax,"b"); clean_ax(ax)
    for yi,(_,r) in zip(y,top.iterrows()):
        ax.plot([0,1],[r[de],r["Residual_EMT_rho"]],color=GREY,lw=.55,alpha=.8)
        ax.scatter([0],[r[de]],s=8,c=PINK)
        ax.scatter([1],[r["Residual_EMT_rho"]],s=8,c=GREEN)
    ax.set_xticks([0,1],["Raw EMT","TME-residual EMT"])
    ax.set_ylabel("Gene–program ρ")
    ax.set_title("Effect trajectories after TME residualization",loc="left",fontweight="bold")

    # c raw vs residual Angio
    ax=fig.add_subplot(gs[1,0]); panel(ax,"c"); clean_ax(ax)
    ax.scatter(num(final[da]),num(final["Residual_Angio_rho"]),s=12,c=BLUE,alpha=.55,edgecolors="none")
    ax.axhline(.2,ls="--",lw=.5,color=DARK)
    ax.set_xlabel("Raw Angio ρ");ax.set_ylabel("Residual Angio ρ")
    ax.set_title("Angiogenesis",loc="left",fontweight="bold")

    # d raw vs residual EMT
    ax=fig.add_subplot(gs[1,1]); panel(ax,"d"); clean_ax(ax)
    ax.scatter(num(final[de]),num(final["Residual_EMT_rho"]),s=12,c=PINK,alpha=.55,edgecolors="none")
    ax.axhline(.2,ls="--",lw=.5,color=DARK)
    ax.set_xlabel("Raw EMT ρ");ax.set_ylabel("Residual EMT ρ")
    ax.set_title("EMT",loc="left",fontweight="bold")

    # e robust/nonrobust comparison
    ax=fig.add_subplot(gs[1,2]); panel(ax,"e"); clean_ax(ax)
    robust=as_bool(final["Dual_TME_robust_FDR05_rho020"])
    arrays=[work.loc[~robust,"res_min"].dropna(),work.loc[robust,"res_min"].dropna()]
    violin(ax,arrays,[1,2],[GREY,GREEN])
    ax.set_xticks([1,2],["Other","Robust"]);ax.set_ylabel("Residual min ρ")
    ax.set_title("Residual effect strength",loc="left",fontweight="bold")

    # f counts
    ax=fig.add_subplot(gs[1,3]); panel(ax,"f"); clean_ax(ax)
    vals=[int(robust.sum()),int((~robust).sum())]
    ax.bar([0,1],vals,color=[GREEN,GREY],edgecolor="black",linewidth=.4)
    ax.set_xticks([0,1],["Robust","Other"]);ax.set_ylabel("Genes")
    ax.set_title("Frozen primary 146",loc="left",fontweight="bold")

    # g dominant heatmap bottom
    ax=fig.add_subplot(gs[2,0:4]); panel(ax,"g",x=-.035)
    tmp=final.copy()
    tmp["res_min"]=pd.concat([num(tmp["Residual_Angio_rho"]),num(tmp["Residual_EMT_rho"])],axis=1).min(axis=1)
    tmp=tmp.sort_values("res_min",ascending=False)
    mat=np.column_stack([num(tmp[da]),num(tmp[de]),num(tmp["Residual_Angio_rho"]),num(tmp["Residual_EMT_rho"])])
    vmax=max(.5,np.nanmax(np.abs(mat)))
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax,interpolation="nearest")
    ax.set_xticks(range(4),["Raw Angio","Raw EMT","Residual Angio","Residual EMT"])
    ax.set_yticks(np.arange(len(tmp)),labels=tmp["Gene"],fontsize=3.7)
    ax.set_title("Raw and TME-residual dual-program effects across frozen candidates",loc="left",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.015,pad=.01);cb.set_label("Spearman ρ")

    fig.subplots_adjust(left=.08,right=.98,top=.97,bottom=.07)
    return save(fig,"Figure4_KeyPaperStyle")


# ------------------------------------------------------------------
# FIGURE 5 — architecture adapted from Simkin Fig. 5
# ------------------------------------------------------------------
def figure5():
    final=merge_evidence()
    ev=evidence_components(final)

    fig=plt.figure(figsize=(10.5,7.8))
    gs=GridSpec(3,4,figure=fig,height_ratios=[.95,1.25,1.15],wspace=.78,hspace=.88)

    # a-c OSCC vs normal score box/violin panels
    geo=read(GEO_SCORES)
    gc=None
    for c in geo.columns:
        vals=geo[c].astype(str).str.lower()
        if vals.str.contains("oscc|normal",regex=True).sum()>=20:
            gc=c;break
    def scol(keyword):
        return find_col(geo,contains=(keyword,"score")) or find_col(geo,contains=(keyword,))
    ca=scol("angio");ce=scol("emt");ci=scol("interface")
    for idx,(col,label) in enumerate([(ca,"Angiogenesis"),(ce,"EMT"),(ci,"Interface")]):
        ax=fig.add_subplot(gs[0,idx]);panel(ax,chr(ord("a")+idx));clean_ax(ax)
        if col and gc:
            normal=num(geo.loc[geo[gc].astype(str).str.contains("normal",case=False,na=False),col]).dropna().values
            tumor=num(geo.loc[geo[gc].astype(str).str.contains("oscc|tumor|cancer",case=False,regex=True,na=False),col]).dropna().values
            violin(ax,[normal,tumor],[1,2],[BLUE,ORANGE])
            ax.set_xticks([1,2],["Normal","OSCC"],rotation=25)
            ax.set_ylabel("Score")
        ax.set_title(label,loc="left",fontweight="bold")

    # d validation counts
    ax=fig.add_subplot(gs[0,3]);panel(ax,"d");clean_ax(ax)
    vals=[302,166,146,91]
    labs=["Measured","Dual FDR","Primary\nρ≥0.20","Stringent\nρ≥0.30"]
    ax.bar(np.arange(4),vals,color=[GREY,YELLOW,ORANGE,PURPLE],edgecolor="black",linewidth=.4)
    ax.set_xticks(np.arange(4),labs,rotation=25,ha="right");ax.set_ylabel("Genes")
    ax.set_title("Independent replication",loc="left",fontweight="bold")

    # e discovery vs external large scatter
    ax=fig.add_subplot(gs[1,0:2]);panel(ax,"e");clean_ax(ax)
    da,de=discovery_cols(final);ea,ee=get_ext_cols(final)
    if da and de and ea and ee:
        disc=pd.concat([num(final[da]),num(final[de])],axis=1).min(axis=1)
        ext=pd.concat([num(final[ea]),num(final[ee])],axis=1).min(axis=1)
        z=pd.DataFrame({"Gene":final.Gene,"disc":disc,"ext":ext}).dropna()
        ax.scatter(z.disc,z.ext,s=12,c=GREY,alpha=.45,edgecolors="none")
        z["joint"]=np.minimum(z.disc,z.ext)
        top=z.nlargest(15,"joint")
        ax.scatter(top.disc,top.ext,s=18,c=ORANGE,edgecolor="black",linewidth=.25)
        for _,r in top.iterrows():
            ax.annotate(r.Gene,(r.disc,r.ext),fontsize=5.2,xytext=(2,2),textcoords="offset points")
        rho,p=spearmanr(z.disc,z.ext)
        ax.text(.03,.96,f"ρ={rho:.2f}\nP={p:.1e}",transform=ax.transAxes,va="top")
        ax.set_xlabel("Discovery min dual ρ");ax.set_ylabel("GSE30784 min dual ρ")
    ax.set_title("Discovery-to-validation concordance",loc="left",fontweight="bold")

    # f external effects heatmap
    ax=fig.add_subplot(gs[1:,2:4]);panel(ax,"f",x=-.07)
    ea,ee=get_ext_cols(final)
    matcols=[]
    labs=[]
    if ea: matcols.append(num(final[ea]));labs.append("GEO Angio")
    if ee: matcols.append(num(final[ee]));labs.append("GEO EMT")
    if "Residual_Angio_rho" in final.columns: matcols.append(num(final["Residual_Angio_rho"]));labs.append("Residual Angio")
    if "Residual_EMT_rho" in final.columns: matcols.append(num(final["Residual_EMT_rho"]));labs.append("Residual EMT")
    tmp=final.copy()
    tmp["_external"]=ev["External"].values
    tmp=tmp.sort_values("_external",ascending=False).head(60)
    # reindex series based on tmp index
    arr=[]
    for lab in labs:
        if lab=="GEO Angio": arr.append(num(tmp[ea]).values)
        elif lab=="GEO EMT": arr.append(num(tmp[ee]).values)
        elif lab=="Residual Angio": arr.append(num(tmp["Residual_Angio_rho"]).values)
        elif lab=="Residual EMT": arr.append(num(tmp["Residual_EMT_rho"]).values)
    mat=np.column_stack(arr)
    vmax=max(.5,np.nanmax(np.abs(mat)))
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax,interpolation="nearest")
    ax.set_xticks(range(len(labs)),labs,rotation=45,ha="right")
    ax.set_yticks(np.arange(len(tmp)),labels=tmp["Gene"],fontsize=4.2)
    ax.set_title("Independent and TME-residual effects",loc="left",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.03,pad=.02);cb.set_label("Spearman ρ")

    # g interface density normal vs OSCC
    ax=fig.add_subplot(gs[2,0]);panel(ax,"g");clean_ax(ax)
    if ci and gc:
        normal=num(geo.loc[geo[gc].astype(str).str.contains("normal",case=False,na=False),ci]).dropna().values
        tumor=num(geo.loc[geo[gc].astype(str).str.contains("oscc|tumor|cancer",case=False,regex=True,na=False),ci]).dropna().values
        for arr,col,lab in [(normal,BLUE,"Normal"),(tumor,ORANGE,"OSCC")]:
            if len(arr)>2 and np.std(arr)>0:
                xx=np.linspace(min(np.min(normal),np.min(tumor)),max(np.max(normal),np.max(tumor)),200)
                yy=gaussian_kde(arr)(xx)
                ax.fill_between(xx,0,yy,color=col,alpha=.45,label=lab)
                ax.plot(xx,yy,color=col,lw=.8)
        ax.legend()
    ax.set_xlabel("Interface score");ax.set_ylabel("Density")
    ax.set_title("Interface distribution",loc="left",fontweight="bold")

    # h top external genes
    ax=fig.add_subplot(gs[2,1]);panel(ax,"h");clean_ax(ax)
    z=ev.sort_values("External",ascending=False).head(14).iloc[::-1]
    ax.barh(np.arange(len(z)),z["External"],color=ORANGE,edgecolor="black",linewidth=.3)
    ax.set_yticks(np.arange(len(z)),labels=z["Gene"]);ax.set_xlabel("External min dual ρ")
    ax.set_title("Strongest replicated genes",loc="left",fontweight="bold")

    fig.subplots_adjust(left=.08,right=.98,top=.97,bottom=.07)
    return save(fig,"Figure5_KeyPaperStyle")


# ------------------------------------------------------------------
# FIGURE 6 — architecture closely adapted from Simkin Fig. 6
# ------------------------------------------------------------------
def figure6():
    final=merge_evidence()
    ev=evidence_components(final)
    d=final.merge(ev,on="Gene",how="left",suffixes=("","_EV"))

    fig=plt.figure(figsize=(10.5,8.2))
    gs=GridSpec(4,5,figure=fig,
                width_ratios=[1.15,1.15,.9,.9,1.28],
                height_ratios=[1.15,.82,.85,1.05],
                wspace=.82,hspace=.95)

    # a dominant scatter top-left (like Simkin Fig6a)
    ax=fig.add_subplot(gs[0:2,0:2]);panel(ax,"a");clean_ax(ax)
    ax.scatter(d["External"],d["TME residual"],s=12,c=GREY,alpha=.42,edgecolors="none")
    d["_joint"]=np.minimum(d["External"],d["TME residual"])
    top=d.nlargest(18,"_joint")
    ax.scatter(top["External"],top["TME residual"],s=19,c=ORANGE,edgecolor="black",linewidth=.25)
    for _,r in top.iterrows():
        ax.annotate(r.Gene,(r["External"],r["TME residual"]),fontsize=5.0,xytext=(2,2),textcoords="offset points")
    ax.axvline(.2,ls="--",lw=.5,color=DARK);ax.axhline(.2,ls="--",lw=.5,color=DARK)
    ax.set_xlabel("Independent validation min dual ρ")
    ax.set_ylabel("TME-residual min dual ρ")
    ax.set_title("Externally replicated and TME-robust effects",loc="left",fontweight="bold")

    # b violin top-right
    ax=fig.add_subplot(gs[0,2:4]);panel(ax,"b");clean_ax(ax)
    meth=as_bool(d["Regulatory_methylation_support"]) if "Regulatory_methylation_support" in d.columns else pd.Series(False,index=d.index)
    arrays=[d.loc[~meth,"Consensus"].dropna().values,d.loc[meth,"Consensus"].dropna().values]
    violin(ax,arrays,[1,2],[GREY,PURPLE])
    ax.set_xticks([1,2],["No canonical\npromoter support","Regulatory\nmethylation"])
    ax.set_ylabel("Consensus score")
    ax.set_title("Evidence convergence",loc="left",fontweight="bold")

    # c-d small box/violin panels
    ax=fig.add_subplot(gs[1,2]);panel(ax,"c");clean_ax(ax)
    robust=as_bool(d["Dual_TME_robust_FDR05_rho020"])
    violin(ax,[d.loc[~robust,"External"].dropna(),d.loc[robust,"External"].dropna()],
           [1,2],[GREY,GREEN])
    ax.set_xticks([1,2],["Other","TME\nrobust"]);ax.set_ylabel("External min ρ")
    ax.set_title("External effect",loc="left",fontweight="bold")

    ax=fig.add_subplot(gs[1,3]);panel(ax,"d");clean_ax(ax)
    mc=best_mirna_rho_col(d)
    mir=(num(d[mc])<=-.20) if mc else pd.Series(False,index=d.index)
    violin(ax,[d.loc[~mir,"Consensus"].dropna(),d.loc[mir,"Consensus"].dropna()],
           [1,2],[GREY,PINK])
    ax.set_xticks([1,2],["Other","Inverse\nmiRNA"]);ax.set_ylabel("Consensus")
    ax.set_title("miRNA support",loc="left",fontweight="bold")

    # e regulatory methylation paired dots
    ax=fig.add_subplot(gs[2,0:2]);panel(ax,"e");clean_ax(ax)
    if METH.exists():
        m=read(METH)
        m=m[as_bool(m["Regulatory_methylation_support"])].sort_values("Best_regulatory_strength",ascending=False).head(13).iloc[::-1]
        y=np.arange(len(m))
        ax.scatter(m["Best_CpG_Interface_rho"],y,s=17,c=PURPLE,edgecolor="black",linewidth=.2,label="CpG–Interface")
        ax.scatter(m["Best_Meth_RNA_rho"],y,s=17,c=PINK,edgecolor="black",linewidth=.2,label="CpG–RNA")
        for yi,(_,r) in zip(y,m.iterrows()):
            ax.plot([r["Best_CpG_Interface_rho"],r["Best_Meth_RNA_rho"]],[yi,yi],c=GREY,lw=.55)
        ax.set_yticks(y,labels=m["Gene"]);ax.axvline(0,lw=.5,color=DARK)
        ax.set_xlabel("Spearman ρ");ax.legend(loc="lower left")
    ax.set_title("Canonical promoter-regulatory methylation",loc="left",fontweight="bold")

    # f strongest inverse miRNA
    ax=fig.add_subplot(gs[2,2:4]);panel(ax,"f");clean_ax(ax)
    if mc:
        z=d[["Gene",mc]].copy();z[mc]=num(z[mc]);z=z.dropna().sort_values(mc).head(14).iloc[::-1]
        y=np.arange(len(z))
        ax.hlines(y,0,z[mc],color=GREY,lw=.7)
        ax.scatter(z[mc],y,s=18,c=PINK,edgecolor="black",linewidth=.2)
        ax.set_yticks(y,labels=z.Gene);ax.axvline(-.2,ls="--",lw=.5,color=DARK)
        ax.set_xlabel("Strongest inverse miRNA–RNA ρ")
    ax.set_title("Gene-resolved miRNA regulation",loc="left",fontweight="bold")

    # g CNV effects
    ax=fig.add_subplot(gs[3,0]);panel(ax,"g");clean_ax(ax)
    cc=cnv_rho_col(d)
    if cc:
        z=d[["Gene",cc]].copy();z[cc]=num(z[cc]);z["abs"]=z[cc].abs()
        z=z.nlargest(12,"abs").sort_values(cc)
        y=np.arange(len(z))
        ax.hlines(y,0,z[cc],lw=.7,color=GREY)
        ax.scatter(z[cc],y,s=16,c=[BLUE if v<0 else ORANGE for v in z[cc]],edgecolor="black",linewidth=.2)
        ax.set_yticks(y,labels=z.Gene);ax.axvline(0,lw=.5,color=DARK)
        ax.set_xlabel("CNV–RNA ρ")
    ax.set_title("Copy-number dosage",loc="left",fontweight="bold")

    # h top consensus bars
    ax=fig.add_subplot(gs[3,1]);panel(ax,"h");clean_ax(ax)
    z=d.nlargest(12,"Consensus").sort_values("Consensus")
    ax.barh(np.arange(len(z)),z["Consensus"],color=YELLOW,edgecolor="black",linewidth=.3)
    ax.set_yticks(np.arange(len(z)),labels=z.Gene);ax.set_xlabel("Consensus")
    ax.set_title("Top prioritized",loc="left",fontweight="bold")

    # i TME residual vs methylation
    ax=fig.add_subplot(gs[3,2]);panel(ax,"i");clean_ax(ax)
    ax.scatter(d["TME residual"],d["Methylation"],s=12,c=PURPLE,alpha=.55,edgecolors="none")
    ax.set_xlabel("TME residual");ax.set_ylabel("Reg. methylation")
    ax.set_title("Independent layers",loc="left",fontweight="bold")

    # j external vs miRNA
    ax=fig.add_subplot(gs[3,3]);panel(ax,"j");clean_ax(ax)
    ax.scatter(d["External"],d["miRNA"],s=12,c=PINK,alpha=.55,edgecolors="none")
    ax.set_xlabel("External");ax.set_ylabel("Inverse miRNA")
    ax.set_title("Validation × regulation",loc="left",fontweight="bold")

    # k tall heatmap at right, mimicking Simkin Fig6k
    ax=fig.add_subplot(gs[0:4,4]);panel(ax,"k",x=-.18)
    comps=["Discovery","External","TME residual","CNV","Methylation","miRNA"]
    pctcols=[c+"_pct" for c in comps]
    top=d.sort_values("Consensus",ascending=False).head(35).copy()
    mat=top[pctcols].to_numpy(float)
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=0,vmax=1,interpolation="nearest")
    ax.set_yticks(np.arange(len(top)),labels=top.Gene,fontsize=4.4)
    ax.set_xticks(range(len(comps)),labels=comps,rotation=55,ha="right")
    ax.tick_params(length=0)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_title("Integrated evidence",loc="left",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.04,pad=.025);cb.set_label("Percentile")

    fig.subplots_adjust(left=.07,right=.98,top=.97,bottom=.07)
    return save(fig,"Figure6_KeyPaperStyle")


def write_preflight():
    lines=[
        "Paper 1 key-paper-style figure build",
        "=====================================",
        f"Bridge table: {BRIDGE}",
        f"Pathway table: {PATHWAY}",
        f"TCGA scores: {TCGA_SCORES} | exists={TCGA_SCORES.exists()}",
        f"TME scores: {TME_SCORES} | exists={TME_SCORES.exists()}",
        f"GEO validation: {GEO_VALID} | exists={GEO_VALID.exists()}",
        f"GEO scores: {GEO_SCORES} | exists={GEO_SCORES.exists()}",
        f"Final146 v2: {FINAL146} | exists={FINAL146.exists()}",
        f"Regulatory methylation: {METH} | exists={METH.exists()}",
        f"miRNA gene summary: {MIRNA} | exists={MIRNA.exists()}",
        f"CNV table: {CNV} | exists={CNV.exists()}",
        f"RNA matrix: {RNA} | exists={RNA.exists()}",
        "",
        "Reference visual benchmark:",
        "Simkin et al., Nature Genetics 2026, DOI 10.1038/s41588-026-02723-7",
        "Public figure code: https://github.com/DSimkin/Spatial.HNSCC",
    ]
    (OUT/"detected_inputs.txt").write_text("\n".join(lines),encoding="utf-8")


def main():
    theme()
    write_preflight()
    funcs=[figure1,figure2,figure3,figure4,figure5,figure6]
    rows=[]
    for i,fn in enumerate(funcs,1):
        print("="*72)
        print(f"Generating Figure {i}")
        try:
            png,pdf=fn()
            rows.append({"Figure":i,"Status":"OK","PNG":str(png),"PDF":str(pdf),"Error":""})
            print("OK:",png)
        except Exception as exc:
            warnings.warn(f"Figure {i} failed: {exc}")
            rows.append({"Figure":i,"Status":"FAILED","PNG":"","PDF":"","Error":str(exc)})
            print("FAILED:",exc)
    m=pd.DataFrame(rows)
    m.to_csv(OUT/"figure_manifest.csv",index=False)
    print("\n"+m.to_string(index=False))
    if (m.Status=="FAILED").any():
        raise SystemExit("One or more figures failed. Inspect figure_manifest.csv and detected_inputs.txt.")
    print("\nALL SIX KEY-PAPER-STYLE FIGURES GENERATED")


if __name__=="__main__":
    main()
