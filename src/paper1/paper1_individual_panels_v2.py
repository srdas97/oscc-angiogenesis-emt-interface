#!/usr/bin/env python3
"""
Paper 1 — Individual scientifically meaningful panels, readable v2
=================================================================

Goals
-----
1. Every panel answers ONE biological question.
2. All text is large enough to read after manuscript assembly.
3. PNG export = 600 dpi; PDF = vector where practical.
4. Panels are saved separately inside Figure1 ... Figure6 folders.
5. Frozen biological sets are NOT modified.
6. Equal-weight integrated scores are labeled as descriptive evidence
   convergence, not predictive or causal rankings.

Output
------
figures/paper1_individual_panels_v2/
  Figure1/
  Figure2/
  Figure3/
  Figure4/
  Figure5/
  Figure6/
  panel_manifest.csv
  panel_questions.csv
"""

from __future__ import annotations

import math
import re
import warnings
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"

OUTROOT = ROOT / "figures" / "paper1_individual_panels_v2"
OUTROOT.mkdir(parents=True, exist_ok=True)
for i in range(1, 7):
    (OUTROOT / f"Figure{i}").mkdir(parents=True, exist_ok=True)

RNA_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"
PROGRAM_SCORES = TABLES / "program_scores.csv"
TME_SCORES = TABLES / "tme_patient_scores.csv"
FINAL146 = V2 / "final146_separate_tme_residualization.csv"
METH = V2 / "methylation_regulatory_gene_summary.csv"
MIRNA = TABLES / "mirna_gene_level_summary.csv"
CNV = TABLES / "cnv_expression_associations.csv"
GEO_VALID = TABLES / "GSE30784_stringent_candidate_validation.csv"
GEO_SCORES = TABLES / "GSE30784_program_scores.csv"
SIGNATURES = V2 / "signature_gene_sets.csv"

# ------------------------------------------------------------------
# Visual style: larger type than prior versions
# ------------------------------------------------------------------
BLUE = "#88CCEE"
ORANGE = "#FD8D3C"
PINK = "#FC9272"
GREEN = "#74C476"
PURPLE = "#7A5195"
YELLOW = "#DDCC77"
RED = "#D95F59"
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
    "svg.fonttype": "none",
})

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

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
        k = norm(x)
        if k in mp:
            return mp[k]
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


def save_panel(fig, figure_no, stem):
    folder = OUTROOT / f"Figure{figure_no}"
    png = folder / f"{stem}.png"
    pdf = folder / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png)
    return png, pdf


def wrap_labels(vals, width=28):
    return ["\n".join(textwrap.wrap(str(x), width=width)) for x in vals]


def bh(pvals):
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    q = ranked * m / np.arange(1, m+1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty(m)
    tmp[order] = q
    out[np.where(valid)[0]] = tmp
    return out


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
    for p in sorted(TABLES.glob("*.csv")):
        try:
            d = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        if find_col(d, contains=("angio","rho")) and find_col(d, contains=("emt","rho")):
            return p
    return None


def locate_pathway_table():
    for p in [
        TABLES / "pathway_enrichment.csv",
        TABLES / "bridge_pathway_enrichment.csv",
        RESULTS / "pathway_enrichment.csv",
    ]:
        if p.exists():
            return p
    hits = list(TABLES.glob("*path*.csv")) + list(TABLES.glob("*enrich*.csv"))
    return hits[0] if hits else None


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


def load_scores():
    d = read(PROGRAM_SCORES)
    pid = find_col(d, exact=("Patient","patient_id","sample","sample_id","bcr_patient_barcode"))
    if pid is None:
        pid = d.columns[0]
    a = find_col(d, exact=("Angio_score","Angiogenesis_score"), contains=("angio",))
    e = find_col(d, exact=("EMT_score",), contains=("emt",))
    i = find_col(d, exact=("Interface_score",), contains=("interface",))
    if a is None or e is None:
        raise ValueError("Could not detect Angio/EMT score columns.")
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
    d = read(SIGNATURES)
    pc = find_col(d, exact=("Program",), contains=("program",))
    gc = gene_col(d)
    ang = d.loc[d[pc].astype(str).str.contains("angio", case=False, na=False), gc].map(clean_gene).tolist()
    emt = d.loc[d[pc].astype(str).str.fullmatch("EMT", case=False, na=False), gc].map(clean_gene).tolist()
    return ang, emt


def load_bridge():
    if BRIDGE_FILE is None:
        raise FileNotFoundError("Genome-wide Angio/EMT table not found.")
    d = read(BRIDGE_FILE)
    gc = gene_col(d) or d.columns[0]
    a = find_col(d, exact=("Angio_rho","rho_Angio"), contains=("angio","rho"))
    e = find_col(d, exact=("EMT_rho","rho_EMT"), contains=("emt","rho"))
    af = find_col(d, exact=("Angio_FDR","FDR_Angio"), contains=("angio","fdr"))
    ef = find_col(d, exact=("EMT_FDR","FDR_EMT"), contains=("emt","fdr"))
    d["Gene"] = d[gc].map(clean_gene)
    d["Angio_rho_plot"] = num(d[a])
    d["EMT_rho_plot"] = num(d[e])
    d["Angio_FDR_plot"] = num(d[af]) if af else np.nan
    d["EMT_FDR_plot"] = num(d[ef]) if ef else np.nan
    d["min_rho"] = d[["Angio_rho_plot","EMT_rho_plot"]].min(axis=1)
    return d


def bridge_mask(d):
    # Use frozen biological rule whenever FDR columns exist.
    if d["Angio_FDR_plot"].notna().any() and d["EMT_FDR_plot"].notna().any():
        return (
            (d["Angio_FDR_plot"] < .05) &
            (d["EMT_FDR_plot"] < .05) &
            (d["Angio_rho_plot"] >= .30) &
            (d["EMT_rho_plot"] >= .30)
        )
    return (d["Angio_rho_plot"] >= .30) & (d["EMT_rho_plot"] >= .30)


def load_final146():
    d = read(FINAL146)
    gc = gene_col(d)
    d["Gene"] = d[gc].map(clean_gene)
    return d


def get_discovery_cols(d):
    a = find_col(d, exact=("Angio_rho","Discovery_Angio_rho"),
                 contains=("angio","rho"), excludes=("residual","geo","gse","external"))
    e = find_col(d, exact=("EMT_rho","Discovery_EMT_rho"),
                 contains=("emt","rho"), excludes=("residual","geo","gse","external"))
    return a, e


def get_external_cols(d):
    a = None
    e = None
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


def best_mirna_rho_col(d):
    for c in d.columns:
        n = norm(c)
        if "inverse" in n and "rho" in n:
            return c
    return None


def best_mirna_name_col(d):
    for c in d.columns:
        n = norm(c)
        if "mirna" in n and any(t in n for t in ["best","supporting"]) and "rho" not in n and "fdr" not in n:
            return c
    return None


def strong_mirna_col(d):
    for c in d.columns:
        n = norm(c)
        if "strong" in n and "mirna" in n:
            return c
    return None


def cnv_rho_col(d):
    for c in d.columns:
        n = norm(c)
        if "cnv" in n and "rho" in n and "interface" not in n:
            return c
    return None


def merge_evidence():
    d = load_final146()

    if GEO_VALID.exists():
        g = read(GEO_VALID)
        gg = gene_col(g)
        if gg:
            g["Gene"] = g[gg].map(clean_gene)
            keep = ["Gene"]
            for c in g.columns:
                n = norm(c)
                if ("rho" in n or "fdr" in n or "dual" in n) and \
                   ("angio" in n or "emt" in n or "interface" in n or "dual" in n):
                    keep.append(c)
            keep = list(dict.fromkeys(keep))
            ren = {c:"GEO_"+c for c in keep[1:] if c in d.columns}
            d = d.merge(g[keep].rename(columns=ren).drop_duplicates("Gene"),
                        on="Gene", how="left")

    if METH.exists():
        m = read(METH)
        m["Gene"] = m["Gene"].map(clean_gene)
        keep = ["Gene"] + [c for c in [
            "Regulatory_methylation_support","Best_regulatory_strength",
            "Best_CpG","Best_CpG_Interface_rho","Best_Meth_RNA_rho",
            "Best_Meth_RNA_FDR"
        ] if c in m.columns]
        for c in keep[1:]:
            if c in d.columns:
                d = d.drop(columns=c)
        d = d.merge(m[keep].drop_duplicates("Gene"), on="Gene", how="left")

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
                    "mirna_gene_support","strong_evidence",
                    "supporting_mirna","best_mirna"
                ]):
                    keep.append(c)
            keep = list(dict.fromkeys(keep))
            for c in keep[1:]:
                if c in d.columns:
                    d = d.drop(columns=c)
            d = d.merge(m[keep].drop_duplicates("Gene"), on="Gene", how="left")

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
                    if "rho" in norm(c) or "fdr" in norm(c):
                        keep.append(c)
            keep = list(dict.fromkeys(keep))
            ren = {c:"CNV_"+c for c in keep[1:] if c in d.columns}
            d = d.merge(cdf[keep].rename(columns=ren).drop_duplicates("Gene"),
                        on="Gene", how="left")
    return d


def evidence_components(d):
    w = pd.DataFrame({"Gene":d["Gene"]})
    da,de = get_discovery_cols(d)
    ea,ee = get_external_cols(d)

    w["Discovery"] = (
        pd.concat([num(d[da]),num(d[de])],axis=1).min(axis=1)
        if da and de else np.nan
    )
    w["External"] = (
        pd.concat([num(d[ea]),num(d[ee])],axis=1).min(axis=1)
        if ea and ee else np.nan
    )
    w["TME residual"] = (
        pd.concat([num(d["Residual_Angio_rho"]),num(d["Residual_EMT_rho"])],axis=1).min(axis=1)
        if "Residual_Angio_rho" in d.columns and "Residual_EMT_rho" in d.columns
        else np.nan
    )

    cc = cnv_rho_col(d)
    w["CNV"] = num(d[cc]).clip(lower=0) if cc else np.nan
    w["Methylation"] = (
        num(d["Best_regulatory_strength"]).fillna(0)
        if "Best_regulatory_strength" in d.columns else 0
    )
    mc = best_mirna_rho_col(d)
    w["miRNA"] = (-num(d[mc])).clip(lower=0) if mc else np.nan

    comps = ["Discovery","External","TME residual","CNV","Methylation","miRNA"]
    for c in comps:
        w[c+"_pct"] = w[c].rank(pct=True, method="average")
    w["Evidence_convergence"] = w[[c+"_pct" for c in comps]].mean(axis=1, skipna=True)
    return w


# ==================================================================
# FIGURE 1: Is Angio–EMT a coherent state?
# ==================================================================

def fig1A_signature_heatmap():
    scores = load_scores()
    rna = load_rna()
    ang,emt = load_signatures()

    common = [p for p in scores.Patient if p in rna.columns]
    ss = scores.set_index("Patient").loc[common].sort_values("Interface")
    genes = [g for g in ang+emt if g in rna.index]

    x = rna.loc[genes, ss.index]
    z = x.sub(x.mean(axis=1),axis=0).div(
        x.std(axis=1,ddof=1).replace(0,np.nan),axis=0
    ).clip(-2.5,2.5)

    fig,ax = plt.subplots(figsize=(10.5,7.4))
    im=ax.imshow(z.to_numpy(),aspect="auto",cmap="RdBu_r",
                 vmin=-2.5,vmax=2.5,interpolation="nearest",rasterized=True)
    ax.set_yticks(np.arange(len(genes)),labels=genes,fontsize=10)
    ax.set_xticks([])
    ax.set_xlabel("TCGA-OSCC tumors ordered by Interface score", fontsize=13)
    n_ang=sum(g in genes for g in ang)
    ax.axhline(n_ang-.5,color="black",lw=1.2)
    ax.text(-.02,.76,"Angiogenesis",transform=ax.transAxes,rotation=90,
            ha="right",va="center",fontsize=12,fontweight="bold",color=BLUE)
    ax.text(-.02,.24,"EMT",transform=ax.transAxes,rotation=90,
            ha="right",va="center",fontsize=12,fontweight="bold",color=PINK)
    ax.set_title("Non-overlapping angiogenesis and EMT signatures vary coordinately across OSCC",
                 pad=12)
    cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.02)
    cb.set_label("Gene-wise z score",fontsize=12)
    cb.ax.tick_params(labelsize=10)
    fig.subplots_adjust(left=.18,right=.95,top=.92,bottom=.10)
    return save_panel(fig,1,"Fig1A_signature_heatmap")


def fig1B_angio_emt_coupling():
    d=load_scores()
    m=d[["Angio","EMT","Interface"]].dropna()
    rho,p=spearmanr(m.Angio,m.EMT)

    fig,ax=plt.subplots(figsize=(6.5,6.0))
    clean_ax(ax)
    sc=ax.scatter(m.Angio,m.EMT,c=m.Interface,cmap="RdBu_r",
                  s=42,alpha=.78,edgecolor="black",linewidth=.15)
    coef=np.polyfit(m.Angio,m.EMT,1)
    xx=np.linspace(m.Angio.min(),m.Angio.max(),100)
    ax.plot(xx,coef[0]*xx+coef[1],color=DARK,lw=1.5)
    ax.set_xlabel("Angiogenesis score")
    ax.set_ylabel("EMT score")
    ax.set_title("Strong patient-level coupling of angiogenesis and EMT")
    cb=fig.colorbar(sc,ax=ax,pad=.02)
    cb.set_label("Interface score",fontsize=12)
    ax.text(.03,.97,f"n = {len(m)}\nSpearman ρ = {rho:.3f}\nP = {p:.2e}",
            transform=ax.transAxes,va="top",
            bbox=dict(fc="white",ec="black",boxstyle="round,pad=.35"))
    return save_panel(fig,1,"Fig1B_angio_emt_coupling")


# ==================================================================
# FIGURE 2: Which genes bridge both programs?
# ==================================================================

def fig2A_bridge_landscape():
    d=load_bridge()
    bridge=bridge_mask(d)

    fig,ax=plt.subplots(figsize=(7.0,6.3))
    clean_ax(ax)
    ax.scatter(d.loc[~bridge,"Angio_rho_plot"],d.loc[~bridge,"EMT_rho_plot"],
               s=8,c=LGREY,alpha=.5,edgecolors="none",rasterized=True)
    ax.scatter(d.loc[bridge,"Angio_rho_plot"],d.loc[bridge,"EMT_rho_plot"],
               s=12,c=PURPLE,alpha=.72,edgecolors="none",rasterized=True)

    ax.axvline(.30,ls="--",lw=1,color=DARK)
    ax.axhline(.30,ls="--",lw=1,color=DARK)
    ax.set_xlabel("Gene association with angiogenesis (Spearman ρ)")
    ax.set_ylabel("Gene association with EMT (Spearman ρ)")
    ax.set_title("Genome-wide dual-program bridge landscape")

    ax.text(.03,.97,f"{int(bridge.sum()):,} genes meet dual-program criteria",
            transform=ax.transAxes,va="top",
            bbox=dict(fc="white",ec="black",boxstyle="round,pad=.3"))

    top=d.loc[bridge].nlargest(12,"min_rho")
    for _,r in top.iterrows():
        ax.annotate(r.Gene,(r.Angio_rho_plot,r.EMT_rho_plot),
                    xytext=(4,4),textcoords="offset points",fontsize=10)
    return save_panel(fig,2,"Fig2A_bridge_landscape")


def fig2B_top_bridge_genes():
    d=load_bridge()
    bridge=bridge_mask(d)
    top=d.loc[bridge].nlargest(22,"min_rho").sort_values("min_rho")
    y=np.arange(len(top))

    fig,ax=plt.subplots(figsize=(7.2,7.5))
    clean_ax(ax)
    for yi,(_,r) in zip(y,top.iterrows()):
        ax.plot([r.Angio_rho_plot,r.EMT_rho_plot],[yi,yi],color=GREY,lw=1.2)
    ax.scatter(top.Angio_rho_plot,y,s=45,c=BLUE,edgecolor="black",linewidth=.3,label="Angiogenesis")
    ax.scatter(top.EMT_rho_plot,y,s=45,c=PINK,edgecolor="black",linewidth=.3,label="EMT")
    ax.set_yticks(y,labels=top.Gene,fontsize=11)
    ax.set_xlabel("Spearman ρ")
    ax.set_title("Strongest genes associated with both angiogenesis and EMT")
    ax.legend(loc="lower right")
    return save_panel(fig,2,"Fig2B_top_bridge_genes")


def fig2C_pathway_enrichment():
    if PATHWAY_FILE is None:
        raise FileNotFoundError("Pathway table not detected.")
    p=read(PATHWAY_FILE)
    term=find_col(p,exact=("Term","Pathway","Description","Name"))
    fdr=find_col(p,exact=("FDR","padj","Adjusted P-value","adjusted_p_value"),contains=("fdr",))
    count=find_col(p,contains=("count",))
    ratio=find_col(p,contains=("gene","ratio"))

    if term is None or fdr is None:
        raise ValueError("Pathway term/FDR columns not detected.")

    q=num(p[fdr])
    z=p.assign(_q=q).dropna(subset=["_q"]).sort_values("_q").head(15).copy()
    z["_score"]=-np.log10(np.clip(z["_q"],1e-300,1))
    z["_count"]=num(z[count]).fillna(1) if count else 1
    if ratio:
        z["_x"]=num(z[ratio])
        xlabel="Gene ratio"
    else:
        z["_x"]=z["_score"]
        xlabel="−log10(FDR)"
    z=z.iloc[::-1]

    fig,ax=plt.subplots(figsize=(8.4,6.6))
    clean_ax(ax)
    y=np.arange(len(z))
    sc=ax.scatter(z["_x"],y,s=40+7*np.sqrt(z["_count"]),
                  c=z["_score"],cmap="magma",edgecolor="black",linewidth=.35)
    ax.set_yticks(y,labels=wrap_labels(z[term],32),fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_title("Biological pathways enriched among bridge genes")
    cb=fig.colorbar(sc,ax=ax,pad=.02)
    cb.set_label("−log10(FDR)",fontsize=12)
    fig.subplots_adjust(left=.35,right=.93,top=.92,bottom=.10)
    return save_panel(fig,2,"Fig2C_pathway_enrichment")


# ==================================================================
# FIGURE 3: How much persists after TME adjustment?
# ==================================================================

def fig3A_tme_program_matrix():
    scores=load_scores()
    t=read(TME_SCORES)
    pid=t.columns[0]
    t["Patient"]=t[pid].map(tcga_patient)
    x=t.merge(scores,on="Patient",how="inner")

    names=["CAF","Endothelial","Macrophage","Immune","Hypoxia"]
    cols={}
    for name in names:
        c=find_col(x,exact=(name,),contains=(name.lower(),))
        if c: cols[name]=c

    programs=["Angio","EMT","Interface"]
    mat=np.full((len(cols),len(programs)),np.nan)
    pmat=np.full_like(mat,np.nan)

    for i,(name,c) in enumerate(cols.items()):
        for j,prog in enumerate(programs):
            z=x[[c,prog]].dropna()
            r=spearmanr(num(z[c]),num(z[prog]))
            mat[i,j]=r.statistic
            pmat[i,j]=r.pvalue

    fig,ax=plt.subplots(figsize=(6.8,5.2))
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_yticks(np.arange(len(cols)),labels=list(cols.keys()),fontsize=11)
    ax.set_xticks(np.arange(3),labels=["Angiogenesis","EMT","Interface"],fontsize=11)
    ax.set_title("Tumor-microenvironment programs track the Angio–EMT state")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            stars="***" if pmat[i,j]<.001 else ("**" if pmat[i,j]<.01 else ("*" if pmat[i,j]<.05 else ""))
            ax.text(j,i,f"{mat[i,j]:.2f}{stars}",ha="center",va="center",
                    color="white" if abs(mat[i,j])>.55 else "black",fontsize=11,fontweight="bold")
    cb=fig.colorbar(im,ax=ax,pad=.02)
    cb.set_label("Spearman ρ",fontsize=12)
    return save_panel(fig,3,"Fig3A_tme_program_matrix")


def fig3B_residual_dual_support():
    d=load_final146()
    rx=num(d["Residual_Angio_rho"]); ry=num(d["Residual_EMT_rho"])
    robust=as_bool(d["Dual_TME_robust_FDR05_rho020"]) if "Dual_TME_robust_FDR05_rho020" in d.columns else ((rx>=.20)&(ry>=.20))

    fig,ax=plt.subplots(figsize=(6.5,6.0))
    clean_ax(ax)
    ax.scatter(rx[~robust],ry[~robust],s=34,c=LGREY,alpha=.85,edgecolors="none")
    ax.scatter(rx[robust],ry[robust],s=42,c=GREEN,alpha=.88,edgecolor="black",linewidth=.25)
    ax.axvline(.20,ls="--",lw=1,color=DARK)
    ax.axhline(.20,ls="--",lw=1,color=DARK)
    ax.set_xlabel("Association with residualized angiogenesis (ρ)")
    ax.set_ylabel("Association with residualized EMT (ρ)")
    ax.set_title("Most externally replicated candidates retain dual signal after TME adjustment")
    ax.text(.03,.97,f"{int(robust.sum())}/146 retain dual residual support",
            transform=ax.transAxes,va="top",
            bbox=dict(fc="white",ec="black",boxstyle="round,pad=.3"))
    top=d.assign(resmin=pd.concat([rx,ry],axis=1).min(axis=1)).nlargest(10,"resmin")
    for _,r in top.iterrows():
        ax.annotate(r.Gene,(r.Residual_Angio_rho,r.Residual_EMT_rho),
                    xytext=(4,4),textcoords="offset points",fontsize=10)
    return save_panel(fig,3,"Fig3B_residual_dual_support")


def fig3C_raw_vs_residual_dumbbell():
    d=load_final146().copy()
    da,de=get_discovery_cols(d)
    if da is None or de is None:
        b=load_bridge()[["Gene","Angio_rho_plot","EMT_rho_plot"]]
        d=d.merge(b,on="Gene",how="left")
        da,de="Angio_rho_plot","EMT_rho_plot"

    d["raw_min"]=pd.concat([num(d[da]),num(d[de])],axis=1).min(axis=1)
    d["res_min"]=pd.concat([num(d["Residual_Angio_rho"]),num(d["Residual_EMT_rho"])],axis=1).min(axis=1)
    d["attenuation"]=d["raw_min"]-d["res_min"]

    # show genes with strongest residual signal, not arbitrary counts
    z=d.nlargest(20,"res_min").sort_values("res_min")
    y=np.arange(len(z))

    fig,ax=plt.subplots(figsize=(7.4,7.2))
    clean_ax(ax)
    for yi,(_,r) in zip(y,z.iterrows()):
        ax.plot([r.raw_min,r.res_min],[yi,yi],color=GREY,lw=1.5)
    ax.scatter(z.raw_min,y,s=48,c=PURPLE,edgecolor="black",linewidth=.3,label="Raw min dual ρ")
    ax.scatter(z.res_min,y,s=48,c=GREEN,edgecolor="black",linewidth=.3,label="TME-residual min dual ρ")
    ax.axvline(.20,ls="--",lw=1,color=DARK)
    ax.set_yticks(y,labels=z.Gene,fontsize=11)
    ax.set_xlabel("Minimum dual-program association")
    ax.set_title("Raw-to-residual effect retention for the strongest TME-robust genes")
    ax.legend(loc="lower right")
    return save_panel(fig,3,"Fig3C_raw_vs_residual_dumbbell")


# ==================================================================
# FIGURE 4: Which candidates have regulatory multiomic support?
# ==================================================================

def fig4A_regulatory_methylation():
    m=read(METH)
    m=m[as_bool(m["Regulatory_methylation_support"])].sort_values("Best_regulatory_strength",ascending=False)
    y=np.arange(len(m))

    fig,ax=plt.subplots(figsize=(8.2,8.2))
    clean_ax(ax)
    for yi,(_,r) in zip(y,m.iterrows()):
        ax.plot([r["Best_CpG_Interface_rho"],r["Best_Meth_RNA_rho"]],[yi,yi],color=GREY,lw=1.3)
    ax.scatter(m["Best_CpG_Interface_rho"],y,s=50,c=PURPLE,edgecolor="black",linewidth=.3,label="Promoter CpG ↔ Interface")
    ax.scatter(m["Best_Meth_RNA_rho"],y,s=50,c=PINK,edgecolor="black",linewidth=.3,label="Promoter CpG ↔ gene RNA")
    ax.axvline(-.20,ls="--",lw=1,color=DARK)
    ax.set_yticks(y,labels=m.Gene,fontsize=11)
    ax.set_xlabel("Spearman ρ")
    ax.set_title("Canonical promoter methylation supports gene-level regulation")
    ax.legend(loc="lower left")
    return save_panel(fig,4,"Fig4A_regulatory_methylation")


def fig4B_inverse_mirna_support():
    d=merge_evidence()
    mc=best_mirna_rho_col(d)
    nc=best_mirna_name_col(d)
    sc=strong_mirna_col(d)

    if mc is None:
        raise ValueError("Inverse miRNA effect column not detected.")

    z=d[["Gene",mc]+([nc] if nc else [])+([sc] if sc else [])].copy()
    z[mc]=num(z[mc])
    z=z.dropna(subset=[mc]).sort_values(mc).head(20).iloc[::-1]
    y=np.arange(len(z))

    fig,ax=plt.subplots(figsize=(8.0,7.2))
    clean_ax(ax)
    ax.hlines(y,0,z[mc],color=GREY,lw=1.2)
    colors=[]
    for _,r in z.iterrows():
        strong=bool(r[sc]) if sc and pd.notna(r[sc]) else False
        colors.append(PURPLE if strong else PINK)
    ax.scatter(z[mc],y,s=52,c=colors,edgecolor="black",linewidth=.3)
    ax.axvline(-.20,ls="--",lw=1,color=DARK)

    labels=[]
    for _,r in z.iterrows():
        label=r.Gene
        if nc and pd.notna(r[nc]) and str(r[nc]).strip():
            label=f"{r.Gene}  |  {r[nc]}"
        labels.append(label)
    ax.set_yticks(y,labels=labels,fontsize=10)
    ax.set_xlabel("Strongest inverse miRNA–RNA Spearman ρ")
    ax.set_title("Inverse miRNA–target relationships support post-transcriptional regulation")
    ax.text(.02,.02,"Purple = strong experimental miRTarBase evidence",
            transform=ax.transAxes,fontsize=10)
    fig.subplots_adjust(left=.32,right=.96,top=.92,bottom=.10)
    return save_panel(fig,4,"Fig4B_inverse_mirna_support")


def fig4C_cnv_rna_support():
    d=merge_evidence()
    cc=cnv_rho_col(d)
    if cc is None:
        raise ValueError("CNV–RNA rho column not detected.")
    z=d[["Gene",cc]].copy()
    z[cc]=num(z[cc])
    z=z.dropna().sort_values(cc,ascending=False).head(20).iloc[::-1]
    y=np.arange(len(z))

    fig,ax=plt.subplots(figsize=(7.0,7.0))
    clean_ax(ax)
    ax.hlines(y,0,z[cc],color=GREY,lw=1.2)
    ax.scatter(z[cc],y,s=50,c=ORANGE,edgecolor="black",linewidth=.3)
    ax.axvline(0,lw=1,color=DARK)
    ax.set_yticks(y,labels=z.Gene,fontsize=11)
    ax.set_xlabel("CNV–RNA Spearman ρ")
    ax.set_title("Copy-number dosage is associated with candidate-gene expression")
    return save_panel(fig,4,"Fig4C_cnv_rna_support")


def fig4D_regulatory_overlap_matrix():
    d=merge_evidence()
    mc=best_mirna_rho_col(d); cc=cnv_rho_col(d)

    tmp=pd.DataFrame({"Gene":d.Gene})
    tmp["CNV"]=num(d[cc]).clip(lower=0) if cc else np.nan
    tmp["Methylation"]=num(d["Best_regulatory_strength"]).fillna(0) if "Best_regulatory_strength" in d.columns else 0
    tmp["miRNA"]=(-num(d[mc])).clip(lower=0) if mc else np.nan

    # choose candidates with strongest aggregate regulatory evidence
    for c in ["CNV","Methylation","miRNA"]:
        tmp[c+"_pct"]=tmp[c].rank(pct=True)
    tmp["regulatory_mean"]=tmp[[c+"_pct" for c in ["CNV","Methylation","miRNA"]]].mean(axis=1,skipna=True)
    z=tmp.nlargest(25,"regulatory_mean")

    mat=z[["CNV_pct","Methylation_pct","miRNA_pct"]].to_numpy()
    fig,ax=plt.subplots(figsize=(6.4,7.4))
    im=ax.imshow(mat,aspect="auto",cmap="magma",vmin=0,vmax=1)
    ax.set_yticks(np.arange(len(z)),labels=z.Gene,fontsize=10)
    ax.set_xticks(np.arange(3),labels=["CNV→RNA","Promoter\nmethylation","Inverse\nmiRNA"],fontsize=11)
    ax.set_title("Convergence of independent regulatory evidence")
    cb=fig.colorbar(im,ax=ax,pad=.02)
    cb.set_label("Within-layer percentile",fontsize=12)
    return save_panel(fig,4,"Fig4D_regulatory_overlap_matrix")


# ==================================================================
# FIGURE 5: Does the signal reproduce independently?
# ==================================================================

def fig5A_discovery_vs_external():
    d=merge_evidence()
    da,de=get_discovery_cols(d); ea,ee=get_external_cols(d)
    if da is None or de is None:
        b=load_bridge()[["Gene","Angio_rho_plot","EMT_rho_plot"]]
        d=d.merge(b,on="Gene",how="left")
        da,de="Angio_rho_plot","EMT_rho_plot"
    if ea is None or ee is None:
        raise ValueError("External effect columns not detected.")

    disc=pd.concat([num(d[da]),num(d[de])],axis=1).min(axis=1)
    ext=pd.concat([num(d[ea]),num(d[ee])],axis=1).min(axis=1)
    z=pd.DataFrame({"Gene":d.Gene,"Discovery":disc,"External":ext}).dropna()
    rho,p=spearmanr(z.Discovery,z.External)

    fig,ax=plt.subplots(figsize=(6.5,6.0))
    clean_ax(ax)
    ax.scatter(z.Discovery,z.External,s=38,c=GREY,alpha=.72,edgecolors="none")
    z["joint"]=np.minimum(z.Discovery,z.External)
    top=z.nlargest(12,"joint")
    ax.scatter(top.Discovery,top.External,s=52,c=ORANGE,edgecolor="black",linewidth=.3)
    for _,r in top.iterrows():
        ax.annotate(r.Gene,(r.Discovery,r.External),xytext=(4,4),
                    textcoords="offset points",fontsize=10)
    ax.axhline(.20,ls="--",lw=1,color=DARK)
    ax.set_xlabel("Discovery min(ρAngio, ρEMT)")
    ax.set_ylabel("GSE30784 min(ρAngio, ρEMT)")
    ax.set_title("Dual-program effect sizes reproduce in an independent OSCC cohort")
    ax.text(.03,.97,f"Spearman ρ = {rho:.2f}\nP = {p:.2e}",
            transform=ax.transAxes,va="top",
            bbox=dict(fc="white",ec="black",boxstyle="round,pad=.3"))
    return save_panel(fig,5,"Fig5A_discovery_vs_external")


def detect_geo_group_col(d):
    for c in d.columns:
        vals=d[c].astype(str).str.lower()
        if vals.str.contains("oscc|normal|dysplasia",regex=True).sum()>=20:
            return c
    return None


def fig5B_geo_program_distributions():
    d=read(GEO_SCORES)
    gc=detect_geo_group_col(d)
    if gc is None:
        raise ValueError("Could not detect Normal/Dysplasia/OSCC grouping column.")

    def score_col(keyword):
        return find_col(d,contains=(keyword,"score")) or find_col(d,contains=(keyword,))

    cols=[(score_col("angio"),"Angiogenesis"),(score_col("emt"),"EMT"),(score_col("interface"),"Interface")]
    cols=[x for x in cols if x[0] is not None]
    groups=["Normal","Dysplasia","OSCC"]
    colors=[BLUE,GREEN,ORANGE]

    rows=[]
    for col,label in cols:
        for _,r in d[[gc,col]].dropna().iterrows():
            s=str(r[gc]).lower()
            grp="Normal" if "normal" in s else ("Dysplasia" if "dysplasia" in s else ("OSCC" if ("oscc" in s or "tumor" in s or "cancer" in s) else None))
            if grp:
                rows.append({"Program":label,"Group":grp,"Value":float(r[col])})
    z=pd.DataFrame(rows)
    if z.empty:
        raise RuntimeError("No GSE30784 score rows recognized.")

    fig,axes=plt.subplots(1,len(cols),figsize=(4.2*len(cols),5.5),sharey=False)
    if len(cols)==1:
        axes=[axes]

    for ax,(col,label) in zip(axes,cols):
        clean_ax(ax)
        arr=[]; pos=[]
        for i,g in enumerate(groups,1):
            vals=z[(z.Program==label)&(z.Group==g)].Value.dropna().values
            arr.append(vals);pos.append(i)
        vp=ax.violinplot(arr,positions=pos,widths=.75,showmeans=False,showmedians=False,showextrema=False)
        for body,color in zip(vp["bodies"],colors):
            body.set_facecolor(color);body.set_edgecolor("black");body.set_alpha(.75)
        for vals,p0 in zip(arr,pos):
            if len(vals):
                q1,med,q3=np.percentile(vals,[25,50,75])
                ax.plot([p0,p0],[q1,q3],color="black",lw=4,solid_capstyle="butt")
                ax.scatter([p0],[med],s=35,color="white",edgecolor="black",zorder=4)
        ax.set_xticks(pos,labels=[f"{g}\n(n={len(a)})" for g,a in zip(groups,arr)],fontsize=10)
        ax.set_ylabel("Score")
        ax.set_title(label)
    fig.suptitle("Angiogenesis, EMT and Interface scores are elevated in independent OSCC",fontsize=15,fontweight="bold",y=.98)
    fig.tight_layout(rect=[0,0,1,.94])
    # Save as one standalone validation-distribution panel
    return save_panel(fig,5,"Fig5B_geo_program_distributions")


def fig5C_external_effect_heatmap():
    d=merge_evidence()
    da,de=get_discovery_cols(d); ea,ee=get_external_cols(d)
    if da is None or de is None:
        b=load_bridge()[["Gene","Angio_rho_plot","EMT_rho_plot"]]
        d=d.merge(b,on="Gene",how="left")
        da,de="Angio_rho_plot","EMT_rho_plot"
    if ea is None or ee is None:
        raise ValueError("External effect columns not detected.")

    d=d.copy()
    d["ext_min"]=pd.concat([num(d[ea]),num(d[ee])],axis=1).min(axis=1)
    z=d.nlargest(25,"ext_min")
    mat=np.column_stack([num(z[da]),num(z[de]),num(z[ea]),num(z[ee])])
    vmax=max(.5,np.nanmax(np.abs(mat)))

    fig,ax=plt.subplots(figsize=(6.8,7.2))
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax)
    ax.set_yticks(np.arange(len(z)),labels=z.Gene,fontsize=10)
    ax.set_xticks(np.arange(4),labels=["Discovery\nAngio","Discovery\nEMT","GSE30784\nAngio","GSE30784\nEMT"],fontsize=10)
    ax.set_title("Top replicated genes preserve dual-program direction and effect")
    cb=fig.colorbar(im,ax=ax,pad=.02)
    cb.set_label("Spearman ρ",fontsize=12)
    return save_panel(fig,5,"Fig5C_external_effect_heatmap")


# ==================================================================
# FIGURE 6: Which genes show the strongest evidence convergence?
# ==================================================================

def fig6A_integrated_evidence_heatmap():
    d=merge_evidence()
    ev=evidence_components(d)
    z=d.merge(ev,on="Gene",how="left",suffixes=("","_EV"))
    comps=["Discovery","External","TME residual","CNV","Methylation","miRNA"]
    pct=[c+"_pct" for c in comps]
    top=z.nlargest(25,"Evidence_convergence")
    mat=top[pct].to_numpy(float)

    fig,ax=plt.subplots(figsize=(7.2,8.0))
    im=ax.imshow(mat,aspect="auto",cmap="RdBu_r",vmin=0,vmax=1)
    ax.set_yticks(np.arange(len(top)),labels=top.Gene,fontsize=10)
    ax.set_xticks(np.arange(len(comps)),labels=["Discovery","External","TME\nresidual","CNV","Promoter\nmethylation","miRNA"],fontsize=10)
    ax.set_title("Evidence convergence across independent biological layers")
    cb=fig.colorbar(im,ax=ax,pad=.02)
    cb.set_label("Within-layer percentile",fontsize=12)
    ax.text(0,-2.0,"Descriptive equal-weight evidence summary; not a predictive or causal score.",
            fontsize=10,ha="left")
    return save_panel(fig,6,"Fig6A_integrated_evidence_heatmap")


def fig6B_validation_vs_tme_scatter():
    d=merge_evidence()
    ev=evidence_components(d)
    z=d.merge(ev,on="Gene",how="left",suffixes=("","_EV"))

    meth=z["Methylation"].fillna(0)
    mir=z["miRNA"].fillna(0)
    size=35+220*(mir/mir.max()) if mir.max()>0 else np.repeat(40,len(z))

    fig,ax=plt.subplots(figsize=(6.6,6.0))
    clean_ax(ax)
    sc=ax.scatter(z["External"],z["TME residual"],c=meth,s=size,
                  cmap="magma",alpha=.78,edgecolor="black",linewidth=.25)
    ax.axvline(.20,ls="--",lw=1,color=DARK)
    ax.axhline(.20,ls="--",lw=1,color=DARK)
    for _,r in z.nlargest(12,"Evidence_convergence").iterrows():
        ax.annotate(r.Gene,(r["External"],r["TME residual"]),
                    xytext=(4,4),textcoords="offset points",fontsize=10)
    ax.set_xlabel("Independent validation min dual ρ")
    ax.set_ylabel("TME-residual min dual ρ")
    ax.set_title("Externally replicated, TME-robust candidates with regulatory support")
    cb=fig.colorbar(sc,ax=ax,pad=.02)
    cb.set_label("Promoter-regulatory methylation strength",fontsize=11)
    ax.text(.03,.03,"Point size ∝ strongest inverse miRNA effect",
            transform=ax.transAxes,fontsize=10)
    return save_panel(fig,6,"Fig6B_validation_vs_tme_scatter")


def fig6C_top_evidence_convergence():
    d=merge_evidence()
    ev=evidence_components(d)
    top=ev.nlargest(20,"Evidence_convergence").sort_values("Evidence_convergence")
    y=np.arange(len(top))

    fig,ax=plt.subplots(figsize=(7.0,7.0))
    clean_ax(ax)
    ax.barh(y,top["Evidence_convergence"],color=YELLOW,edgecolor="black",linewidth=.4)
    ax.set_yticks(y,labels=top.Gene,fontsize=11)
    ax.set_xlabel("Descriptive evidence-convergence score")
    ax.set_xlim(0,1)
    ax.set_title("Top candidates by convergence across independent evidence layers")
    ax.text(.02,.02,"Equal-weight mean of within-layer percentiles; descriptive only.",
            transform=ax.transAxes,fontsize=10)
    return save_panel(fig,6,"Fig6C_top_evidence_convergence")


# ------------------------------------------------------------------
# Manifest / run
# ------------------------------------------------------------------

QUESTIONS = [
    ("Figure1","A","Do non-overlapping angiogenesis and EMT signatures vary coordinately across OSCC tumors?"),
    ("Figure1","B","Are angiogenesis and EMT scores strongly coupled across individual TCGA-OSCC tumors?"),
    ("Figure2","A","Which genes satisfy the dual angiogenesis–EMT bridge definition genome-wide?"),
    ("Figure2","B","Which genes show the strongest simultaneous association with both programs?"),
    ("Figure2","C","Which biological pathways are enriched among dual-program bridge genes?"),
    ("Figure3","A","Which TME programs are associated with angiogenesis, EMT and the composite Interface?"),
    ("Figure3","B","Which externally replicated candidates retain dual association after separate TME residualization?"),
    ("Figure3","C","How much of each strong candidate's dual-program effect persists after TME adjustment?"),
    ("Figure4","A","Which candidates show canonical promoter methylation–expression regulation?"),
    ("Figure4","B","Which candidates show coherent inverse miRNA–target regulation, and which have strong experimental support?"),
    ("Figure4","C","Which candidates show CNV–RNA dosage association?"),
    ("Figure4","D","Which candidates show convergence across independent regulatory mechanisms?"),
    ("Figure5","A","Do dual-program effect sizes reproduce in independent GSE30784 OSCC?"),
    ("Figure5","B","Are angiogenesis, EMT and Interface scores elevated in OSCC versus normal/dysplasia in GSE30784?"),
    ("Figure5","C","Which genes preserve dual-program direction and magnitude from discovery to validation?"),
    ("Figure6","A","Which candidates show broad convergence across discovery, external validation, TME robustness and regulatory layers?"),
    ("Figure6","B","Which candidates combine external replication, TME robustness and regulatory support?"),
    ("Figure6","C","Which candidates have the strongest descriptive cross-layer evidence convergence?"),
]

TASKS = [
    ("Figure1","A",fig1A_signature_heatmap),
    ("Figure1","B",fig1B_angio_emt_coupling),
    ("Figure2","A",fig2A_bridge_landscape),
    ("Figure2","B",fig2B_top_bridge_genes),
    ("Figure2","C",fig2C_pathway_enrichment),
    ("Figure3","A",fig3A_tme_program_matrix),
    ("Figure3","B",fig3B_residual_dual_support),
    ("Figure3","C",fig3C_raw_vs_residual_dumbbell),
    ("Figure4","A",fig4A_regulatory_methylation),
    ("Figure4","B",fig4B_inverse_mirna_support),
    ("Figure4","C",fig4C_cnv_rna_support),
    ("Figure4","D",fig4D_regulatory_overlap_matrix),
    ("Figure5","A",fig5A_discovery_vs_external),
    ("Figure5","B",fig5B_geo_program_distributions),
    ("Figure5","C",fig5C_external_effect_heatmap),
    ("Figure6","A",fig6A_integrated_evidence_heatmap),
    ("Figure6","B",fig6B_validation_vs_tme_scatter),
    ("Figure6","C",fig6C_top_evidence_convergence),
]


def main():
    pd.DataFrame(QUESTIONS,columns=["Figure","Panel","Scientific_question"]).to_csv(
        OUTROOT/"panel_questions.csv",index=False
    )

    rows=[]
    print("="*80)
    print("PAPER 1 — READABLE, SCIENTIFICALLY MEANINGFUL INDIVIDUAL PANELS V2")
    print("="*80)

    for fig_no,panel_no,fn in TASKS:
        print("-"*80)
        print(fig_no,panel_no,fn.__name__)
        try:
            png,pdf=fn()
            rows.append({"Figure":fig_no,"Panel":panel_no,"Status":"OK",
                         "PNG":str(png),"PDF":str(pdf),"Error":""})
        except Exception as exc:
            warnings.warn(f"{fig_no}{panel_no} failed: {exc}")
            print("FAILED:",exc)
            rows.append({"Figure":fig_no,"Panel":panel_no,"Status":"FAILED",
                         "PNG":"","PDF":"","Error":str(exc)})

    pd.DataFrame(rows).to_csv(OUTROOT/"panel_manifest.csv",index=False)
    print()
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print("Manifest:",OUTROOT/"panel_manifest.csv")
    print("Questions:",OUTROOT/"panel_questions.csv")


if __name__=="__main__":
    main()
