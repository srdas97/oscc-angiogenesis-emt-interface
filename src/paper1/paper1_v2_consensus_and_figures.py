#!/usr/bin/env python3
"""
Paper 1 publication-v2: evidence-balanced consensus prioritization + figures.

Uses ONLY the frozen 146-gene primary universe. It DOES NOT create a new
binary candidate set. It produces a descriptive continuous prioritization
score designed to avoid literature-count bias.

Components (equal-weight percentile ranks where available):
- discovery bridge strength
- external dual-program replication strength
- separate TME-residual dual-program strength
- CNV-expression dosage strength
- regulatory methylation strength (publication-v2 refinement)
- strongest coherent inverse miRNA-target effect (NOT miRNA pair count)

Outputs:
  final146_publication_v2_ranking.csv
  prioritization_component_summary.csv
  figures/paper1_publication_v2/Figure1...Figure7 (PNG 600 dpi + PDF)
"""

from __future__ import annotations
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path("/blue/rcstudents/sr.das/oscc_project")
FINAL=ROOT/"results"/"paper1_frozen"/"final_candidates"
V2=ROOT/"results"/"paper1_publication_v2"
STATS=ROOT/"results"/"paper1_frozen"/"statistical_qc"
TABLES=ROOT/"tables"/"paper1_nature"
FIG=ROOT/"figures"/"paper1_publication_v2"
FIG.mkdir(parents=True,exist_ok=True)

F146=FINAL/"paper1_final_candidate_freeze_146.csv"
METH=V2/"methylation_regulatory_gene_summary.csv"
TME=V2/"final146_separate_tme_residualization.csv"
MIRNA=TABLES/"mirna_gene_level_summary.csv"
SCORES=TABLES/"program_scores.csv"


def norm(s):
    return re.sub(r"[^a-z0-9]+","_",str(s).strip().lower()).strip("_")


def find_col(df, exact=(), contains=()):
    mp={norm(c):c for c in df.columns}
    for x in exact:
        if norm(x) in mp:return mp[norm(x)]
    for c in df.columns:
        n=norm(c)
        if contains and all(t in n for t in contains):return c
    return None


def clean_gene(x):
    if pd.isna(x):return np.nan
    return str(x).strip().upper()


def as_bool(s):
    if pd.api.types.is_bool_dtype(s):return s.fillna(False)
    return s.astype(str).str.lower().str.strip().isin(["true","1","yes","y"])


def pct_rank(s):
    x=pd.to_numeric(s,errors="coerce")
    return x.rank(pct=True,method="average")


def style():
    plt.rcParams.update({
        "font.family":"sans-serif",
        "font.size":9.5,
        "axes.titlesize":11,
        "axes.labelsize":10,
        "axes.linewidth":0.8,
        "xtick.labelsize":8.5,
        "ytick.labelsize":8.5,
        "legend.fontsize":8.5,
        "legend.frameon":False,
        "figure.facecolor":"white",
        "axes.facecolor":"white",
        "pdf.fonttype":42,
        "ps.fonttype":42,
        "svg.fonttype":"none",
    })


def save(fig,name):
    fig.savefig(FIG/f"{name}.png",dpi=600,bbox_inches="tight",facecolor="white")
    fig.savefig(FIG/f"{name}.pdf",bbox_inches="tight",facecolor="white")
    plt.close(fig)


def panel(ax,label):
    ax.text(-0.10,1.06,label,transform=ax.transAxes,fontweight="bold",fontsize=12,va="top")


def main():
    style()
    d=pd.read_csv(F146,low_memory=False)
    gc=find_col(d,exact=("Gene",),contains=("gene",))
    d["Gene"]=d[gc].map(clean_gene)

    # Merge separate TME residualization
    if TME.exists():
        t=pd.read_csv(TME,low_memory=False)
        t["Gene"]=t["Gene"].map(clean_gene)
        keep=["Gene"]+[c for c in ["Residual_Angio_rho","Residual_EMT_rho","Residual_min_rho",
                                   "Dual_TME_robust_FDR05_rho020"] if c in t.columns]
        # drop same-name columns first
        for c in keep[1:]:
            if c in d.columns:d=d.drop(columns=c)
        d=d.merge(t[keep].drop_duplicates("Gene"),on="Gene",how="left")

    # Merge regulatory methylation
    if METH.exists():
        m=pd.read_csv(METH,low_memory=False)
        m["Gene"]=m["Gene"].map(clean_gene)
        keep=["Gene"]+[c for c in ["Regulatory_methylation_support","Best_regulatory_strength",
                                   "Best_CpG","Best_CpG_Interface_rho","Best_Meth_RNA_rho",
                                   "Best_Meth_RNA_FDR"] if c in m.columns]
        d=d.merge(m[keep].drop_duplicates("Gene"),on="Gene",how="left")
    else:
        d["Regulatory_methylation_support"]=False
        d["Best_regulatory_strength"]=0.0

    # Merge miRNA gene summary (prefer existing columns if already present)
    if MIRNA.exists():
        m=pd.read_csv(MIRNA,low_memory=False)
        mg=find_col(m,exact=("Gene",),contains=("gene",))
        m["Gene"]=m[mg].map(clean_gene)
        wanted=["Gene"]+[c for c in ["Best_inverse_rho","Best_inverse_FDR","Best_supporting_miRNA",
                                     "Primary_regulatory_pair_count",
                                     "miRNA_gene_support_strong_evidence"] if c in m.columns]
        for c in wanted[1:]:
            if c in d.columns:d=d.drop(columns=c)
        d=d.merge(m[wanted].drop_duplicates("Gene"),on="Gene",how="left")

    # Components
    bridge=find_col(d,exact=("Bridge_score",),contains=("bridge","score"))
    geo_a=find_col(d,exact=("rho_Angio",),contains=("rho","angio"))
    geo_e=find_col(d,exact=("rho_EMT",),contains=("rho","emt"))
    cnv=find_col(d,exact=("CNV_expression_rho","CNV_rho"),contains=("cnv","rho"))
    mir=find_col(d,exact=("Best_inverse_rho",),contains=("inverse","rho"))

    if bridge:
        d["Component_discovery"]=pd.to_numeric(d[bridge],errors="coerce")
    elif "Angio_rho" in d.columns and "EMT_rho" in d.columns:
        d["Component_discovery"]=d[["Angio_rho","EMT_rho"]].apply(pd.to_numeric,errors="coerce").min(axis=1)
    else:
        d["Component_discovery"]=np.nan

    if geo_a and geo_e:
        d["Component_external"]=d[[geo_a,geo_e]].apply(pd.to_numeric,errors="coerce").min(axis=1)
    else:
        d["Component_external"]=np.nan

    d["Component_TME_residual"]=pd.to_numeric(
        d["Residual_min_rho"] if "Residual_min_rho" in d.columns else np.nan,
        errors="coerce"
    )

    if cnv:
        # dosage-like support only; negative CNV-expression correlations should not be rewarded
        d["Component_CNV"]=pd.to_numeric(d[cnv],errors="coerce").clip(lower=0)
    else:
        d["Component_CNV"]=np.nan

    d["Component_regulatory_methylation"]=pd.to_numeric(
        d["Best_regulatory_strength"] if "Best_regulatory_strength" in d.columns else 0,
        errors="coerce"
    ).fillna(0)

    if mir:
        inv=pd.to_numeric(d[mir],errors="coerce")
        d["Component_miRNA"]=(-inv).clip(lower=0)
    else:
        d["Component_miRNA"]=np.nan

    comps=[
        "Component_discovery",
        "Component_external",
        "Component_TME_residual",
        "Component_CNV",
        "Component_regulatory_methylation",
        "Component_miRNA",
    ]
    rankcols=[]
    for c in comps:
        rc=c+"_pct"
        d[rc]=pct_rank(d[c])
        rankcols.append(rc)

    d["Publication_v2_score"]=d[rankcols].mean(axis=1,skipna=True)
    d["Publication_v2_components_available"]=d[rankcols].notna().sum(axis=1)
    d["Publication_v2_rank"]=d["Publication_v2_score"].rank(ascending=False,method="min")
    d=d.sort_values(["Publication_v2_rank","Gene"])
    d.to_csv(V2/"final146_publication_v2_ranking.csv",index=False)

    summary=[]
    for c in comps:
        x=pd.to_numeric(d[c],errors="coerce")
        summary.append({
            "Component":c,
            "N_available":int(x.notna().sum()),
            "Median":x.median(),
            "Q1":x.quantile(.25),
            "Q3":x.quantile(.75),
            "Min":x.min(),
            "Max":x.max(),
        })
    pd.DataFrame(summary).to_csv(V2/"prioritization_component_summary.csv",index=False)

    # FIGURE 1: score audit + coupling
    audit=pd.read_csv(V2/"scoring_audit_summary.csv")
    orient=pd.read_csv(V2/"score_orientation_audit.csv")
    scores=pd.read_csv(SCORES,low_memory=False)
    ca=find_col(scores,exact=("Angio_score","Angiogenesis_score"),contains=("angio",))
    ce=find_col(scores,exact=("EMT_score",),contains=("emt",))
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.6))
    panel(axs[0],"A")
    x=pd.to_numeric(scores[ca],errors="coerce");y=pd.to_numeric(scores[ce],errors="coerce")
    m=x.notna()&y.notna()
    axs[0].scatter(x[m],y[m],s=18,alpha=.55)
    axs[0].set_xlabel("Angiogenesis score");axs[0].set_ylabel("EMT score")
    rho=audit.loc[0,"Angio_EMT_Spearman_rho"]
    axs[0].set_title(f"Coupled Angio–EMT state (rho={rho:.3f})")
    panel(axs[1],"B")
    labels=["Signature overlap\n(Jaccard)"]+orient["Program"].tolist()
    vals=[audit.loc[0,"Signature_Jaccard"]]+orient["Spearman_score_vs_mean_zexpr"].tolist()
    axs[1].bar(np.arange(len(labels)),vals)
    axs[1].set_xticks(np.arange(len(labels)),labels=labels,rotation=20,ha="right")
    axs[1].axhline(0,linewidth=.8)
    axs[1].set_ylabel("Audit metric")
    axs[1].set_title("Score-construction audit")
    fig.tight_layout();save(fig,"Figure1_Angio_EMT_state_and_score_audit")

    # FIGURE 2: discovery vs external effect
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.8))
    panel(axs[0],"A")
    axs[0].scatter(d["Component_discovery"],d["Component_external"],s=22,alpha=.55)
    axs[0].set_xlabel("Discovery bridge strength")
    axs[0].set_ylabel("External min dual rho")
    axs[0].set_title("Discovery-to-GEO effect concordance")
    top=d.head(12)
    for _,r in top.iterrows():
        axs[0].annotate(r["Gene"],(r["Component_discovery"],r["Component_external"]),
                        fontsize=7,xytext=(3,3),textcoords="offset points")
    panel(axs[1],"B")
    z=d.nlargest(20,"Component_external").sort_values("Component_external")
    axs[1].barh(np.arange(len(z)),z["Component_external"])
    axs[1].set_yticks(np.arange(len(z)),labels=z["Gene"])
    axs[1].set_xlabel("GSE30784 min(rho Angio, rho EMT)")
    axs[1].set_title("Strongest independent dual-program effects")
    fig.tight_layout();save(fig,"Figure2_Bridge_discovery_and_external_concordance")

    # FIGURE 3: TME biology, separate residuals
    fig,axs=plt.subplots(1,2,figsize=(11.0,5.0))
    panel(axs[0],"A")
    tscore=pd.read_csv(V2/"tme_scores_v2.csv")
    # correlations TME vs Interface proxy = mean Angio/EMT
    sm=scores.copy()
    pid=find_col(sm,exact=("Patient","patient_id","sample","sample_id"))
    if pid is None: pid=sm.columns[0]
    sm["Patient"]=sm[pid].astype(str).str[:12]
    sm["Interface_proxy"]=(pd.to_numeric(sm[ca],errors="coerce")+pd.to_numeric(sm[ce],errors="coerce"))/2
    tt=tscore.merge(sm[["Patient","Interface_proxy"]],on="Patient",how="inner")
    names=[c for c in tscore.columns if c!="Patient"]
    vals=[]
    from scipy.stats import spearmanr
    for c in names:
        z=tt[[c,"Interface_proxy"]].dropna()
        vals.append(spearmanr(z[c],z["Interface_proxy"]).statistic)
    axs[0].barh(np.arange(len(names)),vals)
    axs[0].set_yticks(np.arange(len(names)),labels=names)
    axs[0].axvline(0,linewidth=.8)
    axs[0].set_xlabel("rho with Interface")
    axs[0].set_title("Microenvironmental composition")
    panel(axs[1],"B")
    z=d.dropna(subset=["Residual_Angio_rho","Residual_EMT_rho"]).copy()
    axs[1].scatter(z["Residual_Angio_rho"],z["Residual_EMT_rho"],s=22,alpha=.55)
    axs[1].axvline(.20,ls="--",lw=.8);axs[1].axhline(.20,ls="--",lw=.8)
    axs[1].set_xlabel("rho with residualized Angiogenesis")
    axs[1].set_ylabel("rho with residualized EMT")
    axs[1].set_title("Separate TME-adjusted dual-program robustness")
    fig.tight_layout();save(fig,"Figure3_TME_context_and_separate_residualization")

    # FIGURE 4: multiomic regulatory evidence (effect sizes, not checkboxes)
    fig,axs=plt.subplots(1,2,figsize=(11.2,6.5))
    panel(axs[0],"A")
    z=d.head(25).copy().iloc[::-1]
    y=np.arange(len(z))
    for c,lab in [
        ("Component_CNV","CNV–RNA"),
        ("Component_regulatory_methylation","Regulatory methylation"),
        ("Component_miRNA","Inverse miRNA"),
    ]:
        axs[0].plot(z[c],y,marker="o",lw=1,label=lab)
    axs[0].set_yticks(y,labels=z["Gene"])
    axs[0].set_xlabel("Evidence effect magnitude")
    axs[0].set_title("Orthogonal regulatory evidence")
    axs[0].legend()
    panel(axs[1],"B")
    methflag=as_bool(d["Regulatory_methylation_support"]) if "Regulatory_methylation_support" in d.columns else pd.Series(False,index=d.index)
    mirflag=as_bool(d["miRNA_gene_support"]) if "miRNA_gene_support" in d.columns else pd.Series(False,index=d.index)
    categories=[
        "Regulatory methylation",
        "miRNA",
        "Both",
    ]
    counts=[int(methflag.sum()),int(mirflag.sum()),int((methflag&mirflag).sum())]
    axs[1].bar(np.arange(3),counts)
    axs[1].set_xticks(np.arange(3),labels=categories,rotation=20,ha="right")
    axs[1].set_ylabel("Genes among frozen 146")
    axs[1].set_title("Gene-resolved regulatory support")
    for i,c in enumerate(counts):axs[1].text(i,c,f"{c}",ha="center",va="bottom")
    fig.tight_layout();save(fig,"Figure4_Regulatory_multiomics")

    # FIGURE 5: final prioritization heatmap-like matrix
    fig,ax=plt.subplots(figsize=(9.5,8.0))
    panel(ax,"A")
    top=d.head(30).copy()
    mat=top[rankcols].to_numpy(float)
    im=ax.imshow(mat,aspect="auto",vmin=0,vmax=1,interpolation="nearest")
    ax.set_yticks(np.arange(len(top)),labels=top["Gene"])
    labs=["Discovery","External","TME residual","CNV","Reg. methyl.","miRNA"]
    ax.set_xticks(np.arange(len(labs)),labels=labs,rotation=35,ha="right")
    ax.set_title("Evidence-balanced prioritization of frozen primary candidates")
    cb=fig.colorbar(im,ax=ax,fraction=.03,pad=.02)
    cb.set_label("Within-component percentile")
    fig.tight_layout();save(fig,"Figure5_Evidence_balanced_prioritization")

    # FIGURE 6: external validation + OSCC vs normal effects
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.8))
    panel(axs[0],"A")
    axs[0].scatter(d["Component_external"],d["Publication_v2_score"],s=22,alpha=.55)
    axs[0].set_xlabel("External min dual rho")
    axs[0].set_ylabel("Publication-v2 consensus score")
    axs[0].set_title("Independent replication anchors prioritization")
    for _,r in d.head(10).iterrows():
        axs[0].annotate(r["Gene"],(r["Component_external"],r["Publication_v2_score"]),
                        fontsize=7,xytext=(3,3),textcoords="offset points")
    panel(axs[1],"B")
    labels=["Angiogenesis","EMT","Interface"]
    effects=[0.756753,0.875449,0.850432]
    axs[1].barh(np.arange(3),effects)
    axs[1].set_yticks(np.arange(3),labels=labels)
    axs[1].set_xlim(0,1)
    axs[1].set_xlabel("Rank-biserial correlation: OSCC vs normal")
    axs[1].set_title("Programs are elevated in OSCC")
    fig.tight_layout();save(fig,"Figure6_Independent_validation")

    # FIGURE 7: ranked top candidates, no literature-count ranking
    fig,axs=plt.subplots(1,2,figsize=(11.5,6.2))
    panel(axs[0],"A")
    z=d.head(20).copy().iloc[::-1]
    axs[0].barh(np.arange(len(z)),z["Publication_v2_score"])
    axs[0].set_yticks(np.arange(len(z)),labels=z["Gene"])
    axs[0].set_xlabel("Evidence-balanced consensus score")
    axs[0].set_title("Top prioritized Angio–EMT interface genes")
    panel(axs[1],"B")
    # show strongest miRNA effect versus regulatory methylation, not counts
    axs[1].scatter(d["Component_regulatory_methylation"],d["Component_miRNA"],s=24,alpha=.55)
    axs[1].set_xlabel("Regulatory methylation strength")
    axs[1].set_ylabel("Strongest inverse miRNA effect")
    axs[1].set_title("Independent regulatory mechanisms")
    for _,r in d.head(12).iterrows():
        axs[1].annotate(r["Gene"],(r["Component_regulatory_methylation"],r["Component_miRNA"]),
                        fontsize=7,xytext=(3,3),textcoords="offset points")
    fig.tight_layout();save(fig,"Figure7_Final_candidate_prioritization")

    # manifest
    files=sorted(FIG.glob("Figure*.png"))
    pd.DataFrame({"PNG":[str(p) for p in files],
                  "PDF":[str(p.with_suffix(".pdf")) for p in files]}).to_csv(
        FIG/"figure_manifest.csv",index=False
    )
    print("Saved ranking:",V2/"final146_publication_v2_ranking.csv")
    print("Figures:",FIG)


if __name__=="__main__":
    main()
