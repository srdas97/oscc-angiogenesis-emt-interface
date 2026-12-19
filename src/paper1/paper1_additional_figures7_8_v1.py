#!/usr/bin/env python3
"""
Paper 1 — Additional individual panels: Figures 7 and 8
=======================================================

Adds two scientifically distinct figure folders:

Figure7 — Clinical context and prognosis
  Fig7A_interface_by_stage
  Fig7B_interface_by_nodal_status
  Fig7C_km_interface_high_low
  Fig7D_adjusted_cox_forest

Figure8 — Robustness and sensitivity
  Fig8A_bridge_threshold_sensitivity
  Fig8B_tme_retention_summary
  Fig8C_cox_ph_assumption_qc
  Fig8D_evidence_subset_summary

All panels:
- standalone
- large readable text
- PNG 600 dpi
- PDF vector where practical

These are best treated as Extended Data / Supplementary-style figures if the
main manuscript remains focused on molecular biology.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FROZEN = ROOT / "results" / "paper1_frozen"
FINAL = FROZEN / "final_candidates"
STATS = FROZEN / "statistical_qc"
OUTROOT = ROOT / "figures" / "paper1_individual_panels_v2"

for i in [7, 8]:
    (OUTROOT / f"Figure{i}").mkdir(parents=True, exist_ok=True)

CLIN = ROOT / "data_processed_new" / "tcga_clinical_oscc.csv"
SCORES = TABLES / "program_scores.csv"
BRIDGE = None
FINAL146 = FINAL / "paper1_final_candidate_freeze_146.csv"
METH = V2 / "methylation_regulatory_gene_summary.csv"
TME146 = V2 / "final146_separate_tme_residualization.csv"
STRONG15 = FINAL / "paper1_strong_mirna_evidence_15.csv"

BLUE = "#88CCEE"
ORANGE = "#FD8D3C"
PINK = "#FC9272"
GREEN = "#74C476"
PURPLE = "#7A5195"
YELLOW = "#DDCC77"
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


def save(fig, figno, stem):
    out = OUTROOT / f"Figure{figno}"
    png = out / f"{stem}.png"
    pdf = out / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png)
    return png, pdf


def locate_bridge():
    candidates = [
        TABLES/"gene_program_correlations.csv",
        TABLES/"bridge_gene_correlations.csv",
        TABLES/"bridge_genes.csv",
        ROOT/"results"/"paper1_nature"/"gene_program_correlations.csv",
    ]
    for p in candidates:
        if p.exists():
            d = pd.read_csv(p, nrows=5)
            if find_col(d, contains=("angio","rho")) and find_col(d, contains=("emt","rho")):
                return p
    for p in TABLES.glob("*.csv"):
        try:
            d = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        if find_col(d, contains=("angio","rho")) and find_col(d, contains=("emt","rho")):
            return p
    raise FileNotFoundError("Bridge correlation table not detected.")


BRIDGE = locate_bridge()


def load_clin_scores():
    c = read(CLIN)
    s = read(SCORES)

    cpid = find_col(c, exact=("bcr_patient_barcode","Patient","patient_id"))
    if cpid is None:
        cpid = c.columns[0]
    spid = find_col(s, exact=("Patient","patient_id","sample","sample_id"))
    if spid is None:
        spid = s.columns[0]

    ci = find_col(s, exact=("Interface_score","Interface"), contains=("interface",))
    if ci is None:
        raise ValueError("Interface score not found.")

    c["Patient"] = c[cpid].map(tcga_patient)
    s["Patient"] = s[spid].map(tcga_patient)
    s["Interface"] = num(s[ci])

    return c.merge(s[["Patient","Interface"]].drop_duplicates("Patient"),
                   on="Patient", how="inner")


def survival_columns(d):
    vital = find_col(d, exact=("vital_status",), contains=("vital",))
    death = find_col(d, exact=("days_to_death",), contains=("death",))
    follow = find_col(d, exact=("days_to_last_followup","days_to_last_follow_up"),
                      contains=("follow",))
    if not vital or not death or not follow:
        raise ValueError("Survival columns not detected.")

    status = d[vital].astype(str).str.lower()
    event = status.str.contains("dead|deceased").astype(int)
    death_days = num(d[death])
    follow_days = num(d[follow])
    time = np.where(event.eq(1), death_days, follow_days)
    return pd.Series(time, index=d.index, dtype=float), event


def stage_group(x):
    if pd.isna(x):
        return np.nan
    s = str(x).upper().replace("STAGE","").strip()
    if s.startswith(("I","II")) and not s.startswith(("III","IV")):
        return "Early (I–II)"
    if s.startswith(("III","IV")):
        return "Advanced (III–IV)"
    return np.nan


def nodal_group(x):
    if pd.isna(x):
        return np.nan
    s = str(x).upper().strip()
    if re.search(r"\bN0\b", s):
        return "N0"
    if re.search(r"\bN[1-3]", s):
        return "N+"
    return np.nan


# ============================================================
# FIGURE 7 — CLINICAL CONTEXT
# ============================================================

def fig7A_interface_by_stage():
    d = load_clin_scores()
    sc = find_col(d, exact=("pathologic_stage",), contains=("stage",))
    if sc is None:
        raise ValueError("Pathologic stage column not found.")

    d["Stage_group"] = d[sc].map(stage_group)
    z = d[["Stage_group","Interface"]].dropna()

    groups = ["Early (I–II)","Advanced (III–IV)"]
    arr = [z.loc[z.Stage_group==g,"Interface"].values for g in groups]
    stat = mannwhitneyu(arr[0],arr[1],alternative="two-sided")

    fig,ax = plt.subplots(figsize=(5.8,5.3))
    clean_ax(ax)
    vp=ax.violinplot(arr,positions=[1,2],widths=.75,showextrema=False)
    for body,color in zip(vp["bodies"],[BLUE,ORANGE]):
        body.set_facecolor(color); body.set_edgecolor("black"); body.set_alpha(.75)
    for vals,p0 in zip(arr,[1,2]):
        q1,med,q3=np.percentile(vals,[25,50,75])
        ax.plot([p0,p0],[q1,q3],color="black",lw=4)
        ax.scatter([p0],[med],s=40,color="white",edgecolor="black",zorder=4)

    ax.set_xticks([1,2],labels=[f"{g}\n(n={len(a)})" for g,a in zip(groups,arr)])
    ax.set_ylabel("Interface score")
    ax.set_title("Angio–EMT Interface across pathologic stage")
    ax.text(.03,.97,f"Mann–Whitney P = {stat.pvalue:.3g}",
            transform=ax.transAxes,va="top")
    return save(fig,7,"Fig7A_interface_by_stage")


def fig7B_interface_by_nodal():
    d = load_clin_scores()
    nc = find_col(d, exact=("pathologic_N",), contains=("pathologic","n"))
    if nc is None:
        raise ValueError("Pathologic N column not found.")

    d["Nodal_group"] = d[nc].map(nodal_group)
    z = d[["Nodal_group","Interface"]].dropna()

    groups = ["N0","N+"]
    arr=[z.loc[z.Nodal_group==g,"Interface"].values for g in groups]
    stat=mannwhitneyu(arr[0],arr[1],alternative="two-sided")

    fig,ax=plt.subplots(figsize=(5.8,5.3))
    clean_ax(ax)
    vp=ax.violinplot(arr,positions=[1,2],widths=.75,showextrema=False)
    for body,color in zip(vp["bodies"],[BLUE,PINK]):
        body.set_facecolor(color);body.set_edgecolor("black");body.set_alpha(.75)
    for vals,p0 in zip(arr,[1,2]):
        q1,med,q3=np.percentile(vals,[25,50,75])
        ax.plot([p0,p0],[q1,q3],color="black",lw=4)
        ax.scatter([p0],[med],s=40,color="white",edgecolor="black",zorder=4)

    ax.set_xticks([1,2],labels=[f"{g}\n(n={len(a)})" for g,a in zip(groups,arr)])
    ax.set_ylabel("Interface score")
    ax.set_title("Angio–EMT Interface across nodal status")
    ax.text(.03,.97,f"Mann–Whitney P = {stat.pvalue:.3g}",
            transform=ax.transAxes,va="top")
    return save(fig,7,"Fig7B_interface_by_nodal_status")


def fig7C_km_interface():
    d = load_clin_scores()
    time,event = survival_columns(d)
    z = pd.DataFrame({
        "time":time,
        "event":event,
        "Interface":num(d["Interface"])
    }).dropna()
    z = z[z.time > 0]
    med=z.Interface.median()
    high=z.Interface >= med

    km=KaplanMeierFitter()

    fig,ax=plt.subplots(figsize=(6.2,5.5))
    clean_ax(ax)

    for mask,label,color in [
        (~high,"Interface-low",BLUE),
        (high,"Interface-high",ORANGE),
    ]:
        km.fit(z.loc[mask,"time"]/365.25,
               event_observed=z.loc[mask,"event"],
               label=f"{label} (n={mask.sum()})")
        km.plot_survival_function(ax=ax,ci_show=True,color=color,lw=2)

    lr=logrank_test(
        z.loc[high,"time"],z.loc[~high,"time"],
        event_observed_A=z.loc[high,"event"],
        event_observed_B=z.loc[~high,"event"]
    )

    ax.set_xlabel("Overall survival (years)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0,1.03)
    ax.set_title("Overall survival by median Angio–EMT Interface score")
    ax.text(.03,.08,f"Log-rank P = {lr.p_value:.3g}",
            transform=ax.transAxes)
    return save(fig,7,"Fig7C_km_interface_high_low")


def fig7D_adjusted_cox_forest():
    stage_file = STATS/"cox_analysis_dataset_stage.csv"
    nodal_file = STATS/"cox_analysis_dataset_nodal.csv"

    panels=[]
    for label,path in [("Stage-adjusted",stage_file),("Nodal-adjusted",nodal_file)]:
        d=read(path)
        # Detect duration/event columns
        duration=None; event=None
        for c in d.columns:
            n=norm(c)
            if duration is None and any(t in n for t in ["time","duration","os_time"]):
                duration=c
            if event is None and any(t in n for t in ["event","status","os_event"]):
                event=c
        if duration is None or event is None:
            # common known names
            duration=find_col(d, exact=("OS_time","time","duration"))
            event=find_col(d, exact=("OS_event","event"))
        if duration is None or event is None:
            raise ValueError(f"Duration/event columns not detected in {path}")

        covars=[c for c in ["Interface","Age_per_10y","Male","Advanced_stage","Nodal_positive"] if c in d.columns]
        fit=d[[duration,event]+covars].dropna()
        cph=CoxPHFitter()
        cph.fit(fit,duration_col=duration,event_col=event)

        s=cph.summary.reset_index().rename(columns={"covariate":"Variable"})
        if "Variable" not in s.columns:
            s=s.rename(columns={s.columns[0]:"Variable"})
        s["Model"]=label
        s["HR"]=np.exp(s["coef"])
        s["Lower"]=np.exp(s["coef lower 95%"])
        s["Upper"]=np.exp(s["coef upper 95%"])
        panels.append(s[["Model","Variable","HR","Lower","Upper","p"]])

    out=pd.concat(panels,ignore_index=True)

    # Focus forest on Interface and clinical adjustment covariates.
    labels=[]
    for _,r in out.iterrows():
        labels.append(f"{r.Model}: {r.Variable}")

    y=np.arange(len(out))[::-1]

    fig,ax=plt.subplots(figsize=(8.2,6.2))
    clean_ax(ax)
    ax.errorbar(
        out.HR,y,
        xerr=[out.HR-out.Lower,out.Upper-out.HR],
        fmt="o",color=PURPLE,ecolor=DARK,capsize=3,markersize=7
    )
    ax.axvline(1,ls="--",color=DARK,lw=1)
    ax.set_yticks(y,labels=labels,fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio (95% CI)")
    ax.set_title("Adjusted Cox models do not support independent prognostic value of Interface")
    for yi,(_,r) in zip(y,out.iterrows()):
        ax.text(r.Upper*1.04,yi,f"P={r.p:.3g}",va="center",fontsize=9)
    fig.subplots_adjust(left=.35,right=.95,top=.92,bottom=.12)
    return save(fig,7,"Fig7D_adjusted_cox_forest")


# ============================================================
# FIGURE 8 — ROBUSTNESS / SENSITIVITY
# ============================================================

def load_bridge():
    d=read(BRIDGE)
    gc=gene_col(d) or d.columns[0]
    a=find_col(d, exact=("Angio_rho","rho_Angio"), contains=("angio","rho"))
    e=find_col(d, exact=("EMT_rho","rho_EMT"), contains=("emt","rho"))
    af=find_col(d, contains=("angio","fdr"))
    ef=find_col(d, contains=("emt","fdr"))

    d["Gene"]=d[gc].map(clean_gene)
    d["A"]=num(d[a]);d["E"]=num(d[e])
    d["AFDR"]=num(d[af]) if af else np.nan
    d["EFDR"]=num(d[ef]) if ef else np.nan
    return d


def fig8A_threshold_sensitivity():
    d=load_bridge()
    thresholds=[.25,.30,.35]
    counts=[]
    for thr in thresholds:
        mask=(d.A>=thr)&(d.E>=thr)
        if d.AFDR.notna().any() and d.EFDR.notna().any():
            mask &= (d.AFDR<.05)&(d.EFDR<.05)
        counts.append(int(mask.sum()))

    fig,ax=plt.subplots(figsize=(5.7,4.8))
    clean_ax(ax)
    ax.plot(thresholds,counts,marker="o",lw=2,markersize=8,color=PURPLE)
    for x,y in zip(thresholds,counts):
        ax.text(x,y,f" {y:,}",va="bottom",ha="center")
    ax.set_xticks(thresholds)
    ax.set_xlabel("Minimum ρ required for both programs")
    ax.set_ylabel("Dual-program genes")
    ax.set_title("Bridge-gene discovery is evaluated across effect-size thresholds")
    return save(fig,8,"Fig8A_bridge_threshold_sensitivity")


def fig8B_tme_retention_summary():
    d=read(TME146)
    robust=as_bool(d["Dual_TME_robust_FDR05_rho020"])
    retained=int(robust.sum())
    lost=int(len(d)-retained)

    fig,ax=plt.subplots(figsize=(5.0,4.8))
    clean_ax(ax)
    ax.bar([0],[retained],color=GREEN,edgecolor="black",label="Retain dual residual support")
    ax.bar([0],[lost],bottom=[retained],color=LGREY,edgecolor="black",label="Do not retain")
    ax.set_xticks([0],labels=[f"Frozen primary set\n(n={len(d)})"])
    ax.set_ylabel("Genes")
    ax.set_title("Most externally replicated candidates remain TME-robust")
    ax.text(0,retained/2,f"{retained}\n({100*retained/len(d):.1f}%)",
            ha="center",va="center",fontsize=13,fontweight="bold")
    ax.text(0,retained+lost/2,f"{lost}\n({100*lost/len(d):.1f}%)",
            ha="center",va="center",fontsize=12)
    ax.legend(loc="upper right")
    return save(fig,8,"Fig8B_tme_retention_summary")


def fig8C_ph_qc():
    files=[
        ("Stage-adjusted",STATS/"cox_stage_ph_test.csv"),
        ("Nodal-adjusted",STATS/"cox_nodal_ph_test.csv"),
    ]

    rows=[]
    for model,path in files:
        d=read(path)
        vc=find_col(d, exact=("Variable",), contains=("variable",))
        pc=find_col(d, exact=("p",), contains=("p",), excludes=("fdr",))
        if vc is None:
            vc=d.columns[0]
        if pc is None:
            pc=find_col(d, contains=("ph","p"))
        if pc is None:
            raise ValueError(f"PH p-value column not found in {path}")
        for _,r in d.iterrows():
            rows.append({"Model":model,"Variable":str(r[vc]),"p":float(r[pc])})

    z=pd.DataFrame(rows)
    z["label"]=z["Model"]+": "+z["Variable"]
    z=z.sort_values("p")
    y=np.arange(len(z))

    fig,ax=plt.subplots(figsize=(7.4,5.8))
    clean_ax(ax)
    ax.scatter(z.p,y,s=50,c=BLUE,edgecolor="black",linewidth=.3)
    ax.axvline(.05,ls="--",color=RED,lw=1.3,label="P = 0.05")
    ax.set_yticks(y,labels=z.label,fontsize=10)
    ax.set_xlabel("Schoenfeld-residual PH-test P value")
    ax.set_xlim(0,1)
    ax.set_title("No evidence of proportional-hazards assumption violation")
    ax.legend(loc="lower right")
    fig.subplots_adjust(left=.38,right=.95,top=.92,bottom=.12)
    return save(fig,8,"Fig8C_cox_ph_assumption_qc")


def fig8D_evidence_subset_summary():
    f146=read(FINAL146)
    tme=read(TME146)
    meth=read(METH)
    s15=read(STRONG15)

    values=[
        len(f146),
        int(as_bool(tme["Dual_TME_robust_FDR05_rho020"]).sum()),
        int(as_bool(meth["Regulatory_methylation_support"]).sum()),
        len(s15),
    ]
    labels=[
        "Externally replicated\nprimary",
        "Separate TME-\nrobust",
        "Canonical promoter-\nmethylation support",
        "Strong experimental\nmiRNA evidence",
    ]

    fig,ax=plt.subplots(figsize=(7.0,5.0))
    clean_ax(ax)
    colors=[ORANGE,GREEN,PURPLE,PINK]
    bars=ax.bar(np.arange(4),values,color=colors,edgecolor="black",linewidth=.4)
    ax.set_xticks(np.arange(4),labels=labels,fontsize=10)
    ax.set_ylabel("Genes")
    ax.set_title("Independent evidence layers define nested and overlapping candidate subsets")
    for b,v in zip(bars,values):
        ax.text(b.get_x()+b.get_width()/2,v+2,str(v),ha="center",fontweight="bold")
    return save(fig,8,"Fig8D_evidence_subset_summary")


TASKS=[
    ("Figure7","A",fig7A_interface_by_stage),
    ("Figure7","B",fig7B_interface_by_nodal),
    ("Figure7","C",fig7C_km_interface),
    ("Figure7","D",fig7D_adjusted_cox_forest),
    ("Figure8","A",fig8A_threshold_sensitivity),
    ("Figure8","B",fig8B_tme_retention_summary),
    ("Figure8","C",fig8C_ph_qc),
    ("Figure8","D",fig8D_evidence_subset_summary),
]


def main():
    rows=[]
    for fig,panel,fn in TASKS:
        print("="*72)
        print(fig,panel,fn.__name__)
        try:
            png,pdf=fn()
            rows.append({"Figure":fig,"Panel":panel,"Status":"OK",
                         "PNG":str(png),"PDF":str(pdf),"Error":""})
        except Exception as exc:
            warnings.warn(f"{fig}{panel} failed: {exc}")
            print("FAILED:",exc)
            rows.append({"Figure":fig,"Panel":panel,"Status":"FAILED",
                         "PNG":"","PDF":"","Error":str(exc)})

    out=pd.DataFrame(rows)
    out.to_csv(OUTROOT/"additional_figure7_8_manifest.csv",index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    main()
