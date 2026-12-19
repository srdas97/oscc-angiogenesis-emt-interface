#!/usr/bin/env python3
"""
Paper 1 — Figure 9: ordered disease-state analysis in full GSE30784 (229 samples)
===============================================================================

Biological question
-------------------
Does the Angiogenesis–EMT Interface show an ordered pattern across:
Normal oral tissue -> Oral dysplasia -> OSCC?

IMPORTANT INTERPRETATION
------------------------
GSE30784 is cross-sectional, not longitudinal. Therefore these panels support
an "ordered disease-state association" or "Normal–Dysplasia–OSCC gradient",
NOT proof of temporal progression in individual patients.

Panels
------
Fig9A  Angiogenesis score across Normal / Dysplasia / OSCC
Fig9B  EMT score across Normal / Dysplasia / OSCC
Fig9C  Interface score across Normal / Dysplasia / OSCC
Fig9D  Pairwise rank-biserial effect-size matrix across disease states
Fig9E  Angiogenesis–EMT coupling separately within each disease state
Fig9F  Frozen 146 candidates: coordinated Normal->Dysplasia and Dysplasia->OSCC shifts

Scientific safeguard
--------------------
The script reconstructs rank-based scores for all 229 samples and compares the
167 OSCC reconstructed scores against the already-frozen
GSE30784_program_scores.csv. It automatically chooses the rank orientation that
best matches the existing OSCC score direction and writes the concordance audit.

Outputs
-------
figures/paper1_individual_panels_v2/Figure9/
  Fig9A_angio_disease_state.*
  Fig9B_emt_disease_state.*
  Fig9C_interface_disease_state.*
  Fig9D_pairwise_effect_matrix.*
  Fig9E_angio_emt_coupling_by_state.*
  Fig9F_frozen146_ordered_shift.*
  GSE30784_full229_program_scores.csv
  Figure9_pairwise_statistics.csv
  Figure9_score_reconstruction_audit.csv
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr, mannwhitneyu

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
V2 = ROOT / "results" / "paper1_publication_v2"
FINAL = ROOT / "results" / "paper1_frozen" / "final_candidates"

EXPR = ROOT / "data_raw" / "geo" / "processed" / "GSE30784_gene_expression.csv"
EXPR_ALT = ROOT / "data_raw" / "geo" / "geo_rna_processed.csv"
META = TABLES / "GSE30784_sample_metadata.csv"
SIG = TABLES / "GSE30784_signature_genes.csv"
OLD_OSCC_SCORES = TABLES / "GSE30784_program_scores.csv"
FINAL146 = FINAL / "paper1_final_candidate_freeze_146.csv"

OUT = ROOT / "figures" / "paper1_individual_panels_v2" / "Figure9"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#88CCEE"
GREEN = "#74C476"
ORANGE = "#FD8D3C"
PINK = "#FC9272"
PURPLE = "#7A5195"
RED = "#D95F59"
GREY = "#BDBDBD"
LGREY = "#EAEAEA"
DARK = "#2F2F2F"

GROUPS = ["Normal", "Dysplasia", "OSCC"]
GROUP_COLORS = {"Normal": BLUE, "Dysplasia": GREEN, "OSCC": ORANGE}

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


def find_col(df, exact=(), contains=()):
    mp = {norm(c): c for c in df.columns}
    for x in exact:
        if norm(x) in mp:
            return mp[norm(x)]
    for c in df.columns:
        n = norm(c)
        if contains and all(t in n for t in contains):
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


def bh(pvals):
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    if not len(pv):
        return out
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


def parse_signature_genes():
    d = read(SIG)
    pc = find_col(d, exact=("Program",), contains=("program",))
    gc = find_col(d, exact=("Genes",), contains=("genes",))
    if pc is None or gc is None:
        raise ValueError("Program/Genes columns not detected in GSE30784_signature_genes.csv")

    out = {}
    for _, r in d.iterrows():
        prog = str(r[pc]).strip()
        raw = str(r[gc])
        genes = [clean_gene(x) for x in re.split(r"[;,| ]+", raw) if str(x).strip()]
        genes = [g for g in genes if g and g != "NAN"]
        if "angio" in prog.lower():
            out["Angiogenesis"] = genes
        elif "emt" in prog.lower():
            out["EMT"] = genes

    if "Angiogenesis" not in out or "EMT" not in out:
        raise ValueError(f"Could not recover both signatures: {out.keys()}")
    return out


def load_expression():
    p = EXPR if EXPR.exists() else EXPR_ALT
    d = read(p)
    gc = gene_col(d) or d.columns[0]
    genes = d[gc].map(clean_gene)
    x = d.drop(columns=[gc]).apply(pd.to_numeric, errors="coerce")
    x.index = genes
    x = x.loc[x.index.notna()].groupby(level=0).median()
    return x


def detect_gsm_col(meta):
    for c in meta.columns:
        vals = meta[c].dropna().astype(str)
        if len(vals) and vals.str.match(r"^GSM\d+$").mean() > .8:
            return c
    for c in meta.columns:
        if "geo_accession" in norm(c) or norm(c) == "gsm":
            return c
    raise ValueError("GSM sample column not detected in metadata.")


def load_metadata():
    d = read(META)
    gsm = detect_gsm_col(d)
    cls = find_col(d, exact=("Class",), contains=("class",))
    if cls is None:
        raise ValueError("Class column not found in metadata.")

    out = pd.DataFrame({
        "GSM": d[gsm].astype(str).str.strip(),
        "Class": d[cls].astype(str).str.strip()
    })
    out = out[out["Class"].isin(GROUPS)].drop_duplicates("GSM")
    return out


def score_rank_mean(expr, genes, ascending):
    genes = [g for g in genes if g in expr.index]
    if not genes:
        raise RuntimeError("No signature genes mapped.")
    # Percentile rank within each sample across all genes.
    # ascending=True: highly expressed genes have high percentile.
    ranks = expr.rank(axis=0, pct=True, ascending=ascending, method="average")
    score = ranks.loc[genes].mean(axis=0)
    return score, genes


def reconstruct_scores():
    expr = load_expression()
    meta = load_metadata()
    sigs = parse_signature_genes()

    common_samples = [s for s in expr.columns if s in set(meta.GSM)]
    expr = expr[common_samples]

    candidates = []
    for ascending in [True, False]:
        a, amap = score_rank_mean(expr, sigs["Angiogenesis"], ascending)
        e, emap = score_rank_mean(expr, sigs["EMT"], ascending)

        cand = pd.DataFrame({
            "GSM": common_samples,
            "Angiogenesis_score": a.reindex(common_samples).values,
            "EMT_score": e.reindex(common_samples).values,
        })
        cand = cand.merge(meta, on="GSM", how="left")

        # Interface raw ordering is average of the two programs.
        raw = (cand["Angiogenesis_score"] + cand["EMT_score"]) / 2
        cand["Interface_score"] = (raw - raw.mean()) / raw.std(ddof=1)

        # Compare against existing OSCC-only file.
        old = read(OLD_OSCC_SCORES)
        merged = cand.merge(old, on="GSM", suffixes=("_new","_old"))

        audit = {"ascending": ascending, "mapped_angio": len(amap), "mapped_emt": len(emap)}
        vals = []
        for prog in ["Angiogenesis_score","EMT_score","Interface_score"]:
            x = merged[f"{prog}_new"]
            y = merged[f"{prog}_old"]
            ok = x.notna() & y.notna()
            if ok.sum() >= 10:
                sp = spearmanr(x[ok], y[ok]).statistic
                pr = pearsonr(x[ok], y[ok]).statistic
            else:
                sp = np.nan
                pr = np.nan
            audit[f"{prog}_spearman"] = sp
            audit[f"{prog}_pearson"] = pr
            vals.append(sp)

        audit["mean_spearman"] = np.nanmean(vals)
        candidates.append((audit, cand))

    audits = pd.DataFrame([x[0] for x in candidates])
    audits.to_csv(OUT / "Figure9_score_reconstruction_audit.csv", index=False)

    # Choose orientation with best positive concordance.
    best_i = audits["mean_spearman"].astype(float).idxmax()
    best = candidates[int(best_i)][1]

    print("\nSCORE RECONSTRUCTION AUDIT")
    print(audits.to_string(index=False))
    print("\nChosen orientation:", audits.loc[best_i, "ascending"])

    best.to_csv(OUT / "GSE30784_full229_program_scores.csv", index=False)
    return best, expr


def rank_biserial(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    r = 2*u/(len(x)*len(y)) - 1
    return r


def pairwise_statistics(scores):
    rows = []
    contrasts = [
        ("Normal","Dysplasia"),
        ("Dysplasia","OSCC"),
        ("Normal","OSCC"),
    ]
    progs = ["Angiogenesis_score","EMT_score","Interface_score"]

    for prog in progs:
        for g1,g2 in contrasts:
            x = scores.loc[scores.Class==g1, prog].dropna().values
            y = scores.loc[scores.Class==g2, prog].dropna().values
            mw = mannwhitneyu(y, x, alternative="two-sided")
            # Positive means second listed disease state > first.
            rb = 2*mw.statistic/(len(y)*len(x)) - 1
            rows.append({
                "Program": prog.replace("_score",""),
                "Contrast": f"{g1} -> {g2}",
                "Group1": g1,
                "Group2": g2,
                "N1": len(x),
                "N2": len(y),
                "Median1": np.median(x),
                "Median2": np.median(y),
                "Median_difference_group2_minus_group1": np.median(y)-np.median(x),
                "Rank_biserial_group2_vs_group1": rb,
                "pvalue": mw.pvalue,
            })

    z = pd.DataFrame(rows)
    z["FDR"] = bh(z["pvalue"].values)
    z.to_csv(OUT / "Figure9_pairwise_statistics.csv", index=False)
    return z


def violin_panel(scores, prog, title, stem):
    arr = [scores.loc[scores.Class==g, prog].dropna().values for g in GROUPS]
    ordinal = scores["Class"].map({"Normal":0,"Dysplasia":1,"OSCC":2})
    ok = ordinal.notna() & scores[prog].notna()
    rho,p = spearmanr(ordinal[ok], scores.loc[ok,prog])

    fig,ax = plt.subplots(figsize=(6.3,5.7))
    clean_ax(ax)

    vp = ax.violinplot(arr, positions=[1,2,3], widths=.78, showextrema=False)
    for body,g in zip(vp["bodies"],GROUPS):
        body.set_facecolor(GROUP_COLORS[g])
        body.set_edgecolor("black")
        body.set_alpha(.72)

    # show all samples with deterministic horizontal spread
    for i,(vals,g) in enumerate(zip(arr,GROUPS),1):
        if len(vals):
            jitter = np.linspace(-.16,.16,len(vals))
            order = np.argsort(vals)
            x = np.full(len(vals), i, dtype=float)
            x[order] += jitter
            ax.scatter(x, vals, s=11, color=GROUP_COLORS[g],
                       alpha=.35, edgecolors="none", zorder=2)
            q1,med,q3 = np.percentile(vals,[25,50,75])
            ax.plot([i,i],[q1,q3],color="black",lw=4,zorder=4)
            ax.scatter([i],[med],s=42,color="white",edgecolor="black",zorder=5)

    ax.set_xticks([1,2,3], labels=[f"{g}\n(n={len(a)})" for g,a in zip(GROUPS,arr)])
    ax.set_ylabel(prog.replace("_"," "))
    ax.set_title(title)
    ax.text(.03,.97,
            f"Ordered-state Spearman ρ = {rho:.3f}\nP = {p:.2e}",
            transform=ax.transAxes, va="top",
            bbox=dict(fc="white",ec="black",boxstyle="round,pad=.3"))
    return save(fig,stem)


def fig9D_effect_matrix(stats):
    prog_order = ["Angiogenesis","EMT","Interface"]
    contrast_order = ["Normal -> Dysplasia","Dysplasia -> OSCC","Normal -> OSCC"]

    mat = np.full((3,3),np.nan)
    fdr = np.full((3,3),np.nan)

    for i,p in enumerate(prog_order):
        for j,c in enumerate(contrast_order):
            q = stats[(stats.Program==p)&(stats.Contrast==c)]
            if len(q):
                mat[i,j] = q.iloc[0]["Rank_biserial_group2_vs_group1"]
                fdr[i,j] = q.iloc[0]["FDR"]

    fig,ax = plt.subplots(figsize=(7.4,5.4))
    vmax = max(.5, np.nanmax(np.abs(mat)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(np.arange(3),labels=prog_order)
    ax.set_xticks(np.arange(3),labels=["Normal →\nDysplasia","Dysplasia →\nOSCC","Normal →\nOSCC"])
    ax.set_title("Effect sizes across ordered oral disease states")

    for i in range(3):
        for j in range(3):
            stars = "***" if fdr[i,j] < .001 else ("**" if fdr[i,j] < .01 else ("*" if fdr[i,j] < .05 else ""))
            ax.text(j,i,f"{mat[i,j]:.2f}{stars}",ha="center",va="center",
                    fontsize=12,fontweight="bold",
                    color="white" if abs(mat[i,j]) > .55*vmax else "black")

    cb=fig.colorbar(im,ax=ax,pad=.02)
    cb.set_label("Rank-biserial effect\n(second state vs first)",fontsize=11)
    return save(fig,"Fig9D_pairwise_effect_matrix")


def fig9E_coupling(scores):
    fig,axes = plt.subplots(1,3,figsize=(13.2,4.7),sharex=False,sharey=False)

    for ax,g in zip(axes,GROUPS):
        clean_ax(ax)
        z=scores.loc[scores.Class==g,["Angiogenesis_score","EMT_score"]].dropna()
        rho,p=spearmanr(z["Angiogenesis_score"],z["EMT_score"])
        ax.scatter(z["Angiogenesis_score"],z["EMT_score"],
                   s=28,color=GROUP_COLORS[g],alpha=.72,
                   edgecolor="black",linewidth=.15)
        if len(z)>2:
            coef=np.polyfit(z["Angiogenesis_score"],z["EMT_score"],1)
            xx=np.linspace(z["Angiogenesis_score"].min(),z["Angiogenesis_score"].max(),100)
            ax.plot(xx,coef[0]*xx+coef[1],color=DARK,lw=1.2)
        ax.set_title(f"{g} (n={len(z)})")
        ax.set_xlabel("Angiogenesis score")
        ax.text(.04,.95,f"ρ = {rho:.2f}\nP = {p:.1e}",
                transform=ax.transAxes,va="top",fontsize=10)
    axes[0].set_ylabel("EMT score")
    fig.suptitle("Angiogenesis–EMT coupling across oral disease states",
                 fontsize=15,fontweight="bold",y=1.02)
    fig.tight_layout()
    return save(fig,"Fig9E_angio_emt_coupling_by_state")


def fig9F_frozen146_shift(expr, scores):
    f=read(FINAL146)
    gc=gene_col(f)
    genes=[clean_gene(x) for x in f[gc]]
    genes=[g for g in genes if g in expr.index]

    meta=scores[["GSM","Class"]].drop_duplicates()
    samples=[s for s in expr.columns if s in set(meta.GSM)]
    x=expr.loc[genes,samples].copy()

    # gene-wise z score across all 229 samples
    z=x.sub(x.mean(axis=1),axis=0).div(
        x.std(axis=1,ddof=1).replace(0,np.nan),axis=0
    )

    group_map=meta.set_index("GSM")["Class"].to_dict()
    med={}
    for g in GROUPS:
        ss=[s for s in samples if group_map.get(s)==g]
        med[g]=z[ss].median(axis=1)

    q=pd.DataFrame({
        "Gene":genes,
        "Normal":med["Normal"].reindex(genes).values,
        "Dysplasia":med["Dysplasia"].reindex(genes).values,
        "OSCC":med["OSCC"].reindex(genes).values,
    }).dropna()

    q["Normal_to_Dysplasia"]=q["Dysplasia"]-q["Normal"]
    q["Dysplasia_to_OSCC"]=q["OSCC"]-q["Dysplasia"]
    q["Monotonic_up"]=(q["Normal_to_Dysplasia"]>0)&(q["Dysplasia_to_OSCC"]>0)
    q["Monotonic_down"]=(q["Normal_to_Dysplasia"]<0)&(q["Dysplasia_to_OSCC"]<0)
    q["joint_up"]=np.minimum(q["Normal_to_Dysplasia"],q["Dysplasia_to_OSCC"])

    q.to_csv(OUT/"Figure9_frozen146_group_median_shifts.csv",index=False)

    fig,ax=plt.subplots(figsize=(6.7,6.2))
    clean_ax(ax)

    neutral=~(q.Monotonic_up|q.Monotonic_down)
    ax.scatter(q.loc[neutral,"Normal_to_Dysplasia"],
               q.loc[neutral,"Dysplasia_to_OSCC"],
               s=35,c=GREY,alpha=.65,edgecolors="none",label="Non-monotonic")
    ax.scatter(q.loc[q.Monotonic_up,"Normal_to_Dysplasia"],
               q.loc[q.Monotonic_up,"Dysplasia_to_OSCC"],
               s=42,c=ORANGE,alpha=.82,edgecolor="black",linewidth=.2,
               label="Higher across both transitions")
    ax.scatter(q.loc[q.Monotonic_down,"Normal_to_Dysplasia"],
               q.loc[q.Monotonic_down,"Dysplasia_to_OSCC"],
               s=42,c=BLUE,alpha=.82,edgecolor="black",linewidth=.2,
               label="Lower across both transitions")

    ax.axvline(0,color=DARK,lw=1)
    ax.axhline(0,color=DARK,lw=1)
    ax.set_xlabel("Median z-score shift: Normal → Dysplasia")
    ax.set_ylabel("Median z-score shift: Dysplasia → OSCC")
    ax.set_title("Frozen primary candidates across ordered disease states")

    top=q[q.Monotonic_up].nlargest(12,"joint_up")
    for _,r in top.iterrows():
        ax.annotate(r.Gene,(r.Normal_to_Dysplasia,r.Dysplasia_to_OSCC),
                    xytext=(4,4),textcoords="offset points",fontsize=9)

    ax.text(.03,.97,
            f"Frozen genes mapped: {len(q)}\n"
            f"Monotonic higher: {int(q.Monotonic_up.sum())}\n"
            f"Monotonic lower: {int(q.Monotonic_down.sum())}",
            transform=ax.transAxes,va="top",
            bbox=dict(fc="white",ec="black",boxstyle="round,pad=.3"))
    ax.legend(loc="lower right",fontsize=9)
    return save(fig,"Fig9F_frozen146_ordered_shift")


def main():
    scores,expr = reconstruct_scores()

    # Strong sanity check: expected class counts.
    counts=scores["Class"].value_counts()
    print("\nCLASS COUNTS")
    print(counts.to_string())
    expected={"OSCC":167,"Normal":45,"Dysplasia":17}
    for g,n in expected.items():
        if int(counts.get(g,0)) != n:
            raise RuntimeError(f"Unexpected {g} count: {counts.get(g,0)} != {n}")

    stats=pairwise_statistics(scores)

    violin_panel(
        scores,"Angiogenesis_score",
        "Angiogenesis program across Normal, Dysplasia and OSCC",
        "Fig9A_angio_disease_state"
    )
    violin_panel(
        scores,"EMT_score",
        "EMT program across Normal, Dysplasia and OSCC",
        "Fig9B_emt_disease_state"
    )
    violin_panel(
        scores,"Interface_score",
        "Angio–EMT Interface across Normal, Dysplasia and OSCC",
        "Fig9C_interface_disease_state"
    )
    fig9D_effect_matrix(stats)
    fig9E_coupling(scores)
    fig9F_frozen146_shift(expr,scores)

    print("\nFIGURE 9 COMPLETE")
    print("Output:",OUT)


if __name__=="__main__":
    main()
