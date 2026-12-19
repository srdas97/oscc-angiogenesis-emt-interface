#!/usr/bin/env python3
"""
Paper 1 publication-v2: regulatory methylation refinement.

Goal:
Replace broad "CpG annotated to gene" support with regulatory evidence:
  promoter/regulatory CpG
  + CpG–Interface association already significant
  + CpG–gene expression association in matched TCGA patients
  + canonical promoter-repression coherence when possible

NON-DESTRUCTIVE:
Writes to results/paper1_publication_v2/ only.
Does not alter frozen candidate sets.

Outputs:
  methylation_candidate_promoter_pairs.csv
  methylation_cpg_gene_expression_tests.csv
  methylation_regulatory_gene_summary.csv
  methylation_regulatory_report.txt
"""

from __future__ import annotations
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
FINAL = ROOT / "results" / "paper1_frozen" / "final_candidates"
OUT = ROOT / "results" / "paper1_publication_v2"
OUT.mkdir(parents=True, exist_ok=True)

RNA_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"
METH_FILE = ROOT / "data_raw" / "methylation" / "methylation.csv"
ANNOT_FILE = ROOT / "data_raw" / "annotation" / "450k_annotation.csv"
FINAL146 = FINAL / "paper1_final_candidate_freeze_146.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("paper1_v2_methylation")


def norm(s):
    return re.sub(r"[^a-z0-9]+","_",str(s).strip().lower()).strip("_")


def clean_gene(x):
    if pd.isna(x): return np.nan
    s=str(x).strip().upper()
    s=re.sub(r"\.\d+$","",s)
    return s if s else np.nan


def tcga_patient(x):
    if pd.isna(x): return np.nan
    s=str(x).strip().upper()
    m=re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})",s)
    return m.group(1) if m else s[:12]


def bh(pvals):
    p=np.asarray(pvals,float)
    out=np.full(len(p),np.nan)
    valid=np.isfinite(p)
    if not valid.any(): return out
    pv=p[valid]
    order=np.argsort(pv)
    ranked=pv[order]
    m=len(ranked)
    q=ranked*m/np.arange(1,m+1)
    q=np.minimum.accumulate(q[::-1])[::-1]
    q=np.clip(q,0,1)
    tmp=np.empty(m); tmp[order]=q
    out[np.where(valid)[0]]=tmp
    return out


def find_col(df, exact=(), contains=()):
    mp={norm(c):c for c in df.columns}
    for x in exact:
        if norm(x) in mp: return mp[norm(x)]
    for c in df.columns:
        n=norm(c)
        if contains and all(t in n for t in contains): return c
    return None


def read_any(path):
    # Annotation sometimes comes tab-delimited despite csv extension
    for sep in [",","\t"]:
        try:
            d=pd.read_csv(path,sep=sep,low_memory=False)
            if d.shape[1]>2:
                return d
        except Exception:
            pass
    raise ValueError(f"Could not parse {path}")


def find_methyl_assoc_table():
    preferred=[
        TABLES/"methylation_high_confidence_annotated.csv",
        TABLES/"methylation_high_confidence.csv",
        TABLES/"methylation_gene_links.csv",
        TABLES/"methylation_cpg_gene_links.csv",
    ]
    for p in preferred:
        if p.exists():
            d=pd.read_csv(p,nrows=5,low_memory=False)
            if find_col(d, exact=("CpG","Name","Probe"), contains=("cpg",)) and \
               find_col(d, exact=("Gene","Gene_Symbol"), contains=("gene",)):
                return p
    for p in TABLES.glob("*methyl*.csv"):
        try:
            d=pd.read_csv(p,nrows=5,low_memory=False)
        except Exception:
            continue
        if find_col(d, exact=("CpG","Name","Probe"), contains=("cpg",)) and \
           find_col(d, exact=("Gene","Gene_Symbol"), contains=("gene",)):
            return p
    raise FileNotFoundError("No CpG-gene methylation association table found.")


def load_rna():
    d=pd.read_csv(RNA_FILE,low_memory=False)
    first=d.columns[0]
    genes=d[first].map(clean_gene)
    x=d.drop(columns=[first]).apply(pd.to_numeric,errors="coerce")
    x.index=genes
    x=x.loc[x.index.notna()].groupby(level=0).median()
    x.columns=[tcga_patient(c) for c in x.columns]
    x=x.T.groupby(level=0).median().T
    return x


def split_gene_field(x):
    if pd.isna(x): return []
    toks=re.split(r"[;|,/]+",str(x))
    out=[]
    for t in toks:
        g=clean_gene(t)
        if g: out.append(g)
    return out


def main():
    log.info("="*72)
    log.info("PAPER 1 PUBLICATION V2 — REGULATORY METHYLATION")
    log.info("="*72)

    f146=pd.read_csv(FINAL146,low_memory=False)
    gc=find_col(f146,exact=("Gene",),contains=("gene",))
    candidates=set(f146[gc].map(clean_gene).dropna())

    assoc_path=find_methyl_assoc_table()
    assoc=pd.read_csv(assoc_path,low_memory=False)
    log.info("Association table: %s (%d rows)", assoc_path, len(assoc))

    cpg_col=find_col(assoc,exact=("CpG","Name","Probe","IlmnID"),contains=("cpg",))
    gene_col=find_col(assoc,exact=("Gene","Gene_Symbol","UCSC_RefGene_Name"),contains=("gene",))
    rho_i=find_col(
        assoc,
        exact=("Interface_rho","rho_Interface","Spearman_rho"),
        contains=("rho",)
    )
    fdr_i=find_col(
        assoc,
        exact=("Interface_FDR","FDR","qvalue"),
        contains=("fdr",)
    )

    if cpg_col is None or gene_col is None:
        raise ValueError("CpG/Gene columns not found in methylation table.")

    # explode gene annotations
    rows=[]
    for _,r in assoc.iterrows():
        cpg=str(r[cpg_col]).strip()
        for g in split_gene_field(r[gene_col]):
            if g in candidates:
                rec={"CpG":cpg,"Gene":g}
                if rho_i: rec["CpG_Interface_rho"]=pd.to_numeric(r[rho_i],errors="coerce")
                if fdr_i: rec["CpG_Interface_FDR"]=pd.to_numeric(r[fdr_i],errors="coerce")
                rows.append(rec)
    pairs=pd.DataFrame(rows).drop_duplicates(["CpG","Gene"])
    if pairs.empty:
        raise RuntimeError("No candidate CpG-gene links found.")

    # ------------------------------------------------------------------
    # Join official 450K annotation with GENE-SPECIFIC promoter context.
    #
    # IMPORTANT:
    # UCSC_RefGene_Name and UCSC_RefGene_Group are semicolon-delimited
    # aligned fields. A CpG may map to several genes, with a different
    # regulatory group for each mapping. Therefore promoter status must
    # be assigned to the specific CpG-Gene pair, not to the probe globally.
    # ------------------------------------------------------------------
    ann=read_any(ANNOT_FILE)
    acpg=find_col(ann,exact=("Name","IlmnID","CpG","Probe"),contains=())
    agene=find_col(ann,exact=("UCSC_RefGene_Name","Gene","Gene_Symbol"),contains=("gene",))
    agroup=find_col(ann,exact=("UCSC_RefGene_Group","RefGene_Group"),contains=("group",))
    arelation=find_col(ann,exact=("Relation_to_UCSC_CpG_Island",),contains=("relation",))

    if acpg is None:
        raise ValueError("CpG key not found in 450K annotation.")
    if agene is None or agroup is None:
        raise ValueError(
            "Gene-specific promoter assignment requires both "
            "UCSC_RefGene_Name and UCSC_RefGene_Group in the 450K annotation."
        )

    def split_semicolon_preserve(x):
        if pd.isna(x):
            return []
        # Preserve empty positions because Illumina gene/group fields are aligned.
        return [str(t).strip() for t in str(x).split(";")]

    ann_rows=[]
    for _, ar in ann[[acpg,agene,agroup] + ([arelation] if arelation else [])].iterrows():
        cpg=str(ar[acpg]).strip()
        names=split_semicolon_preserve(ar[agene])
        groups=split_semicolon_preserve(ar[agroup])

        # Most probes have positionally aligned lists. If lengths differ, pair
        # up to the shared length and separately handle repeated gene entries.
        n=min(len(names),len(groups))
        for i in range(n):
            g=clean_gene(names[i])
            grp=str(groups[i]).strip()
            if not g:
                continue
            rec={
                "CpG":cpg,
                "Gene":g,
                "RefGene_Group":grp,
            }
            if arelation:
                rec["CpG_Island_Relation"]=ar[arelation]
            ann_rows.append(rec)

    ann_gene=pd.DataFrame(ann_rows)
    if ann_gene.empty:
        raise RuntimeError("Could not construct gene-specific CpG annotation.")

    # Collapse duplicate CpG-Gene annotations while retaining all regulatory
    # group labels for that exact gene.
    group_cols=["CpG","Gene"]
    agg={"RefGene_Group":lambda s:";".join(sorted(set(
        x for x in s.astype(str) if x and x.lower()!="nan"
    )))}
    if "CpG_Island_Relation" in ann_gene.columns:
        agg["CpG_Island_Relation"]=lambda s:";".join(sorted(set(
            x for x in s.astype(str) if x and x.lower()!="nan"
        )))
    ann_gene=ann_gene.groupby(group_cols,as_index=False).agg(agg)

    pairs=pairs.merge(ann_gene,on=["CpG","Gene"],how="left")

    grp=pairs["RefGene_Group"].fillna("").astype(str).str.upper()
    pairs["Promoter_context"]=grp.str.contains(
        r"TSS1500|TSS200|5'UTR|5UTR|1STEXON|FIRSTEXON",
        regex=True
    )

    # Explicit audit fields to make promoter assignment inspectable.
    pairs["Gene_specific_annotation_found"]=pairs["RefGene_Group"].notna()
    pairs["Promoter_context_definition"]="TSS1500/TSS200/5'UTR/1stExon"

    # Focus tests on gene-specific promoter pairs; keep all candidate links
    # in the audit export.
    test_pairs=pairs.loc[pairs["Promoter_context"]].copy()
    log.info("Candidate CpG-gene links: %d | promoter links: %d", len(pairs), len(test_pairs))
    pairs.to_csv(OUT/"methylation_candidate_promoter_pairs.csv",index=False)

    if test_pairs.empty:
        raise RuntimeError("No promoter candidate pairs found; inspect annotation columns.")

    # Raw methylation: file is known to be tab-separated.
    header=pd.read_csv(METH_FILE,sep="\t",nrows=0)
    first=header.columns[0]
    wanted_cpg=set(test_pairs["CpG"])
    usecols=[first]+[c for c in header.columns[1:]]
    # Read all sample columns but only filter rows after read. 485k x ~580 is
    # manageable on HiPerGator; chunk to keep memory predictable.
    chunks=[]
    for ch in pd.read_csv(METH_FILE,sep="\t",chunksize=5000,low_memory=False):
        ids=ch[first].astype(str)
        m=ids.isin(wanted_cpg)
        if m.any():
            chunks.append(ch.loc[m].copy())
    if not chunks:
        raise RuntimeError("None of the promoter CpGs found in raw methylation matrix.")
    meth=pd.concat(chunks,ignore_index=True)
    meth_ids=meth[first].astype(str)
    mvals=meth.drop(columns=[first]).apply(pd.to_numeric,errors="coerce")
    mvals.index=meth_ids
    mvals=mvals.groupby(level=0).median()
    mvals.columns=[tcga_patient(c) for c in mvals.columns]
    mvals=mvals.T.groupby(level=0).median().T

    rna=load_rna()
    patients=sorted(set(mvals.columns)&set(rna.columns))
    mvals=mvals[patients]
    rna=rna[patients]
    log.info("Matched methylation/RNA patients: %d",len(patients))

    tests=[]
    for _,r in test_pairs.iterrows():
        cpg=r["CpG"]; gene=r["Gene"]
        if cpg not in mvals.index or gene not in rna.index:
            continue
        x=pd.to_numeric(mvals.loc[cpg],errors="coerce")
        y=pd.to_numeric(rna.loc[gene],errors="coerce")
        z=pd.concat([x.rename("meth"),y.rename("rna")],axis=1).dropna()
        if len(z)<69:
            continue
        sr=spearmanr(z["meth"],z["rna"])
        rec=r.to_dict()
        rec.update({
            "N_meth_RNA":len(z),
            "Meth_RNA_rho":sr.statistic,
            "Meth_RNA_P":sr.pvalue,
        })
        tests.append(rec)
    t=pd.DataFrame(tests)
    if t.empty:
        raise RuntimeError("No methylation-expression tests passed N>=69.")

    t["Meth_RNA_FDR"]=bh(t["Meth_RNA_P"])
    if "CpG_Interface_rho" not in t.columns:
        t["CpG_Interface_rho"]=np.nan
    if "CpG_Interface_FDR" not in t.columns:
        t["CpG_Interface_FDR"]=np.nan

    # General directional coherence with positive candidate-gene/interface relation:
    # methylation-interface and methylation-expression should have the same sign.
    t["Direction_coherent_general"]=(
        np.sign(t["CpG_Interface_rho"])==np.sign(t["Meth_RNA_rho"])
    )
    # Canonical promoter repression: lower promoter methylation at high Interface,
    # and inverse methylation-expression relationship.
    t["Canonical_promoter_repression"]=(
        (t["CpG_Interface_FDR"]<0.05) &
        (t["CpG_Interface_rho"]<=-0.20) &
        (t["Meth_RNA_FDR"]<0.05) &
        (t["Meth_RNA_rho"]<=-0.20)
    )
    t["Regulatory_strength"]=np.minimum(
        np.abs(t["CpG_Interface_rho"]),
        np.abs(t["Meth_RNA_rho"])
    )
    t=t.sort_values(
        ["Canonical_promoter_repression","Regulatory_strength"],
        ascending=[False,False]
    )
    t.to_csv(OUT/"methylation_cpg_gene_expression_tests.csv",index=False)

    rows=[]
    for gene,g in t.groupby("Gene"):
        good=g.loc[g["Canonical_promoter_repression"]]
        rows.append({
            "Gene":gene,
            "Promoter_pairs_tested":len(g),
            "Canonical_regulatory_pairs":len(good),
            "Regulatory_methylation_support":len(good)>0,
            "Best_regulatory_strength":good["Regulatory_strength"].max() if len(good) else 0.0,
            "Best_CpG":good.iloc[0]["CpG"] if len(good) else "",
            "Best_CpG_Interface_rho":good.iloc[0]["CpG_Interface_rho"] if len(good) else np.nan,
            "Best_Meth_RNA_rho":good.iloc[0]["Meth_RNA_rho"] if len(good) else np.nan,
            "Best_Meth_RNA_FDR":good.iloc[0]["Meth_RNA_FDR"] if len(good) else np.nan,
        })
    gs=pd.DataFrame(rows).sort_values(
        ["Regulatory_methylation_support","Best_regulatory_strength"],
        ascending=[False,False]
    )
    gs.to_csv(OUT/"methylation_regulatory_gene_summary.csv",index=False)

    n_supported=int(gs["Regulatory_methylation_support"].sum())
    report=OUT/"methylation_regulatory_report.txt"
    report.write_text(
        f"""PAPER 1 PUBLICATION V2 — REGULATORY METHYLATION
===================================================

Frozen primary candidates: {len(candidates)}
Candidate CpG-gene links recovered: {len(pairs)}
Promoter-context candidate links: {len(test_pairs)}
CpG-gene expression tests with N>=69: {len(t)}
Genes with canonical promoter-regulatory methylation support: {n_supported}

Primary regulatory definition
-----------------------------
1. CpG in promoter context (TSS1500/TSS200/5'UTR/1stExon)
2. Gene-specific promoter assignment from aligned UCSC_RefGene_Name/UCSC_RefGene_Group
3. CpG–Interface FDR<0.05 and rho<=-0.20
4. CpG–gene-expression FDR<0.05 and rho<=-0.20

This is a publication refinement/sensitivity layer. It does not alter the
frozen 146-gene primary set.
""",
        encoding="utf-8"
    )
    log.info("Regulatory methylation-supported genes: %d",n_supported)
    log.info("Report: %s",report)


if __name__=="__main__":
    main()
