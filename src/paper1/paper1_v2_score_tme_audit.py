#!/usr/bin/env python3
"""
Paper 1 publication-v2 audit: score construction + separate TME residualization.

NON-DESTRUCTIVE:
- does not overwrite frozen 146/128/15/91 sets
- does not change primary thresholds
- writes only to results/paper1_publication_v2/

Main outputs:
  scoring_audit_summary.csv
  signature_gene_sets.csv
  score_orientation_audit.csv
  tme_scores_v2.csv
  residualized_program_scores.csv
  bridge_gene_separate_tme_residualization.csv
  final146_separate_tme_residualization.csv
  audit_report.txt
"""

from __future__ import annotations
import ast
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
SRC = ROOT / "src" / "paper1"
TABLES = ROOT / "tables" / "paper1_nature"
RESULTS = ROOT / "results" / "paper1_nature"
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"
OUT = ROOT / "results" / "paper1_publication_v2"
OUT.mkdir(parents=True, exist_ok=True)

RNA_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"
SCORE_FILE = TABLES / "program_scores.csv"
FINAL146 = FROZEN / "paper1_final_candidate_freeze_146.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("paper1_v2_score_tme")


def norm(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def clean_gene(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().upper()
    x = re.sub(r"\.\d+$", "", x)
    return x if x else np.nan


def tcga_patient(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    m = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", s)
    return m.group(1) if m else s[:12]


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
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty(m)
    tmp[order] = q
    out[np.where(valid)[0]] = tmp
    return out


def find_col(df, exact=(), contains=()):
    mp = {norm(c): c for c in df.columns}
    for x in exact:
        if norm(x) in mp:
            return mp[norm(x)]
    for c in df.columns:
        n = norm(c)
        if contains and all(tok in n for tok in contains):
            return c
    return None


def load_rna():
    if not RNA_FILE.exists():
        raise FileNotFoundError(RNA_FILE)
    d = pd.read_csv(RNA_FILE, low_memory=False)
    first = d.columns[0]
    genes = d[first].map(clean_gene)
    x = d.drop(columns=[first]).apply(pd.to_numeric, errors="coerce")
    x.index = genes
    x = x.loc[x.index.notna()]
    # collapse duplicate gene symbols by median
    x = x.groupby(level=0).median()
    # patient-level columns
    cols = [tcga_patient(c) for c in x.columns]
    x.columns = cols
    x = x.T.groupby(level=0).median().T
    log.info("RNA loaded: %d genes x %d patients", x.shape[0], x.shape[1])
    return x


def load_scores():
    if not SCORE_FILE.exists():
        raise FileNotFoundError(SCORE_FILE)
    d = pd.read_csv(SCORE_FILE, low_memory=False)
    pid = find_col(d, exact=("Patient","patient_id","bcr_patient_barcode","sample","sample_id"))
    if pid is None:
        # use index-like first column
        pid = d.columns[0]
    d["Patient"] = d[pid].map(tcga_patient)
    ca = find_col(d, exact=("Angio_score","Angiogenesis_score","Angio"), contains=("angio",))
    ce = find_col(d, exact=("EMT_score","EMT"), contains=("emt",))
    ci = find_col(d, exact=("Interface_score","Interface"), contains=("interface",))
    if ca is None or ce is None:
        raise ValueError("Angio/EMT score columns not detected.")
    keep = ["Patient", ca, ce] + ([ci] if ci else [])
    d = d[keep].drop_duplicates("Patient")
    rename = {ca:"Angio_score", ce:"EMT_score"}
    if ci: rename[ci] = "Interface_score"
    d = d.rename(columns=rename)
    for c in ["Angio_score","EMT_score","Interface_score"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def extract_gene_lists_from_python():
    """
    Search source files for literal list/tuple/set assignments whose variable
    name contains ANGIO or EMT. Keeps gene-like symbols only.
    """
    found = {"ANGIO": set(), "EMT": set()}
    records = []
    for path in SRC.glob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = []
            value = None
            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            else:
                targets = [node.target]
                value = node.value
            for t in targets:
                if not isinstance(t, ast.Name):
                    continue
                name = t.id.upper()
                key = "ANGIO" if "ANGIO" in name else ("EMT" if "EMT" in name else None)
                if key is None:
                    continue
                try:
                    val = ast.literal_eval(value)
                except Exception:
                    continue
                if not isinstance(val, (list, tuple, set)):
                    continue
                genes = []
                for item in val:
                    if not isinstance(item, str):
                        continue
                    g = clean_gene(item)
                    if g and re.fullmatch(r"[A-Z0-9][A-Z0-9\-\.]{1,20}", g):
                        genes.append(g)
                # avoid accidental non-gene lists
                if len(genes) >= 5:
                    found[key].update(genes)
                    records.append((path.name, name, key, len(genes)))
    return found, records


def _literal_gene_list(node):
    """Return cleaned gene-like strings from a literal list/tuple/set node."""
    try:
        val = ast.literal_eval(node)
    except Exception:
        return []
    if not isinstance(val, (list, tuple, set)):
        return []
    genes = []
    for item in val:
        if not isinstance(item, str):
            continue
        g = clean_gene(item)
        if g and re.fullmatch(r"[A-Z0-9][A-Z0-9\-\.]{1,20}", g):
            genes.append(g)
    return genes


def _group_from_name(name):
    """Map variable/dict-key names to the five validated TME programs."""
    s = str(name).upper()
    aliases = {
        "CAF": ("CAF", "FIBRO", "FIBROBLAST"),
        "Endothelial": ("ENDO", "ENDOTHELIAL"),
        "Macrophage": ("MACRO", "MACROPHAGE"),
        "Immune": ("IMMUNE", "LEUKOCYTE"),
        "Hypoxia": ("HYPOX", "HYPOXIA"),
    }
    for group, toks in aliases.items():
        if any(tok in s for tok in toks):
            return group
    return None


def extract_tme_marker_sets():
    """
    Robustly recover the marker definitions used by the previous TME analysis.

    Supports BOTH common coding styles:
      CAF_MARKERS = ["COL1A1", ...]
    and:
      TME_MARKERS = {
          "CAF": [...],
          "Endothelial": [...],
          ...
      }

    It searches all Paper-1 source files containing 'tme' or 'purity'.
    """
    out = {
        "CAF": set(),
        "Endothelial": set(),
        "Macrophage": set(),
        "Immune": set(),
        "Hypoxia": set(),
    }

    paths = sorted(set(SRC.glob("*tme*.py")) | set(SRC.glob("*purity*.py")))
    log.info("Searching %d source files for TME marker definitions.", len(paths))

    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            log.warning("Could not parse %s: %s", path.name, exc)
            continue

        # Style 1: GROUP_MARKERS = [...]
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                for t in targets:
                    if not isinstance(t, ast.Name):
                        continue
                    group = _group_from_name(t.id)
                    if group is None:
                        continue
                    genes = _literal_gene_list(value)
                    if len(genes) >= 2:
                        out[group].update(genes)

        # Style 2: TME_MARKERS = {"CAF":[...], ...}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key_node, value_node in zip(node.keys, node.values):
                try:
                    key = ast.literal_eval(key_node)
                except Exception:
                    continue
                if not isinstance(key, str):
                    continue
                group = _group_from_name(key)
                if group is None:
                    continue
                genes = _literal_gene_list(value_node)
                if len(genes) >= 2:
                    out[group].update(genes)

    return out


def find_existing_tme_score_table(common_patients):
    """
    Prefer reuse of an already-generated validated TME score table when one
    exists. This is scientifically safer than silently inventing new markers.

    A valid table must contain at least 3 of:
      CAF, Endothelial, Macrophage, Immune, Hypoxia
    with >=100 matched patients and non-zero variance.
    """
    search_roots = [
        TABLES,
        RESULTS,
        ROOT / "results" / "paper1_frozen",
    ]
    program_names = ["CAF", "Endothelial", "Macrophage", "Immune", "Hypoxia"]

    candidates = []
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            # avoid the empty/current v2 output if present
            if p.resolve() == (OUT / "tme_scores_v2.csv").resolve():
                continue
            n = norm(p.name)
            if not any(tok in n for tok in ["tme", "purity", "microenvironment", "marker"]):
                continue
            candidates.append(p)

    for p in sorted(candidates):
        try:
            d = pd.read_csv(p, low_memory=False)
        except Exception:
            continue

        # detect columns
        colmap = {}
        for c in d.columns:
            group = _group_from_name(c)
            if group and group not in colmap:
                colmap[group] = c

        if len(colmap) < 3:
            continue

        # detect patient column by TCGA-looking values; otherwise first column
        pid_col = None
        for c in d.columns:
            vals = d[c].astype(str).head(50)
            if vals.str.contains(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", regex=True).sum() >= 3:
                pid_col = c
                break
        if pid_col is None:
            pid_col = d.columns[0]

        tmp = pd.DataFrame()
        tmp["Patient"] = d[pid_col].map(tcga_patient)
        for group, c in colmap.items():
            tmp[group] = pd.to_numeric(d[c], errors="coerce")
        tmp = tmp.drop_duplicates("Patient").set_index("Patient")
        tmp = tmp.reindex(common_patients)

        usable = [
            c for c in program_names
            if c in tmp.columns
            and tmp[c].notna().sum() >= 100
            and tmp[c].std(skipna=True) > 0
        ]
        if len(usable) >= 3:
            log.info("Reusing validated TME score table: %s", p)
            log.info("Usable existing TME programs: %s", ", ".join(usable))
            return tmp[usable].copy(), p

    return None, None


def marker_score_across_patients(rna, genes):
    genes = [g for g in genes if g in rna.index]
    if len(genes) < 2:
        return pd.Series(index=rna.columns, dtype=float), genes
    # each marker gene ranked across patients, matching corrected TME v2 logic
    x = rna.loc[genes].T.apply(pd.to_numeric, errors="coerce")
    ranks = x.rank(axis=0, method="average", pct=True, na_option="keep")
    return ranks.mean(axis=1, skipna=True), genes


def residualize(y, X):
    z = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(z) < 20:
        raise ValueError("Too few complete cases for residualization.")
    yy = z["y"].to_numpy(float)
    XX = z.drop(columns="y").to_numpy(float)
    # standardize predictors only
    mu = np.nanmean(XX, axis=0)
    sd = np.nanstd(XX, axis=0, ddof=1)
    sd[sd == 0] = 1
    XX = (XX-mu)/sd
    XX = np.column_stack([np.ones(len(XX)), XX])
    beta, *_ = np.linalg.lstsq(XX, yy, rcond=None)
    resid = yy - XX.dot(beta)
    return pd.Series(resid, index=z.index), float(1 - np.sum(resid**2)/np.sum((yy-yy.mean())**2))


def main():
    log.info("="*72)
    log.info("PAPER 1 PUBLICATION V2 — SCORE + TME AUDIT")
    log.info("="*72)

    rna = load_rna()
    scores = load_scores().set_index("Patient")
    common = sorted(set(rna.columns) & set(scores.index))
    scores = scores.loc[common]
    rna = rna[common]
    log.info("Matched RNA/score patients: %d", len(common))

    sigs, sig_records = extract_gene_lists_from_python()
    angio = sorted(sigs["ANGIO"])
    emt = sorted(sigs["EMT"])
    overlap = sorted(set(angio) & set(emt))
    union = set(angio) | set(emt)
    jaccard = len(overlap)/len(union) if union else np.nan

    sig_rows = []
    for g in angio:
        sig_rows.append({"Program":"Angiogenesis","Gene":g,"In_RNA":g in rna.index})
    for g in emt:
        sig_rows.append({"Program":"EMT","Gene":g,"In_RNA":g in rna.index})
    pd.DataFrame(sig_rows).to_csv(OUT/"signature_gene_sets.csv", index=False)

    rho, p_rho = spearmanr(scores["Angio_score"], scores["EMT_score"], nan_policy="omit")
    pear, p_pear = pearsonr(
        scores[["Angio_score","EMT_score"]].dropna()["Angio_score"],
        scores[["Angio_score","EMT_score"]].dropna()["EMT_score"]
    )

    # Interface formula check
    interface_formula_corr = np.nan
    interface_formula_mae = np.nan
    if "Interface_score" in scores.columns:
        raw = (scores["Angio_score"] + scores["EMT_score"])/2
        calc = (raw - raw.mean())/raw.std(ddof=1)
        z = pd.concat([calc.rename("calc"), scores["Interface_score"]], axis=1).dropna()
        if len(z):
            interface_formula_corr = spearmanr(z["calc"], z["Interface_score"]).statistic
            # allow scale differences: compare standardized versions
            obs = (z["Interface_score"]-z["Interface_score"].mean())/z["Interface_score"].std(ddof=1)
            interface_formula_mae = float(np.mean(np.abs(z["calc"]-obs)))

    # Orientation audit against mean standardized expression
    orientation = []
    for prog, genes, score_col in [
        ("Angiogenesis", angio, "Angio_score"),
        ("EMT", emt, "EMT_score"),
    ]:
        genes_in = [g for g in genes if g in rna.index]
        if len(genes_in) >= 3:
            x = rna.loc[genes_in].T
            x = (x - x.mean(axis=0))/x.std(axis=0, ddof=1).replace(0,np.nan)
            mean_z = x.mean(axis=1, skipna=True)
            z = pd.concat([mean_z.rename("mean_z"), scores[score_col]], axis=1).dropna()
            r = spearmanr(z["mean_z"], z[score_col])
            orientation.append({
                "Program":prog,
                "Signature_genes_defined":len(genes),
                "Signature_genes_in_RNA":len(genes_in),
                "Spearman_score_vs_mean_zexpr":r.statistic,
                "P":r.pvalue,
            })
        else:
            orientation.append({
                "Program":prog,
                "Signature_genes_defined":len(genes),
                "Signature_genes_in_RNA":len(genes_in),
                "Spearman_score_vs_mean_zexpr":np.nan,
                "P":np.nan,
            })
    pd.DataFrame(orientation).to_csv(OUT/"score_orientation_audit.csv", index=False)

    audit_summary = pd.DataFrame([{
        "N_patients":len(common),
        "Angio_genes_defined":len(angio),
        "EMT_genes_defined":len(emt),
        "Signature_overlap_N":len(overlap),
        "Signature_Jaccard":jaccard,
        "Angio_EMT_Spearman_rho":rho,
        "Angio_EMT_Spearman_P":p_rho,
        "Angio_EMT_Pearson_r":pear,
        "Angio_EMT_Pearson_P":p_pear,
        "Interface_formula_Spearman":interface_formula_corr,
        "Interface_formula_standardized_MAE":interface_formula_mae,
    }])
    audit_summary.to_csv(OUT/"scoring_audit_summary.csv", index=False)

    # ---------------------------------------------------------------
    # TME sensitivity layer
    # Prefer the already validated TME score table if available.
    # Otherwise reconstruct exactly from recovered marker definitions.
    # ---------------------------------------------------------------
    log.info(
        "Score audit: Angio genes=%d | EMT genes=%d | overlap=%d | Jaccard=%.6f",
        len(angio), len(emt), len(overlap), jaccard
    )
    log.info(
        "Angio-EMT coupling: Spearman rho=%.6f | P=%.3e",
        rho, p_rho
    )
    if "Interface_score" in scores.columns:
        log.info(
            "Interface formula audit: Spearman=%.6f | standardized MAE=%.6g",
            interface_formula_corr, interface_formula_mae
        )

    tme, reused_tme_path = find_existing_tme_score_table(common)

    marker_rows = []
    if tme is None:
        log.info("No reusable TME score table detected; reconstructing from source marker definitions.")
        markers = extract_tme_marker_sets()
        tme = pd.DataFrame(index=common)

        for name, genes in markers.items():
            score, genes_in = marker_score_across_patients(rna, sorted(genes))
            tme[name] = score.reindex(common)
            for g in sorted(genes):
                marker_rows.append({
                    "TME_program": name,
                    "Gene": g,
                    "In_RNA": g in rna.index
                })
            log.info(
                "%s markers: %d defined, %d in RNA",
                name, len(genes), len(genes_in)
            )

        pd.DataFrame(marker_rows).to_csv(
            OUT / "tme_marker_gene_sets.csv", index=False
        )
    else:
        # Record provenance of the reused table.
        pd.DataFrame([{
            "Source": str(reused_tme_path),
            "Mode": "reused_existing_validated_TME_scores"
        }]).to_csv(OUT / "tme_score_provenance.csv", index=False)

    tme.index.name = "Patient"
    tme.to_csv(OUT / "tme_scores_v2.csv")

    usable_tme = [
        c for c in tme.columns
        if tme[c].notna().sum() >= 100
        and tme[c].std(skipna=True) > 0
    ]

    if len(usable_tme) < 3:
        raise RuntimeError(
            "Could not recover at least three usable TME programs. "
            f"Detected: {usable_tme}. "
            "Run: grep -RniE 'CAF|fibro|endothel|macroph|immune|hypox' "
            "src/paper1/*tme*.py src/paper1/*purity*.py"
        )

    log.info("Final TME predictors used: %s", ", ".join(usable_tme))

    resid_a, r2_a = residualize(scores["Angio_score"], tme[usable_tme])
    resid_e, r2_e = residualize(scores["EMT_score"], tme[usable_tme])
    res = pd.DataFrame({
        "Patient":common,
        "Angio_score":scores["Angio_score"].reindex(common).values,
        "EMT_score":scores["EMT_score"].reindex(common).values,
        "Residual_Angio":resid_a.reindex(common).values,
        "Residual_EMT":resid_e.reindex(common).values,
    })
    res.to_csv(OUT/"residualized_program_scores.csv", index=False)

    # Identify primary bridge list
    bridge_file = None
    candidates = [
        TABLES/"bridge_genes.csv",
        TABLES/"bridge_genes_filtered.csv",
        TABLES/"bridge_genes_filtered_strict.csv",
        TABLES/"multiomics_gene_ranking.csv",
    ]
    for pth in candidates:
        if pth.exists():
            d = pd.read_csv(pth, nrows=5)
            if find_col(d, exact=("Gene",), contains=("gene",)):
                bridge_file = pth
                break
    if bridge_file is None:
        raise FileNotFoundError("Could not identify bridge-gene table.")

    bridge = pd.read_csv(bridge_file, low_memory=False)
    gc = find_col(bridge, exact=("Gene",), contains=("gene",))
    genes = pd.Series(bridge[gc]).map(clean_gene).dropna().unique().tolist()
    # If multiomics ranking was used as fallback, restrict to known 2396 bridge universe
    if len(genes) > 2396 and "Bridge_score" in bridge.columns:
        genes = bridge.sort_values("Bridge_score", ascending=False)[gc].map(clean_gene).dropna().head(2396).tolist()

    rows = []
    for i,g in enumerate(genes):
        if g not in rna.index:
            continue
        x = pd.to_numeric(rna.loc[g], errors="coerce")
        za = pd.concat([x.rename("x"), resid_a.rename("y")],axis=1).dropna()
        ze = pd.concat([x.rename("x"), resid_e.rename("y")],axis=1).dropna()
        ra = spearmanr(za["x"],za["y"]) if len(za)>=20 else None
        re_ = spearmanr(ze["x"],ze["y"]) if len(ze)>=20 else None
        rows.append({
            "Gene":g,
            "N_Angio":len(za),
            "Residual_Angio_rho":ra.statistic if ra else np.nan,
            "Residual_Angio_P":ra.pvalue if ra else np.nan,
            "N_EMT":len(ze),
            "Residual_EMT_rho":re_.statistic if re_ else np.nan,
            "Residual_EMT_P":re_.pvalue if re_ else np.nan,
        })
    out = pd.DataFrame(rows)
    out["Residual_Angio_FDR"] = bh(out["Residual_Angio_P"])
    out["Residual_EMT_FDR"] = bh(out["Residual_EMT_P"])
    out["Residual_min_rho"] = out[["Residual_Angio_rho","Residual_EMT_rho"]].min(axis=1)
    out["Dual_TME_robust_FDR05_rho020"] = (
        (out["Residual_Angio_FDR"]<0.05) &
        (out["Residual_EMT_FDR"]<0.05) &
        (out["Residual_Angio_rho"]>=0.20) &
        (out["Residual_EMT_rho"]>=0.20)
    )
    out = out.sort_values(["Dual_TME_robust_FDR05_rho020","Residual_min_rho"], ascending=[False,False])
    out.to_csv(OUT/"bridge_gene_separate_tme_residualization.csv", index=False)

    # final146 intersection
    f146 = pd.read_csv(FINAL146, low_memory=False)
    fg = find_col(f146, exact=("Gene",), contains=("gene",))
    f146["Gene"] = f146[fg].map(clean_gene)
    merged = f146.merge(out, on="Gene", how="left")
    merged.to_csv(OUT/"final146_separate_tme_residualization.csv", index=False)

    nrob = int(out["Dual_TME_robust_FDR05_rho020"].sum())
    n146rob = int(merged["Dual_TME_robust_FDR05_rho020"].fillna(False).sum())

    report = OUT/"audit_report.txt"
    report.write_text(
        f"""PAPER 1 PUBLICATION V2 — SCORE + TME AUDIT
================================================

Score construction audit
------------------------
Matched patients: {len(common)}
Angiogenesis signature genes recovered: {len(angio)}
EMT signature genes recovered: {len(emt)}
Signature overlap: {len(overlap)}
Signature Jaccard: {jaccard:.6f}
Angio–EMT Spearman rho: {rho:.6f} (P={p_rho:.3e})
Angio–EMT Pearson r: {pear:.6f} (P={p_pear:.3e})
Interface formula Spearman agreement: {interface_formula_corr}
Interface standardized MAE: {interface_formula_mae}

Separate TME residualization
----------------------------
TME predictors used: {", ".join(usable_tme)}
Angiogenesis model R2: {r2_a:.6f}
EMT model R2: {r2_e:.6f}
Bridge genes retaining dual residual support (FDR<0.05 and rho>=0.20 for both): {nrob}
Among frozen primary 146: {n146rob}

IMPORTANT
---------
This is a publication sensitivity analysis. It does NOT replace or alter
the frozen primary 146-gene set.
""",
        encoding="utf-8"
    )

    log.info("Separate TME robust bridge genes: %d", nrob)
    log.info("Separate TME robust among final146: %d", n146rob)
    log.info("Report: %s", report)


if __name__ == "__main__":
    main()
