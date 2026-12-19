#!/usr/bin/env python3
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
FROZEN = ROOT / "results" / "paper1_frozen" / "final_candidates"
OUTDIR = ROOT / "results" / "paper1_frozen" / "statistical_qc"
OUTDIR.mkdir(parents=True, exist_ok=True)

PRIMARY = FROZEN / "paper1_final_candidate_freeze_146.csv"
FOUR = FROZEN / "paper1_four_layer_supported_128.csv"
STRONG = FROZEN / "paper1_strong_mirna_evidence_15.csv"
EXACT = FROZEN / "paper1_exact_external_replication_91.csv"
SUMMARY = FROZEN / "paper1_final_freeze_summary.csv"
CHECKSUMS = FROZEN / "SHA256SUMS.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_bool(x: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(x):
        return x.fillna(False)
    return x.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "t"}
    )


def require(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required file is empty: {path}")


def load(path: Path) -> pd.DataFrame:
    require(path)
    d = pd.read_csv(path, low_memory=False)
    if "Gene" not in d.columns:
        raise ValueError(f"{path.name} has no Gene column.")
    d["Gene"] = d["Gene"].astype(str).str.strip().str.upper()
    return d


def record(rows, test, passed, observed="", expected="", note=""):
    rows.append({
        "Test": test,
        "Passed": bool(passed),
        "Observed": observed,
        "Expected": expected,
        "Note": note,
    })


def check_numeric_threshold(d, column, condition, label, rows, expected_text):
    if column not in d.columns:
        record(rows, label, False, "column missing", expected_text, column)
        return
    x = pd.to_numeric(d[column], errors="coerce")
    valid = x.notna()
    if valid.sum() == 0:
        record(rows, label, False, "no numeric values", expected_text, column)
        return
    n_bad = int((~condition(x[valid])).sum())
    record(
        rows, label, n_bad == 0,
        f"{n_bad} violations / {int(valid.sum())} tested",
        expected_text, column
    )


def main():
    for f in [PRIMARY, FOUR, STRONG, EXACT, SUMMARY, CHECKSUMS]:
        require(f)

    p = load(PRIMARY)
    f = load(FOUR)
    s = load(STRONG)
    e = load(EXACT)

    rows = []

    # Frozen counts
    record(rows, "Primary row count", len(p) == 146, len(p), 146)
    record(rows, "Four-layer row count", len(f) == 128, len(f), 128)
    record(rows, "Strong-miRNA row count", len(s) == 15, len(s), 15)
    record(rows, "Exact rho>=0.30 row count", len(e) == 91, len(e), 91)

    # Gene uniqueness
    for label, d in [("Primary", p), ("Four-layer", f), ("Strong-miRNA", s), ("Exact-rho030", e)]:
        dup = int(d["Gene"].duplicated().sum())
        record(rows, f"{label} gene uniqueness", dup == 0, dup, 0, "duplicate Gene rows")

    # Set containment
    pset, fset, sset, eset = set(p.Gene), set(f.Gene), set(s.Gene), set(e.Gene)
    record(rows, "Four-layer subset of primary", fset.issubset(pset), len(fset - pset), 0)
    record(rows, "Strong-miRNA subset of primary", sset.issubset(pset), len(sset - pset), 0)
    record(rows, "Strong-miRNA subset of four-layer", sset.issubset(fset), len(sset - fset), 0)
    record(rows, "Exact-rho030 subset of primary", eset.issubset(pset), len(eset - pset), 0)

    # Primary GEO criteria
    for col in ["FDR_Angio", "FDR_EMT"]:
        if col in p.columns:
            check_numeric_threshold(p, col, lambda x: x < 0.05, f"Primary {col}", rows, "<0.05")
    for col in ["rho_Angio", "rho_EMT"]:
        if col in p.columns:
            check_numeric_threshold(p, col, lambda x: x >= 0.20, f"Primary {col}", rows, ">=0.20")
    if "Min_dual_rho" in p.columns:
        check_numeric_threshold(p, "Min_dual_rho", lambda x: x >= 0.20, "Primary min dual rho", rows, ">=0.20")

    # Exact GEO criteria
    for col in ["FDR_Angio", "FDR_EMT"]:
        if col in e.columns:
            check_numeric_threshold(e, col, lambda x: x < 0.05, f"Exact {col}", rows, "<0.05")
    for col in ["rho_Angio", "rho_EMT"]:
        if col in e.columns:
            check_numeric_threshold(e, col, lambda x: x >= 0.30, f"Exact {col}", rows, ">=0.30")

    # Four-layer evidence flags
    for col in ["RNA_bridge_evidence", "CNV_support", "Methylation_support", "miRNA_gene_support", "Four_layer_supported"]:
        if col in f.columns:
            b = as_bool(f[col])
            record(rows, f"Four-layer all {col}=TRUE", bool(b.all()), int((~b).sum()), 0)

    if "Final_evidence_count_4layer" in f.columns:
        x = pd.to_numeric(f["Final_evidence_count_4layer"], errors="coerce")
        record(rows, "Four-layer evidence count=4", bool((x == 4).all()), int((x != 4).sum()), 0)

    # Strong miRNA criteria
    if "miRNA_gene_support" in s.columns:
        b = as_bool(s["miRNA_gene_support"])
        record(rows, "Strong subset primary miRNA support", bool(b.all()), int((~b).sum()), 0)
    if "miRNA_gene_support_strong_evidence" in s.columns:
        b = as_bool(s["miRNA_gene_support_strong_evidence"])
        record(rows, "Strong subset strong-evidence flag", bool(b.all()), int((~b).sum()), 0)
    if "Best_inverse_rho" in s.columns:
        check_numeric_threshold(s, "Best_inverse_rho", lambda x: x <= -0.20, "Strong subset inverse rho", rows, "<=-0.20")
    if "Best_inverse_FDR" in s.columns:
        check_numeric_threshold(s, "Best_inverse_FDR", lambda x: x < 0.05, "Strong subset inverse FDR", rows, "<0.05")

    # Missingness report
    critical_cols = [
        "Gene", "rho_Angio", "rho_EMT", "FDR_Angio", "FDR_EMT",
        "Residual_Interface_rho", "CNV_support", "Methylation_support",
        "miRNA_gene_support", "Integrated_rank",
    ]
    missing_rows = []
    for col in critical_cols:
        if col in p.columns:
            n = int(p[col].isna().sum())
            missing_rows.append({
                "Column": col,
                "Missing_N": n,
                "Total_N": len(p),
                "Missing_fraction": n / len(p),
            })
        else:
            missing_rows.append({
                "Column": col,
                "Missing_N": np.nan,
                "Total_N": len(p),
                "Missing_fraction": np.nan,
            })
    missing_df = pd.DataFrame(missing_rows)

    # Numeric sanity
    for col in ["rho_Angio", "rho_EMT", "Residual_Interface_rho", "Best_inverse_rho"]:
        if col in p.columns:
            x = pd.to_numeric(p[col], errors="coerce")
            bad = int(((x < -1) | (x > 1)).fillna(False).sum())
            record(rows, f"{col} in [-1,1]", bad == 0, bad, 0)

    for col in ["FDR_Angio", "FDR_EMT", "Best_inverse_FDR", "CNV_FDR", "Methylation_min_FDR"]:
        if col in p.columns:
            x = pd.to_numeric(p[col], errors="coerce")
            bad = int(((x < 0) | (x > 1)).fillna(False).sum())
            record(rows, f"{col} in [0,1]", bad == 0, bad, 0)

    # Check SHA256
    expected_hashes = {}
    with CHECKSUMS.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            h, name = line.split(maxsplit=1)
            expected_hashes[name.strip()] = h.strip()

    checksum_rows = []
    for name, expected in expected_hashes.items():
        path = FROZEN / name
        observed = sha256(path) if path.exists() else "MISSING"
        ok = observed == expected
        checksum_rows.append({
            "File": name,
            "Expected_SHA256": expected,
            "Observed_SHA256": observed,
            "Passed": ok,
        })

    checksum_df = pd.DataFrame(checksum_rows)
    record(rows, "Frozen SHA256 manifest", bool(checksum_df.Passed.all()), int((~checksum_df.Passed).sum()), 0)

    audit = pd.DataFrame(rows)
    failed = audit.loc[~audit.Passed].copy()

    audit_file = OUTDIR / "paper1_statistical_audit.csv"
    missing_file = OUTDIR / "paper1_publication_missingness.csv"
    checksum_file = OUTDIR / "paper1_checksum_audit.csv"
    report_file = OUTDIR / "paper1_statistical_audit_report.txt"

    audit.to_csv(audit_file, index=False)
    missing_df.to_csv(missing_file, index=False)
    checksum_df.to_csv(checksum_file, index=False)

    with report_file.open("w", encoding="utf-8") as fh:
        fh.write("PAPER 1 FINAL STATISTICAL AUDIT\n")
        fh.write("=" * 72 + "\n\n")
        fh.write(f"Primary externally replicated: {len(p)}\n")
        fh.write(f"Four-layer supported: {len(f)}\n")
        fh.write(f"Strong experimental miRNA support: {len(s)}\n")
        fh.write(f"Exact external rho>=0.30 subset: {len(e)}\n\n")
        fh.write(f"Total checks: {len(audit)}\n")
        fh.write(f"Passed: {int(audit.Passed.sum())}\n")
        fh.write(f"Failed: {len(failed)}\n\n")
        if len(failed) == 0:
            fh.write("PASS: Frozen candidate tables satisfy all automated statistical checks.\n\n")
        else:
            fh.write("REVIEW REQUIRED:\n")
            fh.write(failed.to_string(index=False))
            fh.write("\n\n")

        fh.write("Remaining manuscript-level statistical QC:\n")
        fh.write("1. Document Cox proportional-hazards assumption for final adjusted survival models.\n")
        fh.write("2. Report complete-case N and event N for every survival model.\n")
        fh.write("3. Report Cox hazard ratios with 95% confidence intervals.\n")
        fh.write("4. State BH-FDR explicitly for all genome-scale analyses.\n")
        fh.write("5. Describe TME analysis as marker-based sensitivity analysis, not canonical purity adjustment.\n")
        fh.write("6. Describe Integrated_rank as equal-weight rank aggregation, not a predictive/causal score.\n")
        fh.write("7. Keep 146 genes primary and 91 genes as stringent sensitivity subset.\n")

    print("=" * 72)
    print("PAPER 1 FINAL STATISTICAL AUDIT")
    print("=" * 72)
    print(f"Total checks: {len(audit)}")
    print(f"Passed:       {int(audit.Passed.sum())}")
    print(f"Failed:       {len(failed)}")
    print()
    if len(failed) == 0:
        print("RESULT: PASS")
    else:
        print("RESULT: REVIEW REQUIRED")
        print(failed[["Test", "Observed", "Expected", "Note"]].to_string(index=False))
    print()
    print("Reports:")
    print(audit_file)
    print(missing_file)
    print(checksum_file)
    print(report_file)


if __name__ == "__main__":
    main()
