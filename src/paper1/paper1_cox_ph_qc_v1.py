#!/usr/bin/env python3
"""
Paper 1 — Final Cox proportional-hazards (PH) assumption QC
===========================================================

Purpose
-------
Reconstruct the two already-reported multivariable OS models and perform
Schoenfeld-residual proportional-hazards testing using lifelines.

Primary models:
  1) Stage-adjusted:
       OS ~ Interface + Age_per_10y + Male + Advanced_stage
     Expected complete-case N = 308, events = 141

  2) Nodal-adjusted:
       OS ~ Interface + Age_per_10y + Male + Nodal_positive
     Expected complete-case N = 284, events = 124

This script is QC only. It does NOT alter the frozen 146/128/15/91
candidate sets and does NOT introduce a new biological threshold.

Interpretation
--------------
For the PH assumption:
  covariate p >= 0.05  -> no evidence of PH violation
  covariate p <  0.05  -> potential PH violation; inspect/report
The script also reports a conservative global flag based on the smallest
covariate PH-test p value and BH-FDR across covariates.

Outputs
-------
results/paper1_frozen/statistical_qc/
    cox_stage_model_coefficients.csv
    cox_stage_ph_test.csv
    cox_nodal_model_coefficients.csv
    cox_nodal_ph_test.csv
    cox_ph_qc_summary.csv
    cox_ph_qc_report.txt
    cox_analysis_dataset_stage.csv
    cox_analysis_dataset_nodal.csv
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
except ImportError:
    sys.stderr.write(
        "\nERROR: Python package 'lifelines' is required.\n"
        "Install it in your current environment with:\n\n"
        "  python -m pip install --user lifelines\n\n"
        "Then rerun this script.\n"
    )
    raise

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
CLINICAL = ROOT / "data_processed_new" / "tcga_clinical_oscc.csv"
OUTDIR = ROOT / "results" / "paper1_frozen" / "statistical_qc"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPECTED_STAGE_N = 308
EXPECTED_STAGE_EVENTS = 141
EXPECTED_NODAL_N = 284
EXPECTED_NODAL_EVENTS = 124

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("cox_ph_qc")


def tcga_patient(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().upper()
    m = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", x)
    if m:
        return m.group(1)
    return x[:12] if x.startswith("TCGA-") and len(x) >= 12 else x


def norm_col(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def numeric(s):
    x = s.astype(str).str.strip()
    x = x.replace({
        "": np.nan,
        "nan": np.nan,
        "NA": np.nan,
        "N/A": np.nan,
        "[Not Available]": np.nan,
        "[Not Applicable]": np.nan,
        "--": np.nan,
    })
    return pd.to_numeric(x, errors="coerce")


def first_existing(columns, candidates):
    lower = {norm_col(c): c for c in columns}
    for cand in candidates:
        if norm_col(cand) in lower:
            return lower[norm_col(cand)]
    return None


def detect_patient_col(d):
    candidates = [
        "bcr_patient_barcode",
        "patient_id",
        "patient",
        "case_submitter_id",
        "submitter_id",
        "barcode",
        "sample_id",
        "sample",
    ]
    col = first_existing(d.columns, candidates)
    if col is not None:
        return col

    best = None
    best_frac = 0.0
    for c in d.columns:
        vals = d[c].astype(str)
        frac = vals.str.contains(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", regex=True, na=False).mean()
        if frac > best_frac:
            best = c
            best_frac = frac
    if best is not None and best_frac >= 0.2:
        return best
    raise ValueError("Could not detect TCGA patient-ID column.")


def find_scores_file():
    exact = [
        ROOT / "tables" / "paper1_nature" / "program_scores.csv",
        ROOT / "results" / "paper1_nature" / "program_scores.csv",
        ROOT / "data_processed_new" / "program_scores.csv",
        ROOT / "tables" / "paper1_nature" / "tcga_program_scores.csv",
        ROOT / "results" / "paper1_nature" / "tcga_program_scores.csv",
    ]

    candidates = [p for p in exact if p.exists()]

    for base in [
        ROOT / "tables" / "paper1_nature",
        ROOT / "results" / "paper1_nature",
        ROOT / "data_processed_new",
    ]:
        if base.exists():
            candidates.extend(base.glob("*score*.csv"))
            candidates.extend(base.glob("*Score*.csv"))

    seen = set()
    unique = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    for p in unique:
        try:
            d = pd.read_csv(p, nrows=20, low_memory=False)
        except Exception:
            continue
        cols = [norm_col(c) for c in d.columns]
        if any("interface" in c for c in cols):
            log.info("Detected score file: %s", p)
            return p

    raise FileNotFoundError(
        "Could not find a program-score CSV containing an Interface column."
    )


def detect_interface_col(d):
    preferred = [
        "Interface",
        "Interface_score",
        "Interface_Score",
        "Angio_EMT_Interface",
        "Angio_EMT_Interface_score",
    ]
    col = first_existing(d.columns, preferred)
    if col is not None:
        return col

    matches = [c for c in d.columns if "interface" in norm_col(c)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        for c in matches:
            if "residual" not in norm_col(c):
                return c
    raise ValueError("Could not identify Interface score column.")


def derive_survival(d):
    vital_col = first_existing(
        d.columns,
        ["vital_status", "os_status", "overall_survival_status", "death_event", "event"]
    )

    death_col = first_existing(
        d.columns,
        ["days_to_death", "death_days", "os_days_to_death"]
    )

    follow_col = first_existing(
        d.columns,
        [
            "days_to_last_follow_up",
            "days_to_last_followup",
            "days_to_last_contact",
            "last_follow_up_days",
            "os_days",
            "overall_survival_days",
            "os_time",
        ]
    )

    if vital_col is None:
        raise ValueError("Could not detect vital-status/event column.")

    vital = d[vital_col].astype(str).str.strip().str.lower()
    event = pd.Series(np.nan, index=d.index, dtype=float)

    death_mask = (
        vital.str.contains("dead", na=False)
        | vital.str.contains("deceased", na=False)
        | vital.isin(["1", "true", "yes"])
    )
    alive_mask = (
        vital.str.contains("alive", na=False)
        | vital.str.contains("living", na=False)
        | vital.isin(["0", "false", "no"])
    )

    event.loc[death_mask] = 1.0
    event.loc[alive_mask] = 0.0

    if death_col is not None:
        death_days = numeric(d[death_col])
    else:
        death_days = pd.Series(np.nan, index=d.index)

    if follow_col is not None:
        follow_days = numeric(d[follow_col])
    else:
        follow_days = pd.Series(np.nan, index=d.index)

    time = death_days.where(event.eq(1), follow_days)

    # Fallback: if there is one direct OS-time column, use it for all.
    if follow_col is not None:
        time = time.fillna(follow_days)
    if death_col is not None:
        time = time.fillna(death_days)

    time = time.where(time > 0)

    return time, event, {
        "vital_col": vital_col,
        "death_col": death_col,
        "follow_col": follow_col,
    }


def derive_age(d):
    col = first_existing(
        d.columns,
        [
            "age_at_initial_pathologic_diagnosis",
            "age_at_diagnosis",
            "age",
            "diagnosis_age",
        ]
    )
    if col is None:
        raise ValueError("Could not detect age column.")

    age = numeric(d[col])

    # GDC can encode age_at_diagnosis in days.
    med = age.median(skipna=True)
    if pd.notna(med) and med > 200:
        age = age / 365.25

    return age / 10.0, col


def derive_male(d):
    col = first_existing(d.columns, ["gender", "sex"])
    if col is None:
        raise ValueError("Could not detect sex/gender column.")

    s = d[col].astype(str).str.strip().str.lower()
    male = pd.Series(np.nan, index=d.index, dtype=float)
    male.loc[s.str.startswith("male", na=False) | s.eq("m")] = 1.0
    male.loc[s.str.startswith("female", na=False) | s.eq("f")] = 0.0
    return male, col


def derive_advanced_stage(d):
    col = first_existing(
        d.columns,
        [
            "ajcc_pathologic_stage",
            "pathologic_stage",
            "clinical_stage",
            "tumor_stage",
            "stage_event_pathologic_stage",
            "stage",
        ]
    )
    if col is None:
        raise ValueError("Could not detect overall stage column.")

    s = (
        d[col].astype(str)
        .str.upper()
        .str.replace("STAGE", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.strip()
    )

    out = pd.Series(np.nan, index=d.index, dtype=float)

    early = s.str.match(r"^(I|II)([ABC]?)$", na=False)
    advanced = s.str.match(r"^(III|IV)([ABC]?)$", na=False)

    out.loc[early] = 0.0
    out.loc[advanced] = 1.0

    return out, col


def derive_nodal_positive(d):
    col = first_existing(
        d.columns,
        [
            "ajcc_pathologic_n",
            "pathologic_n",
            "clinical_n",
            "ajcc_clinical_n",
            "stage_event_pathologic_n",
            "nodal_stage",
            "n_stage",
        ]
    )
    if col is None:
        raise ValueError("Could not detect nodal-stage column.")

    s = (
        d[col].astype(str)
        .str.upper()
        .str.replace(" ", "", regex=False)
        .str.strip()
    )

    out = pd.Series(np.nan, index=d.index, dtype=float)

    # N0, N0(i-), etc. -> node negative.
    out.loc[s.str.match(r"^N0", na=False)] = 0.0

    # N1/N2/N3 -> node positive.
    out.loc[s.str.match(r"^N[123]", na=False)] = 1.0

    # NX and unknown remain missing.
    return out, col


def bh_fdr(pvalues):
    p = pd.Series(pvalues, dtype=float)
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if valid.empty:
        return out

    order = np.argsort(valid.values)
    ranked = valid.values[order]
    m = len(ranked)
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)

    idx = valid.index.to_numpy()[order]
    out.loc[idx] = q
    return out


def fit_and_test(df, covariates, model_name):
    use = df[["OS_days", "OS_event"] + covariates].dropna().copy()
    use = use.loc[use["OS_days"] > 0].copy()

    n = len(use)
    events = int(use["OS_event"].sum())

    log.info("%s: N=%d | events=%d", model_name, n, events)

    cph = CoxPHFitter()
    cph.fit(
        use,
        duration_col="OS_days",
        event_col="OS_event",
        show_progress=False
    )

    coef = cph.summary.reset_index().rename(columns={"covariate": "Variable"})
    coef["Model"] = model_name
    coef["N"] = n
    coef["Events"] = events

    ph = proportional_hazard_test(
        cph,
        use,
        time_transform="km"
    ).summary.reset_index()

    # Lifelines versions differ on the name of the covariate column.
    if "covariate" in ph.columns:
        ph = ph.rename(columns={"covariate": "Variable"})
    elif "index" in ph.columns:
        ph = ph.rename(columns={"index": "Variable"})
    elif ph.columns[0] not in {"test_statistic", "p", "-log2(p)"}:
        ph = ph.rename(columns={ph.columns[0]: "Variable"})

    if "Variable" not in ph.columns:
        ph.insert(0, "Variable", covariates[:len(ph)])

    ph["PH_FDR_BH"] = bh_fdr(ph["p"])
    ph["PH_violation_p05"] = ph["p"] < 0.05
    ph["PH_violation_FDR05"] = ph["PH_FDR_BH"] < 0.05
    ph["Model"] = model_name
    ph["N"] = n
    ph["Events"] = events

    return use, cph, coef, ph


def main():
    log.info("=" * 72)
    log.info("PAPER 1 — FINAL COX PH ASSUMPTION QC")
    log.info("=" * 72)

    if not CLINICAL.exists():
        raise FileNotFoundError(f"Clinical file missing: {CLINICAL}")

    score_file = find_scores_file()

    clin = pd.read_csv(CLINICAL, low_memory=False)
    scores = pd.read_csv(score_file, low_memory=False)

    clin_id = detect_patient_col(clin)
    score_id = detect_patient_col(scores)
    interface_col = detect_interface_col(scores)

    clin["Patient"] = clin[clin_id].map(tcga_patient)
    scores["Patient"] = scores[score_id].map(tcga_patient)

    interface = numeric(scores[interface_col])

    score_small = pd.DataFrame({
        "Patient": scores["Patient"],
        "Interface": interface,
    }).dropna(subset=["Patient", "Interface"])

    score_small = score_small.drop_duplicates("Patient")

    clin = clin.dropna(subset=["Patient"]).drop_duplicates("Patient")

    os_days, os_event, survival_cols = derive_survival(clin)
    age10, age_col = derive_age(clin)
    male, sex_col = derive_male(clin)
    advanced_stage, stage_col = derive_advanced_stage(clin)
    nodal_positive, nodal_col = derive_nodal_positive(clin)

    analysis = pd.DataFrame({
        "Patient": clin["Patient"],
        "OS_days": os_days,
        "OS_event": os_event,
        "Age_per_10y": age10,
        "Male": male,
        "Advanced_stage": advanced_stage,
        "Nodal_positive": nodal_positive,
    })

    analysis = analysis.merge(score_small, on="Patient", how="inner")

    log.info("Matched clinical + Interface patients: %d", len(analysis))
    log.info("Interface column: %s", interface_col)
    log.info("Age column: %s", age_col)
    log.info("Sex column: %s", sex_col)
    log.info("Stage column: %s", stage_col)
    log.info("Nodal column: %s", nodal_col)
    log.info(
        "Survival columns: vital=%s | death=%s | followup=%s",
        survival_cols["vital_col"],
        survival_cols["death_col"],
        survival_cols["follow_col"],
    )

    stage_covars = ["Interface", "Age_per_10y", "Male", "Advanced_stage"]
    nodal_covars = ["Interface", "Age_per_10y", "Male", "Nodal_positive"]

    stage_data, stage_fit, stage_coef, stage_ph = fit_and_test(
        analysis,
        stage_covars,
        "Stage-adjusted"
    )

    nodal_data, nodal_fit, nodal_coef, nodal_ph = fit_and_test(
        analysis,
        nodal_covars,
        "Nodal-adjusted"
    )

    stage_data.to_csv(
        OUTDIR / "cox_analysis_dataset_stage.csv",
        index=False
    )
    nodal_data.to_csv(
        OUTDIR / "cox_analysis_dataset_nodal.csv",
        index=False
    )

    stage_coef.to_csv(
        OUTDIR / "cox_stage_model_coefficients.csv",
        index=False
    )
    nodal_coef.to_csv(
        OUTDIR / "cox_nodal_model_coefficients.csv",
        index=False
    )
    stage_ph.to_csv(
        OUTDIR / "cox_stage_ph_test.csv",
        index=False
    )
    nodal_ph.to_csv(
        OUTDIR / "cox_nodal_ph_test.csv",
        index=False
    )

    stage_n = len(stage_data)
    stage_events = int(stage_data["OS_event"].sum())
    nodal_n = len(nodal_data)
    nodal_events = int(nodal_data["OS_event"].sum())

    stage_n_match = stage_n == EXPECTED_STAGE_N
    stage_e_match = stage_events == EXPECTED_STAGE_EVENTS
    nodal_n_match = nodal_n == EXPECTED_NODAL_N
    nodal_e_match = nodal_events == EXPECTED_NODAL_EVENTS

    stage_ph_pass = not bool(stage_ph["PH_violation_p05"].any())
    nodal_ph_pass = not bool(nodal_ph["PH_violation_p05"].any())

    stage_ph_fdr_pass = not bool(stage_ph["PH_violation_FDR05"].any())
    nodal_ph_fdr_pass = not bool(nodal_ph["PH_violation_FDR05"].any())

    summary = pd.DataFrame([
        {
            "Model": "Stage-adjusted",
            "N": stage_n,
            "Expected_N": EXPECTED_STAGE_N,
            "N_matches_previous": stage_n_match,
            "Events": stage_events,
            "Expected_events": EXPECTED_STAGE_EVENTS,
            "Events_match_previous": stage_e_match,
            "Min_PH_p": float(stage_ph["p"].min()),
            "Min_PH_FDR": float(stage_ph["PH_FDR_BH"].min()),
            "No_covariate_PH_violation_p05": stage_ph_pass,
            "No_covariate_PH_violation_FDR05": stage_ph_fdr_pass,
        },
        {
            "Model": "Nodal-adjusted",
            "N": nodal_n,
            "Expected_N": EXPECTED_NODAL_N,
            "N_matches_previous": nodal_n_match,
            "Events": nodal_events,
            "Expected_events": EXPECTED_NODAL_EVENTS,
            "Events_match_previous": nodal_e_match,
            "Min_PH_p": float(nodal_ph["p"].min()),
            "Min_PH_FDR": float(nodal_ph["PH_FDR_BH"].min()),
            "No_covariate_PH_violation_p05": nodal_ph_pass,
            "No_covariate_PH_violation_FDR05": nodal_ph_fdr_pass,
        },
    ])

    summary.to_csv(
        OUTDIR / "cox_ph_qc_summary.csv",
        index=False
    )

    report = OUTDIR / "cox_ph_qc_report.txt"
    with report.open("w", encoding="utf-8") as fh:
        fh.write("PAPER 1 — COX PROPORTIONAL-HAZARDS QC\n")
        fh.write("=" * 72 + "\n\n")

        fh.write("Reconstructed datasets\n")
        fh.write("----------------------\n")
        fh.write(
            f"Stage-adjusted: N={stage_n}, events={stage_events} "
            f"(expected N={EXPECTED_STAGE_N}, events={EXPECTED_STAGE_EVENTS})\n"
        )
        fh.write(
            f"Nodal-adjusted: N={nodal_n}, events={nodal_events} "
            f"(expected N={EXPECTED_NODAL_N}, events={EXPECTED_NODAL_EVENTS})\n\n"
        )

        fh.write("Stage-adjusted PH test\n")
        fh.write("----------------------\n")
        fh.write(
            stage_ph[
                ["Variable", "test_statistic", "p", "PH_FDR_BH",
                 "PH_violation_p05", "PH_violation_FDR05"]
            ].to_string(index=False)
        )
        fh.write("\n\n")

        fh.write("Nodal-adjusted PH test\n")
        fh.write("----------------------\n")
        fh.write(
            nodal_ph[
                ["Variable", "test_statistic", "p", "PH_FDR_BH",
                 "PH_violation_p05", "PH_violation_FDR05"]
            ].to_string(index=False)
        )
        fh.write("\n\n")

        fh.write("Interpretation\n")
        fh.write("--------------\n")

        if not (stage_n_match and stage_e_match and nodal_n_match and nodal_e_match):
            fh.write(
                "WARNING: Reconstructed model N/events do not exactly match the "
                "previously reported models. Investigate data/variable definitions "
                "before using these PH results in the manuscript.\n"
            )
        elif stage_ph_pass and nodal_ph_pass:
            fh.write(
                "PASS: No covariate showed evidence of proportional-hazards "
                "violation at nominal P<0.05 in either adjusted model.\n"
            )
        elif stage_ph_fdr_pass and nodal_ph_fdr_pass:
            fh.write(
                "CAUTION: At least one nominal PH test had P<0.05, but none "
                "remained significant after BH-FDR correction across covariates. "
                "Inspect the affected covariate(s) before manuscript submission.\n"
            )
        else:
            fh.write(
                "REVIEW REQUIRED: At least one covariate showed evidence of a "
                "proportional-hazards violation after BH-FDR correction. Consider "
                "time-varying effects, stratification, or explicitly reporting the "
                "violation.\n"
            )

        fh.write("\nMethod note:\n")
        fh.write(
            "PH assumptions were evaluated using Schoenfeld-residual tests "
            "implemented in lifelines proportional_hazard_test with the Kaplan-Meier "
            "time transformation. BH-FDR was additionally reported across covariates "
            "within each model as a sensitivity summary.\n"
        )

    print("=" * 72)
    print("PAPER 1 — COX PH ASSUMPTION QC")
    print("=" * 72)
    print()
    print(summary.to_string(index=False))
    print()
    print("Stage-adjusted PH test:")
    print(
        stage_ph[
            ["Variable", "test_statistic", "p", "PH_FDR_BH",
             "PH_violation_p05", "PH_violation_FDR05"]
        ].to_string(index=False)
    )
    print()
    print("Nodal-adjusted PH test:")
    print(
        nodal_ph[
            ["Variable", "test_statistic", "p", "PH_FDR_BH",
             "PH_violation_p05", "PH_violation_FDR05"]
        ].to_string(index=False)
    )
    print()
    print("Report:")
    print(report)


if __name__ == "__main__":
    main()
