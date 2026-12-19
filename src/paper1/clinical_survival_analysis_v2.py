#!/usr/bin/env python3
"""
OSCC Paper 1 — Clinical and survival analysis v2

Primary goals
-------------
1. Join the TCGA-OSCC clinical table to the existing Angio–EMT program scores.
2. Build overall-survival time/event robustly from available clinical columns.
3. Test clinical associations of the Interface score:
      - pathologic stage
      - nodal status
      - HPV status, when available
4. Perform survival analyses:
      - continuous Interface score Cox model (primary)
      - Kaplan–Meier high vs low Interface (median split; visualization)
      - multivariable Cox adjusted for available covariates
5. Perform a secondary, FDR-controlled survival screen of the
   multiomics + TME-robust candidate genes.

Important interpretation
------------------------
- Continuous Cox regression is the primary survival analysis.
- Median-split Kaplan–Meier is for visualization, not the primary effect estimate.
- Candidate-gene survival testing is secondary and FDR-controlled.
- The script does not fabricate missing HPV, purity, stage, or nodal data.
"""

from pathlib import Path
import logging
import warnings
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    spearmanr,
    mannwhitneyu,
    kruskal,
    chi2
)
from statsmodels.stats.multitest import multipletests
from statsmodels.duration.hazard_regression import PHReg


# =====================================================================
# Paths / settings
# =====================================================================

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

CLIN_FILE = ROOT / "data_processed_new" / "tcga_clinical_oscc.csv"
RNA_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"

TABLES = ROOT / "tables" / "paper1_nature"
FIGURES = ROOT / "figures" / "paper1_nature"

SCORES_FILE = TABLES / "program_scores.csv"
CANDIDATE_FILE = TABLES / "multiomics_TME_robust_candidates.csv"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MIN_SURVIVAL_N = 30
MIN_GROUP_N = 10
FDR_THRESHOLD = 0.05

log = logging.getLogger("paper1_clinical")

if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =====================================================================
# Publication style
# =====================================================================

def publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none"
    })


def savefig(fig, stem):
    png = FIGURES / f"{stem}.png"
    pdf = FIGURES / f"{stem}.pdf"

    fig.tight_layout()
    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        pdf,
        bbox_inches="tight"
    )
    plt.close(fig)

    log.info("Saved figure: %s", png)
    log.info("Saved figure: %s", pdf)


# =====================================================================
# Generic helpers
# =====================================================================

def tcga_patient(x):
    s = str(x).strip()

    m = re.search(
        r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})",
        s.upper()
    )

    if m:
        return m.group(1)

    parts = s.split("-")

    if (
        len(parts) >= 3
        and
        parts[0].upper() == "TCGA"
    ):
        return "-".join(
            parts[:3]
        ).upper()

    return s.upper()


def clean_gene(x):
    s = str(x).strip()

    if "|" in s:
        s = s.split("|", 1)[0]

    return s.upper().strip()


def numeric(s):
    return pd.to_numeric(
        s,
        errors="coerce"
    )


def bh(pvalues):
    p = pd.to_numeric(
        pd.Series(pvalues),
        errors="coerce"
    )

    out = np.full(
        len(p),
        np.nan,
        dtype=float
    )

    good = p.notna() & np.isfinite(p)

    if good.sum():
        out[good.values] = multipletests(
            p.loc[good].values,
            alpha=FDR_THRESHOLD,
            method="fdr_bh"
        )[1]

    return out


def first_valid(s):
    s = s.dropna()

    if len(s) == 0:
        return np.nan

    for x in s:
        if str(x).strip().lower() not in {
            "",
            "nan",
            "na",
            "n/a",
            "not reported",
            "not available",
            "[not available]",
            "[not reported]",
            "unknown"
        }:
            return x

    return s.iloc[0]


def find_column(
    columns,
    exact=None,
    contains=None
):
    exact = exact or []
    contains = contains or []

    cols = list(columns)
    lower = {
        str(c).lower(): c
        for c in cols
    }

    for c in exact:
        if c in cols:
            return c

    for c in exact:
        if c.lower() in lower:
            return lower[c.lower()]

    for token in contains:
        token = token.lower()

        for c in cols:
            if token in str(c).lower():
                return c

    return None


def zscore(s):
    x = numeric(s)

    sd = x.std(
        ddof=0
    )

    if (
        not np.isfinite(sd)
        or
        sd == 0
    ):
        return pd.Series(
            np.nan,
            index=x.index
        )

    return (
        x - x.mean()
    ) / sd


# =====================================================================
# Clinical loading / harmonization
# =====================================================================

def detect_patient_column(df):
    candidates = [
        "bcr_patient_barcode",
        "patient",
        "Patient",
        "patient_id",
        "submitter_id",
        "case_submitter_id",
        "case_id"
    ]

    col = find_column(
        df.columns,
        exact=candidates
    )

    if col is not None:
        return col

    # Fall back to the column with the largest TCGA-looking fraction.
    best_col = None
    best_frac = 0

    for c in df.columns:
        vals = df[c].astype(str)

        frac = vals.str.contains(
            r"TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}",
            regex=True,
            na=False
        ).mean()

        if frac > best_frac:
            best_frac = frac
            best_col = c

    if best_frac >= 0.25:
        return best_col

    return None


def normalize_stage_value(x):
    s = str(x).upper().strip()

    if s in {
        "",
        "NAN",
        "NA",
        "N/A",
        "UNKNOWN",
        "NOT REPORTED",
        "[NOT AVAILABLE]",
        "[NOT REPORTED]"
    }:
        return np.nan

    # Prefer explicit stage IV/III/II/I parsing.
    if re.search(r"\bIV[A-C]?\b", s):
        return 4

    if re.search(r"\bIII[A-C]?\b", s):
        return 3

    if re.search(r"\bII[A-C]?\b", s):
        return 2

    if re.search(r"\bI[A-C]?\b", s):
        return 1

    # Numeric fallback.
    m = re.search(
        r"([1-4])",
        s
    )

    if m:
        return int(
            m.group(1)
        )

    return np.nan


def normalize_nodal_value(x):
    s = str(x).upper().strip().replace(" ", "")

    if s in {
        "",
        "NAN",
        "NA",
        "N/A",
        "NX",
        "UNKNOWN",
        "NOTREPORTED",
        "[NOTAVAILABLE]",
        "[NOTREPORTED]"
    }:
        return np.nan

    # N0 -> 0; all N1/N2/N3 subcategories -> positive.
    if re.match(
        r"^N0($|[A-Z])",
        s
    ):
        return 0

    if re.match(
        r"^N[1-3]",
        s
    ):
        return 1

    return np.nan


def normalize_sex(x):
    s = str(x).strip().lower()

    if s in {
        "male",
        "m"
    }:
        return 1

    if s in {
        "female",
        "f"
    }:
        return 0

    return np.nan


def normalize_hpv(x):
    s = str(x).strip().lower()

    if s in {
        "",
        "nan",
        "na",
        "n/a",
        "unknown",
        "not reported",
        "[not available]",
        "[not reported]"
    }:
        return np.nan

    if any(
        token in s
        for token in [
            "positive",
            "pos",
            "detected"
        ]
    ):
        return 1

    if any(
        token in s
        for token in [
            "negative",
            "neg",
            "not detected"
        ]
    ):
        return 0

    # Numeric binary fallback.
    try:
        val = float(s)

        if val in {
            0,
            1
        }:
            return int(val)

    except Exception:
        pass

    return np.nan


def normalize_vital_status(x):
    s = str(x).strip().lower()

    if s in {
        "dead",
        "deceased",
        "1",
        "true",
        "yes"
    }:
        return 1

    if s in {
        "alive",
        "living",
        "0",
        "false",
        "no"
    }:
        return 0

    return np.nan


def load_clinical():
    if not CLIN_FILE.exists():
        raise FileNotFoundError(
            f"Missing clinical file: {CLIN_FILE}"
        )

    clin = pd.read_csv(
        CLIN_FILE,
        low_memory=False
    )

    patient_col = detect_patient_column(
        clin
    )

    if patient_col is None:
        raise ValueError(
            "Could not detect a TCGA patient-ID column."
        )

    clin["Patient"] = (
        clin[patient_col]
        .astype(str)
        .map(tcga_patient)
    )

    # Collapse duplicate clinical rows per patient, preserving first usable value.
    clin = (
        clin
        .groupby(
            "Patient",
            as_index=False
        )
        .agg(
            first_valid
        )
    )

    log.info(
        "Clinical patients after harmonization: %d",
        len(clin)
    )

    return clin, patient_col


# =====================================================================
# Detect clinical fields
# =====================================================================

def detect_clinical_columns(clin):
    cols = clin.columns

    detected = {}

    detected["vital_status"] = find_column(
        cols,
        exact=[
            "vital_status",
            "Vital_Status",
            "OS",
            "os_event",
            "overall_survival_event"
        ],
        contains=[
            "vital_status"
        ]
    )

    detected["days_to_death"] = find_column(
        cols,
        exact=[
            "days_to_death",
            "Days_to_Death"
        ],
        contains=[
            "days_to_death"
        ]
    )

    detected["days_to_followup"] = find_column(
        cols,
        exact=[
            "days_to_last_follow_up",
            "days_to_last_followup",
            "days_to_last_known_alive",
            "days_to_last_contact"
        ],
        contains=[
            "days_to_last_follow",
            "last_known_alive",
            "last_contact"
        ]
    )

    detected["os_time_direct"] = find_column(
        cols,
        exact=[
            "OS.time",
            "OS_time",
            "os_time",
            "overall_survival_time",
            "overall_survival_days"
        ],
        contains=[
            "overall_survival_time"
        ]
    )

    detected["os_event_direct"] = find_column(
        cols,
        exact=[
            "OS",
            "os_event",
            "overall_survival_event"
        ]
    )

    detected["stage"] = find_column(
        cols,
        exact=[
            "pathologic_stage",
            "ajcc_pathologic_stage",
            "stage_event_pathologic_stage",
            "tumor_stage",
            "clinical_stage",
            "ajcc_clinical_stage"
        ],
        contains=[
            "pathologic_stage",
            "tumor_stage",
            "clinical_stage"
        ]
    )

    detected["nodal"] = find_column(
        cols,
        exact=[
            "ajcc_pathologic_n",
            "pathologic_n",
            "pathologic_N",
            "stage_event_pathologic_n",
            "clinical_n",
            "ajcc_clinical_n"
        ],
        contains=[
            "pathologic_n",
            "clinical_n"
        ]
    )

    detected["age"] = find_column(
        cols,
        exact=[
            "age_at_diagnosis",
            "age_at_initial_pathologic_diagnosis",
            "age",
            "Age"
        ],
        contains=[
            "age_at_diagnosis",
            "age_at_initial"
        ]
    )

    detected["sex"] = find_column(
        cols,
        exact=[
            "gender",
            "sex",
            "Gender",
            "Sex"
        ]
    )

    # HPV: pick the first plausible HPV status column.
    detected["hpv"] = find_column(
        cols,
        exact=[
            "hpv_status",
            "HPV_status",
            "hpv_status_by_ish_testing",
            "hpv_status_by_p16_testing",
            "hpv_p16_status",
            "hpv_ish_status"
        ],
        contains=[
            "hpv_status",
            "hpv"
        ]
    )

    return detected


def build_survival(clin, detected):
    out = clin.copy()

    # -------------------------------------------------------------
    # Event
    # -------------------------------------------------------------

    event = pd.Series(
        np.nan,
        index=out.index,
        dtype=float
    )

    direct_event_col = detected.get(
        "os_event_direct"
    )

    vital_col = detected.get(
        "vital_status"
    )

    if direct_event_col is not None:
        raw = out[direct_event_col]

        # Try numeric binary first.
        num = numeric(
            raw
        )

        if num.dropna().isin(
            [0, 1]
        ).mean() > 0.8:
            event = num

        else:
            event = raw.map(
                normalize_vital_status
            )

    if (
        event.notna().sum() < MIN_SURVIVAL_N
        and
        vital_col is not None
    ):
        event = out[vital_col].map(
            normalize_vital_status
        )

    # -------------------------------------------------------------
    # Time
    # -------------------------------------------------------------

    time_days = pd.Series(
        np.nan,
        index=out.index,
        dtype=float
    )

    direct_time_col = detected.get(
        "os_time_direct"
    )

    if direct_time_col is not None:
        t = numeric(
            out[direct_time_col]
        )

        # If values look like years/months rather than days, keep as-is
        # temporarily and mark in metadata below.
        time_days = t

    death_col = detected.get(
        "days_to_death"
    )

    follow_col = detected.get(
        "days_to_followup"
    )

    if (
        death_col is not None
        or
        follow_col is not None
    ):
        death = (
            numeric(
                out[death_col]
            )
            if death_col is not None
            else pd.Series(
                np.nan,
                index=out.index
            )
        )

        follow = (
            numeric(
                out[follow_col]
            )
            if follow_col is not None
            else pd.Series(
                np.nan,
                index=out.index
            )
        )

        derived = pd.Series(
            np.nan,
            index=out.index,
            dtype=float
        )

        # For deaths, death time is preferred.
        derived.loc[
            event == 1
        ] = death.loc[
            event == 1
        ]

        # For censored patients, follow-up time is preferred.
        derived.loc[
            event == 0
        ] = follow.loc[
            event == 0
        ]

        # Fallback to whichever positive duration exists.
        fallback = pd.concat(
            [
                death,
                follow
            ],
            axis=1
        ).max(
            axis=1,
            skipna=True
        )

        derived = derived.fillna(
            fallback
        )

        # Prefer the derived TCGA day-based times when available.
        if derived.notna().sum() >= MIN_SURVIVAL_N:
            time_days = derived

    out["OS_event"] = event
    out["OS_time_days"] = numeric(
        time_days
    )

    out.loc[
        out["OS_time_days"] <= 0,
        "OS_time_days"
    ] = np.nan

    # Cox model does not care about unit scaling.
    # For KM plotting, convert presumed days to months.
    median_time = out["OS_time_days"].median(
        skipna=True
    )

    if (
        np.isfinite(
            median_time
        )
        and
        median_time > 100
    ):
        out["OS_time_months"] = (
            out["OS_time_days"]
            /
            30.4375
        )
        time_unit = "days"
    else:
        # Direct OS time may already be months.
        out["OS_time_months"] = out[
            "OS_time_days"
        ]
        time_unit = "direct/unknown"

    return out, time_unit


def add_clinical_covariates(
    clin,
    detected
):
    out = clin.copy()

    # Stage
    if detected.get(
        "stage"
    ) is not None:
        out["Stage_ordinal"] = out[
            detected["stage"]
        ].map(
            normalize_stage_value
        )

        out["Stage_advanced"] = np.where(
            out["Stage_ordinal"].isin(
                [3, 4]
            ),
            1,
            np.where(
                out["Stage_ordinal"].isin(
                    [1, 2]
                ),
                0,
                np.nan
            )
        )

    # Nodal
    if detected.get(
        "nodal"
    ) is not None:
        out["N_positive"] = out[
            detected["nodal"]
        ].map(
            normalize_nodal_value
        )

    # Age
    if detected.get(
        "age"
    ) is not None:
        age = numeric(
            out[
                detected["age"]
            ]
        )

        # TCGA GDC sometimes stores age in days.
        if age.median(
            skipna=True
        ) > 150:
            age = age / 365.25

        out["Age_years"] = age

    # Sex
    if detected.get(
        "sex"
    ) is not None:
        out["Male"] = out[
            detected["sex"]
        ].map(
            normalize_sex
        )

    # HPV
    if detected.get(
        "hpv"
    ) is not None:
        out["HPV_positive"] = out[
            detected["hpv"]
        ].map(
            normalize_hpv
        )

    return out


# =====================================================================
# Score loading
# =====================================================================

def load_scores():
    if not SCORES_FILE.exists():
        raise FileNotFoundError(
            f"Missing score file: {SCORES_FILE}"
        )

    scores = pd.read_csv(
        SCORES_FILE,
        index_col=0
    )

    scores["Patient"] = [
        tcga_patient(x)
        for x in scores.index
    ]

    scores = (
        scores
        .groupby(
            "Patient",
            as_index=False
        )
        .mean(
            numeric_only=True
        )
    )

    required = [
        "Angiogenesis_score",
        "EMT_score",
        "Interface_score"
    ]

    missing = [
        c
        for c in required
        if c not in scores.columns
    ]

    if missing:
        raise ValueError(
            f"program_scores.csv missing: {missing}"
        )

    return scores


# =====================================================================
# Clinical association analyses
# =====================================================================

def clinical_association_tests(df):
    rows = []

    # Stage I-IV trend-like association using Spearman.
    if "Stage_ordinal" in df.columns:
        sub = df[
            [
                "Interface_score",
                "Stage_ordinal"
            ]
        ].dropna()

        if len(sub) >= MIN_SURVIVAL_N:
            rho, p = spearmanr(
                sub["Interface_score"],
                sub["Stage_ordinal"]
            )

            rows.append({
                "Analysis": "Interface vs pathologic stage ordinal",
                "Test": "Spearman",
                "N": len(sub),
                "Effect": rho,
                "Effect_label": "rho",
                "pvalue": p
            })

            groups = [
                sub.loc[
                    sub["Stage_ordinal"] == stage,
                    "Interface_score"
                ].values
                for stage in sorted(
                    sub["Stage_ordinal"].dropna().unique()
                )
            ]

            groups = [
                x
                for x in groups
                if len(x) >= MIN_GROUP_N
            ]

            if len(groups) >= 2:
                h, kp = kruskal(
                    *groups
                )

                rows.append({
                    "Analysis": "Interface across pathologic stage groups",
                    "Test": "Kruskal-Wallis",
                    "N": len(sub),
                    "Effect": h,
                    "Effect_label": "H",
                    "pvalue": kp
                })

    # Early vs advanced.
    if "Stage_advanced" in df.columns:
        sub = df[
            [
                "Interface_score",
                "Stage_advanced"
            ]
        ].dropna()

        g0 = sub.loc[
            sub["Stage_advanced"] == 0,
            "Interface_score"
        ]

        g1 = sub.loc[
            sub["Stage_advanced"] == 1,
            "Interface_score"
        ]

        if (
            len(g0) >= MIN_GROUP_N
            and
            len(g1) >= MIN_GROUP_N
        ):
            u, p = mannwhitneyu(
                g0,
                g1,
                alternative="two-sided"
            )

            rows.append({
                "Analysis": "Interface early stage (I-II) vs advanced (III-IV)",
                "Test": "Mann-Whitney U",
                "N": len(sub),
                "Effect": (
                    g1.median()
                    -
                    g0.median()
                ),
                "Effect_label": "median_difference_advanced_minus_early",
                "pvalue": p
            })

    # N0 vs N+
    if "N_positive" in df.columns:
        sub = df[
            [
                "Interface_score",
                "N_positive"
            ]
        ].dropna()

        g0 = sub.loc[
            sub["N_positive"] == 0,
            "Interface_score"
        ]

        g1 = sub.loc[
            sub["N_positive"] == 1,
            "Interface_score"
        ]

        if (
            len(g0) >= MIN_GROUP_N
            and
            len(g1) >= MIN_GROUP_N
        ):
            u, p = mannwhitneyu(
                g0,
                g1,
                alternative="two-sided"
            )

            rows.append({
                "Analysis": "Interface N0 vs N+",
                "Test": "Mann-Whitney U",
                "N": len(sub),
                "Effect": (
                    g1.median()
                    -
                    g0.median()
                ),
                "Effect_label": "median_difference_Npos_minus_N0",
                "pvalue": p
            })

    # HPV
    if "HPV_positive" in df.columns:
        sub = df[
            [
                "Interface_score",
                "HPV_positive"
            ]
        ].dropna()

        g0 = sub.loc[
            sub["HPV_positive"] == 0,
            "Interface_score"
        ]

        g1 = sub.loc[
            sub["HPV_positive"] == 1,
            "Interface_score"
        ]

        if (
            len(g0) >= MIN_GROUP_N
            and
            len(g1) >= MIN_GROUP_N
        ):
            u, p = mannwhitneyu(
                g0,
                g1,
                alternative="two-sided"
            )

            rows.append({
                "Analysis": "Interface HPV-negative vs HPV-positive",
                "Test": "Mann-Whitney U",
                "N": len(sub),
                "Effect": (
                    g1.median()
                    -
                    g0.median()
                ),
                "Effect_label": "median_difference_HPVpos_minus_HPVneg",
                "pvalue": p
            })

    out = pd.DataFrame(
        rows
    )

    if not out.empty:
        out["FDR"] = bh(
            out["pvalue"]
        )

    return out


# =====================================================================
# Cox regression
# =====================================================================

def fit_phreg(
    df,
    duration_col,
    event_col,
    covariates,
    model_name
):
    use = [
        duration_col,
        event_col
    ] + list(
        covariates
    )

    sub = df[
        use
    ].copy()

    for c in use:
        sub[c] = numeric(
            sub[c]
        )

    sub = sub.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    ).dropna()

    sub = sub.loc[
        sub[duration_col] > 0
    ].copy()

    if len(sub) < MIN_SURVIVAL_N:
        return None

    if sub[event_col].sum() < 10:
        return None

    # Standardize continuous score/age columns, but keep binary covariates binary.
    x = pd.DataFrame(
        index=sub.index
    )

    binary_names = {
        "Male",
        "Stage_advanced",
        "N_positive",
        "HPV_positive"
    }

    for c in covariates:
        if c in binary_names:
            x[c] = sub[c]
        else:
            x[c] = zscore(
                sub[c]
            )

    # Remove zero-variance columns.
    keep = [
        c
        for c in x.columns
        if x[c].nunique(
            dropna=True
        ) > 1
    ]

    x = x[
        keep
    ]

    if len(
        x.columns
    ) == 0:
        return None

    try:
        model = PHReg(
            sub[duration_col].values,
            x.values,
            status=sub[event_col].values,
            ties="efron"
        )

        res = model.fit(
            disp=False
        )

    except Exception as e:
        log.warning(
            "%s Cox model failed: %s",
            model_name,
            e
        )
        return None

    ci = np.asarray(
        res.conf_int()
    )

    rows = []

    for i, term in enumerate(
        x.columns
    ):
        beta = float(
            res.params[i]
        )

        rows.append({
            "Model": model_name,
            "Term": term,
            "N": len(sub),
            "Events": int(
                sub[event_col].sum()
            ),
            "Beta": beta,
            "HR": float(
                np.exp(beta)
            ),
            "CI95_low": float(
                np.exp(
                    ci[i, 0]
                )
            ),
            "CI95_high": float(
                np.exp(
                    ci[i, 1]
                )
            ),
            "pvalue": float(
                res.pvalues[i]
            )
        })

    return pd.DataFrame(
        rows
    )


def run_interface_cox(df):
    results = []

    # Primary univariable continuous Interface model.
    r = fit_phreg(
        df,
        "OS_time_days",
        "OS_event",
        [
            "Interface_score"
        ],
        "Interface_univariable"
    )

    if r is not None:
        results.append(
            r
        )

    # Multivariable stage model.
    cov = [
        "Interface_score"
    ]

    for c in [
        "Age_years",
        "Male",
        "Stage_advanced"
    ]:
        if (
            c in df.columns
            and
            df[c].notna().sum() >= MIN_SURVIVAL_N
        ):
            cov.append(
                c
            )

    if len(
        cov
    ) > 1:
        r = fit_phreg(
            df,
            "OS_time_days",
            "OS_event",
            cov,
            "Interface_multivariable_stage"
        )

        if r is not None:
            results.append(
                r
            )

    # Alternative nodal model to avoid forcing stage and N in same model.
    cov = [
        "Interface_score"
    ]

    for c in [
        "Age_years",
        "Male",
        "N_positive"
    ]:
        if (
            c in df.columns
            and
            df[c].notna().sum() >= MIN_SURVIVAL_N
        ):
            cov.append(
                c
            )

    if len(
        cov
    ) > 1:
        r = fit_phreg(
            df,
            "OS_time_days",
            "OS_event",
            cov,
            "Interface_multivariable_nodal"
        )

        if r is not None:
            results.append(
                r
            )

    if not results:
        return pd.DataFrame()

    out = pd.concat(
        results,
        ignore_index=True
    )

    return out


# =====================================================================
# Kaplan–Meier / log-rank
# =====================================================================

def km_curve(
    times,
    events
):
    dat = pd.DataFrame({
        "time": numeric(
            pd.Series(times)
        ),
        "event": numeric(
            pd.Series(events)
        )
    }).dropna()

    dat = dat.loc[
        dat["time"] > 0
    ].sort_values(
        "time"
    )

    event_times = np.sort(
        dat.loc[
            dat["event"] == 1,
            "time"
        ].unique()
    )

    surv = 1.0
    xs = [
        0.0
    ]
    ys = [
        1.0
    ]

    for t in event_times:
        n_risk = int(
            (
                dat["time"] >= t
            ).sum()
        )

        d = int(
            (
                (dat["time"] == t)
                &
                (dat["event"] == 1)
            ).sum()
        )

        if n_risk <= 0:
            continue

        xs.extend(
            [
                t,
                t
            ]
        )

        ys.extend(
            [
                surv,
                surv
                *
                (
                    1
                    -
                    d
                    /
                    n_risk
                )
            ]
        )

        surv *= (
            1
            -
            d
            /
            n_risk
        )

    max_t = dat["time"].max()

    xs.append(
        max_t
    )

    ys.append(
        surv
    )

    return np.array(
        xs
    ), np.array(
        ys
    )


def logrank_two_group(
    times,
    events,
    groups
):
    dat = pd.DataFrame({
        "time": numeric(
            pd.Series(times)
        ),
        "event": numeric(
            pd.Series(events)
        ),
        "group": pd.Series(
            groups
        ).values
    }).dropna()

    dat = dat.loc[
        dat["time"] > 0
    ]

    levels = sorted(
        dat["group"].unique()
    )

    if len(
        levels
    ) != 2:
        return np.nan, np.nan

    g1 = levels[0]
    g2 = levels[1]

    event_times = np.sort(
        dat.loc[
            dat["event"] == 1,
            "time"
        ].unique()
    )

    O1 = 0.0
    E1 = 0.0
    V = 0.0

    for t in event_times:
        risk = dat[
            dat["time"] >= t
        ]

        at_t = dat[
            (
                dat["time"] == t
            )
            &
            (
                dat["event"] == 1
            )
        ]

        n1 = (
            risk["group"]
            ==
            g1
        ).sum()

        n2 = (
            risk["group"]
            ==
            g2
        ).sum()

        n = n1 + n2

        d1 = (
            at_t["group"]
            ==
            g1
        ).sum()

        d2 = (
            at_t["group"]
            ==
            g2
        ).sum()

        d = d1 + d2

        if n <= 1 or d == 0:
            continue

        O1 += d1
        E1 += d * n1 / n

        V += (
            n1
            *
            n2
            *
            d
            *
            (
                n - d
            )
            /
            (
                n**2
                *
                (
                    n - 1
                )
            )
        )

    if V <= 0:
        return np.nan, np.nan

    stat = (
        O1 - E1
    ) ** 2 / V

    p = chi2.sf(
        stat,
        1
    )

    return float(
        stat
    ), float(
        p
    )


def interface_km(df):
    sub = df[
        [
            "Patient",
            "OS_time_months",
            "OS_event",
            "Interface_score"
        ]
    ].dropna().copy()

    sub = sub.loc[
        sub["OS_time_months"] > 0
    ]

    if len(
        sub
    ) < MIN_SURVIVAL_N:
        return pd.DataFrame()

    median_interface = sub[
        "Interface_score"
    ].median()

    sub["Interface_group"] = np.where(
        sub["Interface_score"]
        >
        median_interface,
        "High Interface",
        "Low Interface"
    )

    stat, p = logrank_two_group(
        sub["OS_time_months"],
        sub["OS_event"],
        sub["Interface_group"]
    )

    fig, ax = plt.subplots(
        figsize=(5.5, 4.8)
    )

    for group in [
        "Low Interface",
        "High Interface"
    ]:
        g = sub[
            sub["Interface_group"]
            ==
            group
        ]

        x, y = km_curve(
            g["OS_time_months"],
            g["OS_event"]
        )

        ax.step(
            x,
            y,
            where="post",
            label=f"{group} (n={len(g)})"
        )

    ax.set_xlabel(
        "Overall survival (months)"
    )

    ax.set_ylabel(
        "Survival probability"
    )

    ax.set_ylim(
        0,
        1.02
    )

    ax.set_title(
        f"Overall survival by Angio–EMT Interface\n"
        f"Log-rank p={p:.3g}"
        if np.isfinite(p)
        else
        "Overall survival by Angio–EMT Interface"
    )

    ax.legend()

    savefig(
        fig,
        "Figure_Clinical_KM_Interface"
    )

    summary = pd.DataFrame([
        {
            "N": len(sub),
            "Events": int(
                sub["OS_event"].sum()
            ),
            "Interface_median_cutpoint": median_interface,
            "Logrank_chi2": stat,
            "Logrank_pvalue": p,
            "Low_n": int(
                (
                    sub["Interface_group"]
                    ==
                    "Low Interface"
                ).sum()
            ),
            "High_n": int(
                (
                    sub["Interface_group"]
                    ==
                    "High Interface"
                ).sum()
            )
        }
    ])

    sub.to_csv(
        TABLES / "interface_km_patient_groups.csv",
        index=False
    )

    return summary


# =====================================================================
# Clinical figures
# =====================================================================

def clinical_figures(df):
    # Early vs advanced stage
    if "Stage_advanced" in df.columns:
        sub = df[
            [
                "Interface_score",
                "Stage_advanced"
            ]
        ].dropna()

        groups = [
            sub.loc[
                sub["Stage_advanced"] == 0,
                "Interface_score"
            ],
            sub.loc[
                sub["Stage_advanced"] == 1,
                "Interface_score"
            ]
        ]

        if all(
            len(g) >= MIN_GROUP_N
            for g in groups
        ):
            fig, ax = plt.subplots(
                figsize=(4.8, 4.5)
            )

            ax.boxplot(
                groups,
                tick_labels=[
                    "Stage I–II",
                    "Stage III–IV"
                ],
                showfliers=False
            )

            ax.set_ylabel(
                "Interface score"
            )

            ax.set_title(
                "Angio–EMT Interface by pathologic stage"
            )

            savefig(
                fig,
                "Figure_Clinical_Interface_by_Stage"
            )

    # Nodal status
    if "N_positive" in df.columns:
        sub = df[
            [
                "Interface_score",
                "N_positive"
            ]
        ].dropna()

        groups = [
            sub.loc[
                sub["N_positive"] == 0,
                "Interface_score"
            ],
            sub.loc[
                sub["N_positive"] == 1,
                "Interface_score"
            ]
        ]

        if all(
            len(g) >= MIN_GROUP_N
            for g in groups
        ):
            fig, ax = plt.subplots(
                figsize=(4.8, 4.5)
            )

            ax.boxplot(
                groups,
                tick_labels=[
                    "N0",
                    "N+"
                ],
                showfliers=False
            )

            ax.set_ylabel(
                "Interface score"
            )

            ax.set_title(
                "Angio–EMT Interface by nodal status"
            )

            savefig(
                fig,
                "Figure_Clinical_Interface_by_NodalStatus"
            )


def cox_forest_plot(cox):
    if cox is None or cox.empty:
        return

    sub = cox[
        cox["Model"]
        ==
        "Interface_multivariable_stage"
    ].copy()

    if sub.empty:
        sub = cox[
            cox["Model"]
            ==
            "Interface_univariable"
        ].copy()

    if sub.empty:
        return

    sub = sub.iloc[
        ::-1
    ].reset_index(
        drop=True
    )

    y = np.arange(
        len(sub)
    )

    hr = sub[
        "HR"
    ].values

    lo = sub[
        "CI95_low"
    ].values

    hi = sub[
        "CI95_high"
    ].values

    fig, ax = plt.subplots(
        figsize=(
            6.0,
            max(
                3.5,
                0.55
                *
                len(sub)
                +
                1.5
            )
        )
    )

    ax.errorbar(
        hr,
        y,
        xerr=[
            hr - lo,
            hi - hr
        ],
        fmt="o",
        capsize=3
    )

    ax.axvline(
        1,
        lw=0.8
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        sub["Term"]
    )

    ax.set_xlabel(
        "Hazard ratio (95% CI)"
    )

    ax.set_title(
        sub["Model"].iloc[0].replace(
            "_",
            " "
        )
    )

    savefig(
        fig,
        "Figure_Clinical_Cox_Forest"
    )


# =====================================================================
# Candidate-gene survival screen
# =====================================================================

def orient_rna(df):
    row_tcga = np.mean([
        str(x).upper().startswith("TCGA-")
        for x in df.index[
            : min(
                100,
                len(df.index)
            )
        ]
    ]) if len(df.index) else 0

    col_tcga = np.mean([
        str(x).upper().startswith("TCGA-")
        for x in df.columns[
            : min(
                100,
                len(df.columns)
            )
        ]
    ]) if len(df.columns) else 0

    if row_tcga > col_tcga:
        return df.T

    return df


def load_rna():
    rna = pd.read_csv(
        RNA_FILE,
        index_col=0,
        low_memory=False
    )

    rna = orient_rna(
        rna
    )

    rna.index = [
        clean_gene(x)
        for x in rna.index
    ]

    # Numeric conversion before duplicate collapse.
    rna = rna.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if rna.index.duplicated().any():
        rna = (
            rna
            .groupby(
                rna.index
            )
            .median(
                numeric_only=True
            )
        )

    return rna


def primary_patient_sample_map(columns):
    mapping = {}

    for sid in columns:
        sid = str(sid)
        patient = tcga_patient(
            sid
        )

        priority = 0

        parts = sid.split("-")

        if len(parts) >= 4:
            try:
                code = int(
                    parts[3][:2]
                )

                priority = (
                    100
                    if code == 1
                    else
                    -code
                )
            except Exception:
                pass

        if (
            patient not in mapping
            or
            priority
            >
            mapping[patient][1]
        ):
            mapping[patient] = (
                sid,
                priority
            )

    return {
        patient: sid_priority[0]
        for patient, sid_priority in mapping.items()
    }


def candidate_gene_survival(df):
    if not CANDIDATE_FILE.exists():
        log.warning(
            "Candidate file not found; skipping gene-survival screen: %s",
            CANDIDATE_FILE
        )
        return pd.DataFrame()

    if not RNA_FILE.exists():
        log.warning(
            "RNA file not found; skipping gene-survival screen."
        )
        return pd.DataFrame()

    candidates = pd.read_csv(
        CANDIDATE_FILE
    )

    if "Gene" not in candidates.columns:
        log.warning(
            "Candidate file lacks Gene column."
        )
        return pd.DataFrame()

    candidate_genes = [
        clean_gene(x)
        for x in candidates["Gene"]
    ]

    rna = load_rna()

    candidate_genes = [
        g
        for g in candidate_genes
        if g in rna.index
    ]

    sample_map = primary_patient_sample_map(
        rna.columns
    )

    clin = df[
        [
            c
            for c in [
                "Patient",
                "OS_time_days",
                "OS_event",
                "Age_years",
                "Male",
                "Stage_advanced",
                "HPV_positive"
            ]
            if c in df.columns
        ]
    ].copy()

    rows = []

    for gene in candidate_genes:
        temp = clin.copy()

        temp["Gene_expression"] = temp[
            "Patient"
        ].map(
            lambda p: (
                rna.at[
                    gene,
                    sample_map[p]
                ]
                if p in sample_map
                else np.nan
            )
        )

        # Primary gene univariable Cox.
        uni = fit_phreg(
            temp,
            "OS_time_days",
            "OS_event",
            [
                "Gene_expression"
            ],
            f"Gene_{gene}_univariable"
        )

        if (
            uni is None
            or
            uni.empty
        ):
            continue

        u = uni.iloc[0]

        row = {
            "Gene": gene,
            "N_univariable": int(
                u["N"]
            ),
            "Events_univariable": int(
                u["Events"]
            ),
            "Gene_HR_per_SD": float(
                u["HR"]
            ),
            "Gene_CI95_low": float(
                u["CI95_low"]
            ),
            "Gene_CI95_high": float(
                u["CI95_high"]
            ),
            "Gene_pvalue": float(
                u["pvalue"]
            )
        }

        # Secondary adjusted gene model.
        cov = [
            "Gene_expression"
        ]

        for c in [
            "Age_years",
            "Male",
            "Stage_advanced"
        ]:
            if (
                c in temp.columns
                and
                temp[c].notna().sum()
                >=
                MIN_SURVIVAL_N
            ):
                cov.append(
                    c
                )

        adj = fit_phreg(
            temp,
            "OS_time_days",
            "OS_event",
            cov,
            f"Gene_{gene}_adjusted"
        )

        if (
            adj is not None
            and
            not adj.empty
        ):
            a = adj.loc[
                adj["Term"]
                ==
                "Gene_expression"
            ]

            if not a.empty:
                a = a.iloc[0]

                row.update({
                    "Adjusted_N": int(
                        a["N"]
                    ),
                    "Adjusted_events": int(
                        a["Events"]
                    ),
                    "Adjusted_Gene_HR_per_SD": float(
                        a["HR"]
                    ),
                    "Adjusted_Gene_CI95_low": float(
                        a["CI95_low"]
                    ),
                    "Adjusted_Gene_CI95_high": float(
                        a["CI95_high"]
                    ),
                    "Adjusted_Gene_pvalue": float(
                        a["pvalue"]
                    )
                })

        rows.append(
            row
        )

    out = pd.DataFrame(
        rows
    )

    if out.empty:
        return out

    out["Gene_FDR"] = bh(
        out["Gene_pvalue"]
    )

    if "Adjusted_Gene_pvalue" in out.columns:
        out["Adjusted_Gene_FDR"] = bh(
            out["Adjusted_Gene_pvalue"]
        )

    # Merge integrated candidate information.
    candidates["Gene"] = candidates[
        "Gene"
    ].map(
        clean_gene
    )

    candidate_cols = [
        c
        for c in [
            "Gene",
            "Bridge_score",
            "Integrated_rank_score",
            "Integrated_rank",
            "Residual_Interface_rho",
            "Evidence_layers"
        ]
        if c in candidates.columns
    ]

    out = out.merge(
        candidates[
            candidate_cols
        ].drop_duplicates(
            "Gene"
        ),
        on="Gene",
        how="left"
    )

    out = out.sort_values(
        [
            "Gene_FDR",
            "Gene_pvalue"
        ]
    )

    return out


# =====================================================================
# Summary
# =====================================================================

def availability_summary(
    merged,
    detected,
    time_unit
):
    rows = []

    for key, col in detected.items():
        rows.append({
            "Variable": key,
            "Detected_column": (
                col
                if col is not None
                else ""
            ),
            "Usable_N": (
                int(
                    merged[col].notna().sum()
                )
                if (
                    col is not None
                    and
                    col in merged.columns
                )
                else 0
            )
        })

    rows.extend([
        {
            "Variable": "OS_event_final",
            "Detected_column": "OS_event",
            "Usable_N": int(
                merged["OS_event"].notna().sum()
            )
        },
        {
            "Variable": "OS_time_final",
            "Detected_column": (
                f"OS_time_days ({time_unit})"
            ),
            "Usable_N": int(
                merged["OS_time_days"].notna().sum()
            )
        },
        {
            "Variable": "Stage_advanced_final",
            "Detected_column": "Stage_advanced",
            "Usable_N": int(
                merged["Stage_advanced"].notna().sum()
            )
            if "Stage_advanced" in merged.columns
            else 0
        },
        {
            "Variable": "N_positive_final",
            "Detected_column": "N_positive",
            "Usable_N": int(
                merged["N_positive"].notna().sum()
            )
            if "N_positive" in merged.columns
            else 0
        },
        {
            "Variable": "HPV_positive_final",
            "Detected_column": "HPV_positive",
            "Usable_N": int(
                merged["HPV_positive"].notna().sum()
            )
            if "HPV_positive" in merged.columns
            else 0
        }
    ])

    return pd.DataFrame(
        rows
    )


# =====================================================================
# Main
# =====================================================================

def main():
    publication_style()

    log.info(
        "=" * 72
    )
    log.info(
        "CLINICAL + SURVIVAL ANALYSIS"
    )
    log.info(
        "=" * 72
    )

    clin, patient_col = load_clinical()
    detected = detect_clinical_columns(
        clin
    )

    log.info(
        "Detected clinical columns:"
    )

    for key, value in detected.items():
        log.info(
            "  %-20s -> %s",
            key,
            value
        )

    clin, time_unit = build_survival(
        clin,
        detected
    )

    clin = add_clinical_covariates(
        clin,
        detected
    )

    scores = load_scores()

    merged = scores.merge(
        clin,
        on="Patient",
        how="inner",
        suffixes=(
            "",
            "_clinical"
        )
    )

    log.info(
        "Matched score-clinical patients: %d",
        len(merged)
    )

    survival_complete = merged[
        [
            "OS_time_days",
            "OS_event"
        ]
    ].dropna()

    survival_complete = survival_complete.loc[
        survival_complete[
            "OS_time_days"
        ]
        >
        0
    ]

    log.info(
        "Usable overall-survival patients: %d | events=%d",
        len(
            survival_complete
        ),
        int(
            survival_complete[
                "OS_event"
            ].sum()
        )
        if len(
            survival_complete
        )
        else 0
    )

    merged.to_csv(
        TABLES / "clinical_interface_merged.csv",
        index=False
    )

    availability = availability_summary(
        merged,
        detected,
        time_unit
    )

    availability.to_csv(
        TABLES / "clinical_variable_availability.csv",
        index=False
    )

    # Clinical associations
    assoc = clinical_association_tests(
        merged
    )

    assoc.to_csv(
        TABLES / "interface_clinical_associations.csv",
        index=False
    )

    # Interface Cox
    if "HPV_positive" in merged.columns:
        hpv_n = int(merged["HPV_positive"].notna().sum())
        log.info(
            "HPV usable N=%d; HPV is retained for descriptive/subgroup analysis "
            "but excluded from the primary multivariable Cox models to avoid "
            "complete-case collapse and unstable separation.",
            hpv_n
        )

    cox = run_interface_cox(
        merged
    )

    cox.to_csv(
        TABLES / "interface_cox_models.csv",
        index=False
    )

    # Kaplan-Meier
    km = interface_km(
        merged
    )

    km.to_csv(
        TABLES / "interface_km_summary.csv",
        index=False
    )

    # Clinical figures
    clinical_figures(
        merged
    )

    cox_forest_plot(
        cox
    )

    # Candidate-gene secondary survival screen
    genes = candidate_gene_survival(
        merged
    )

    genes.to_csv(
        TABLES / "candidate_gene_survival_screen.csv",
        index=False
    )

    if not genes.empty:
        genes.loc[
            genes["Gene_FDR"]
            <
            FDR_THRESHOLD
        ].to_csv(
            TABLES / "candidate_gene_survival_FDR05.csv",
            index=False
        )

    # Compact summary
    summary = {
        "Clinical_patients": len(
            clin
        ),
        "Matched_score_clinical_patients": len(
            merged
        ),
        "Survival_usable_N": len(
            survival_complete
        ),
        "Survival_events": int(
            survival_complete[
                "OS_event"
            ].sum()
        )
        if len(
            survival_complete
        )
        else 0,
        "Stage_usable_N": int(
            merged["Stage_advanced"].notna().sum()
        )
        if "Stage_advanced" in merged.columns
        else 0,
        "Nodal_usable_N": int(
            merged["N_positive"].notna().sum()
        )
        if "N_positive" in merged.columns
        else 0,
        "HPV_usable_N": int(
            merged["HPV_positive"].notna().sum()
        )
        if "HPV_positive" in merged.columns
        else 0,
        "Candidate_genes_tested_for_survival": len(
            genes
        ),
        "Candidate_genes_FDR05": int(
            (
                genes["Gene_FDR"]
                <
                FDR_THRESHOLD
            ).sum()
        )
        if not genes.empty
        else 0
    }

    if not cox.empty:
        primary = cox[
            (
                cox["Model"]
                ==
                "Interface_univariable"
            )
            &
            (
                cox["Term"]
                ==
                "Interface_score"
            )
        ]

        if not primary.empty:
            p = primary.iloc[0]

            summary.update({
                "Interface_univariable_HR_per_SD": float(
                    p["HR"]
                ),
                "Interface_univariable_CI95_low": float(
                    p["CI95_low"]
                ),
                "Interface_univariable_CI95_high": float(
                    p["CI95_high"]
                ),
                "Interface_univariable_pvalue": float(
                    p["pvalue"]
                )
            })

    if not km.empty:
        summary.update({
            "KM_logrank_pvalue": float(
                km.iloc[0][
                    "Logrank_pvalue"
                ]
            )
            if np.isfinite(
                km.iloc[0][
                    "Logrank_pvalue"
                ]
            )
            else np.nan
        })

    pd.DataFrame([
        summary
    ]).to_csv(
        TABLES / "clinical_survival_analysis_summary.csv",
        index=False
    )

    log.info(
        "=" * 72
    )
    log.info(
        "CLINICAL + SURVIVAL ANALYSIS COMPLETE"
    )
    log.info(
        "=" * 72
    )

    log.info(
        "Matched score-clinical patients: %d",
        len(
            merged
        )
    )

    log.info(
        "Survival usable N: %d | events=%d",
        summary[
            "Survival_usable_N"
        ],
        summary[
            "Survival_events"
        ]
    )

    log.info(
        "Stage usable N: %d | Nodal usable N: %d | HPV usable N: %d",
        summary[
            "Stage_usable_N"
        ],
        summary[
            "Nodal_usable_N"
        ],
        summary[
            "HPV_usable_N"
        ]
    )

    if "Interface_univariable_HR_per_SD" in summary:
        log.info(
            "Interface Cox HR per SD: %.3f (95%% CI %.3f-%.3f), p=%.3g",
            summary[
                "Interface_univariable_HR_per_SD"
            ],
            summary[
                "Interface_univariable_CI95_low"
            ],
            summary[
                "Interface_univariable_CI95_high"
            ],
            summary[
                "Interface_univariable_pvalue"
            ]
        )

    if not genes.empty:
        log.info(
            "Candidate genes tested: %d | FDR<0.05: %d",
            len(
                genes
            ),
            int(
                (
                    genes["Gene_FDR"]
                    <
                    FDR_THRESHOLD
                ).sum()
            )
        )

    log.info(
        "Review: %s",
        TABLES / "clinical_survival_analysis_summary.csv"
    )


if __name__ == "__main__":
    main()
