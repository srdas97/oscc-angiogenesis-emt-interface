#!/usr/bin/env python3
"""
OSCC Paper 1 — miRNA -> target-gene regulatory integration v4

Purpose
-------
Convert the previously frozen high-confidence Interface-associated miRNAs
into gene-level regulatory evidence for the externally replicated
Angio–EMT candidate set.

Primary candidate universe
--------------------------
GSE30784 stringent validation:
    Dual FDR < 0.05 AND min(rho_Angio, rho_EMT) >= 0.20
This is the 146-gene externally replicated set.

Regulatory support requires ALL of:
1. High-confidence Interface-associated miRNA from the frozen TCGA analysis.
2. Human miRNA -> target interaction present in miRTarBase release 10.0.
3. Candidate target belongs to the 146-gene externally replicated set.
4. miRNA and target RNA are measured in matched TCGA-OSCC patients.
5. miRNA-target expression correlation is inverse:
       Spearman rho <= -0.20
6. Pairwise association survives BH-FDR < 0.05.
7. Regulatory direction is coherent with the positive Angio–EMT target:
       miRNA rho with Interface < 0
   (The externally replicated candidate genes are positive Angio/EMT genes.)

A secondary flag identifies interactions with stronger miRTarBase evidence
(Reporter assay and/or Western blot).

References/data versions
------------------------
- miRBase CURRENT release 23 mature miRNA FASTA is used to map MIMAT
  accessions -> mature hsa-miR names.
- miRTarBase release 10.0 / 2025 human Functional MTIs
  are used for target mapping.
- No predicted-only target database is counted as gene-level evidence in
  the primary analysis.

Outputs
-------
tables/paper1_nature/
    mirna_mimat_to_mature_name.csv
    mirna_high_confidence_with_names.csv
    mirna_mirtarbase_candidate_interactions.csv
    mirna_target_pair_correlations.csv
    mirna_target_pair_regulatory_support.csv
    mirna_gene_level_summary.csv
    mirna_gene_level_supported.csv
    mirna_target_integration_summary.csv

figures/paper1_nature/
    Figure_miRNA_gene_regulatory_support.png/pdf

Important
---------
This script does NOT fabricate gene-level miRNA support from simple
miRNA-vs-Interface correlations. A gene receives miRNA evidence only after
explicit target mapping plus inverse matched miRNA-RNA correlation.
"""

from pathlib import Path
import gzip
import io
import logging
import math
import re
import urllib.request
import warnings
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


# =====================================================================
# Paths / frozen analysis settings
# =====================================================================

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

TABLES = ROOT / "tables" / "paper1_nature"
FIGURES = ROOT / "figures" / "paper1_nature"
RAW = ROOT / "data_raw" / "mirna_targets"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

MIRNA_EXPR_FILE = ROOT / "data_processed_new" / "tcga_mirna_oscc.csv"
RNA_EXPR_FILE = ROOT / "data_processed_new" / "tcga_rna_oscc.csv"

GEO_STRINGENT_FILE = (
    TABLES / "GSE30784_stringent_candidate_validation.csv"
)

MIRBASE_FILE = RAW / "mirbase_release23_mature.fa"
MIRBASE_MAPPING_FILE = RAW / "mimat_to_name_v22.csv"
MIRTARBASE_FILE = RAW / "miRTarBase_v10_hsa_MTI.csv"

# Fixed URLs for reproducibility.
MIRBASE_URL = (
    "https://www.mirbase.org/ftp/CURRENT/mature.fa.gz"
)

MIRTARBASE_URL = (
    "https://awi.cuhk.edu.cn/miRTarBase/downloads/files/10.0/hsa_MTI.csv"
)

FDR_THRESHOLD = 0.05
MIN_PAIR_RHO = -0.20

# Frozen miRNA analysis used coverage >=20% of 314 matched patients,
# corresponding to minimum N=63.
MIN_PAIR_N = 63

log = logging.getLogger(
    "mirna_target_integration"
)

if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning
)


# =====================================================================
# Plot style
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

    plt.close(
        fig
    )

    log.info(
        "Saved figure: %s",
        png
    )

    log.info(
        "Saved figure: %s",
        pdf
    )


# =====================================================================
# Generic helpers
# =====================================================================

def tcga_patient(x):
    s = str(
        x
    ).strip()

    m = re.search(
        r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})",
        s,
        flags=re.I
    )

    if m:
        return m.group(
            1
        ).upper()

    return s[:12].upper()


def clean_gene(x):
    s = str(
        x
    ).strip()

    if "|" in s:
        s = s.split(
            "|",
            1
        )[0]

    return s.upper().strip()


def bh(pvalues):
    p = pd.to_numeric(
        pd.Series(
            pvalues
        ),
        errors="coerce"
    )

    out = np.full(
        len(
            p
        ),
        np.nan,
        dtype=float
    )

    good = p.notna() & np.isfinite(
        p
    )

    if good.sum():
        out[
            good.values
        ] = multipletests(
            p.loc[
                good
            ].values,
            alpha=FDR_THRESHOLD,
            method="fdr_bh"
        )[1]

    return out


def download_if_missing(
    url,
    dest
):
    """
    Robust reference-file downloader for HiPerGator.

    Strategy
    --------
    1. Reuse a valid existing destination.
    2. Prefer command-line wget with retries/timeouts when available.
       This is often more reliable on HPC login nodes than urllib TLS.
    3. Fall back to urllib with long timeout and retries.
    4. If the URL is .gz but the requested destination is uncompressed,
       decompress transparently before saving the final file.
    """
    if (
        dest.exists()
        and
        dest.stat().st_size > 1000
    ):
        log.info(
            "Using existing file: %s",
            dest
        )
        return

    dest.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    is_gz_url = str(
        url
    ).lower().endswith(
        ".gz"
    )

    tmp = dest.with_suffix(
        dest.suffix + ".download"
    )

    if tmp.exists():
        tmp.unlink()

    errors = []

    # -------------------------------------------------------------
    # First choice: wget
    # -------------------------------------------------------------
    wget = shutil.which(
        "wget"
    )

    if wget is not None:
        log.info(
            "Downloading with wget: %s",
            url
        )

        cmd = [
            wget,
            "--tries=5",
            "--timeout=90",
            "--read-timeout=90",
            "--retry-connrefused",
            "-O",
            str(
                tmp
            ),
            url
        ]

        try:
            proc = subprocess.run(
                cmd,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            if (
                proc.returncode == 0
                and
                tmp.exists()
                and
                tmp.stat().st_size > 1000
            ):
                log.info(
                    "wget download succeeded (%0.2f MB)",
                    tmp.stat().st_size / 1e6
                )
            else:
                errors.append(
                    "wget failed: "
                    +
                    proc.stderr[
                        -2000:
                    ]
                )

                if tmp.exists():
                    tmp.unlink()

        except Exception as e:
            errors.append(
                f"wget exception: {e}"
            )

            if tmp.exists():
                tmp.unlink()

    # -------------------------------------------------------------
    # Fallback: urllib
    # -------------------------------------------------------------
    if not tmp.exists():
        for attempt in range(
            1,
            4
        ):
            log.info(
                "urllib download attempt %d/3: %s",
                attempt,
                url
            )

            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0"
                    }
                )

                with urllib.request.urlopen(
                    req,
                    timeout=300
                ) as response:
                    with open(
                        tmp,
                        "wb"
                    ) as fh:
                        shutil.copyfileobj(
                            response,
                            fh
                        )

                if (
                    tmp.exists()
                    and
                    tmp.stat().st_size > 1000
                ):
                    break

                raise RuntimeError(
                    "Downloaded file was empty or too small."
                )

            except Exception as e:
                errors.append(
                    f"urllib attempt {attempt}: {e}"
                )

                if tmp.exists():
                    tmp.unlink()

                if attempt < 3:
                    time.sleep(
                        5
                        *
                        attempt
                    )

    if (
        not tmp.exists()
        or
        tmp.stat().st_size <= 1000
    ):
        raise RuntimeError(
            "Could not download reference file:\n"
            f"{url}\n\n"
            "Please download it manually and place the final file at:\n"
            f"{dest}\n\n"
            "Download attempts:\n"
            +
            "\n".join(
                errors
            )
        )

    # -------------------------------------------------------------
    # Transparent gzip decompression for miRBase mature.fa.gz
    # -------------------------------------------------------------
    if is_gz_url:
        try:
            with gzip.open(
                tmp,
                "rb"
            ) as src_fh:
                with open(
                    dest,
                    "wb"
                ) as dst_fh:
                    shutil.copyfileobj(
                        src_fh,
                        dst_fh
                    )

        except Exception as e:
            if tmp.exists():
                tmp.unlink()

            if dest.exists():
                dest.unlink()

            raise RuntimeError(
                f"Downloaded gzip file but decompression failed: {e}"
            )

        tmp.unlink()

    else:
        tmp.replace(
            dest
        )

    if dest.stat().st_size <= 1000:
        raise RuntimeError(
            f"Final downloaded file appears too small: {dest}"
        )

    log.info(
        "Reference file ready: %s (%0.2f MB)",
        dest,
        dest.stat().st_size / 1e6
    )


# =====================================================================
# High-confidence frozen miRNA result discovery
# =====================================================================

def mimat_fraction(series):
    s = series.astype(
        str
    )

    return s.str.match(
        r"^MIMAT\d+$",
        case=False,
        na=False
    ).mean()


def identify_mirna_id_column(df):
    best = None
    best_fraction = 0.0

    for c in df.columns:
        frac = mimat_fraction(
            df[
                c
            ]
        )

        if frac > best_fraction:
            best_fraction = frac
            best = c

    if (
        best is not None
        and
        best_fraction >= 0.50
    ):
        return best

    return None


def identify_interface_rho_column(df):
    columns = list(
        df.columns
    )

    priority = [
        c
        for c in columns
        if (
            "rho" in str(
                c
            ).lower()
            and
            "interface" in str(
                c
            ).lower()
        )
    ]

    if priority:
        return priority[
            0
        ]

    priority = [
        c
        for c in columns
        if "rho" in str(
            c
        ).lower()
    ]

    if priority:
        return priority[
            0
        ]

    priority = [
        c
        for c in columns
        if (
            "cor" in str(
                c
            ).lower()
            and
            "interface" in str(
                c
            ).lower()
        )
    ]

    return (
        priority[
            0
        ]
        if priority
        else None
    )


def identify_fdr_column(df):
    priority = [
        c
        for c in df.columns
        if "fdr" in str(
            c
        ).lower()
    ]

    if priority:
        return priority[
            0
        ]

    priority = [
        c
        for c in df.columns
        if "qvalue" in str(
            c
        ).lower()
        or
        "q_value" in str(
            c
        ).lower()
    ]

    return (
        priority[
            0
        ]
        if priority
        else None
    )


def candidate_mirna_result_files():
    explicit = [
        TABLES / "mirna_high_confidence.csv",
        TABLES / "high_confidence_mirnas.csv",
        TABLES / "mirna_interface_high_confidence.csv",
        TABLES / "mirna_interface_associations_high_confidence.csv",
        ROOT / "results" / "paper1_frozen" / "mirna" / "mirna_high_confidence.csv",
        ROOT / "results" / "paper1_frozen" / "mirna" / "high_confidence_mirnas.csv",
        ROOT / "results" / "paper1_frozen" / "mirna" / "mirna_interface_high_confidence.csv"
    ]

    found = [
        p
        for p in explicit
        if p.exists()
    ]

    scan_dirs = [
        TABLES,
        ROOT / "results" / "paper1_frozen" / "mirna"
    ]

    for directory in scan_dirs:
        if directory.exists():
            for p in directory.glob(
                "*.csv"
            ):
                if (
                    "mirna" in p.name.lower()
                    and
                    p not in found
                ):
                    found.append(
                        p
                    )

    return found


def load_frozen_high_confidence_mirnas():
    """
    Select the result table that contains MIMAT IDs + Interface rho + FDR.
    Preference is given to tables with ~401 rows, matching the frozen
    high-confidence set.
    """
    candidates = []

    for path in candidate_mirna_result_files():
        try:
            df = pd.read_csv(
                path
            )
        except Exception:
            continue

        if df.empty:
            continue

        id_col = identify_mirna_id_column(
            df
        )

        rho_col = identify_interface_rho_column(
            df
        )

        fdr_col = identify_fdr_column(
            df
        )

        if (
            id_col is None
            or
            rho_col is None
        ):
            continue

        n = len(
            df
        )

        mimat_frac = mimat_fraction(
            df[
                id_col
            ]
        )

        score = (
            100
            *
            mimat_frac
        )

        if fdr_col is not None:
            score += 20

        if 350 <= n <= 450:
            score += 50

        if n == 401:
            score += 100

        if "high" in path.name.lower():
            score += 20

        candidates.append(
            (
                score,
                path,
                df,
                id_col,
                rho_col,
                fdr_col
            )
        )

    if not candidates:
        raise FileNotFoundError(
            "Could not identify the frozen high-confidence miRNA table.\n"
            "Expected a CSV containing MIMAT IDs and an Interface rho column "
            "under tables/paper1_nature or results/paper1_frozen/mirna."
        )

    candidates = sorted(
        candidates,
        key=lambda x: x[0],
        reverse=True
    )

    _, path, df, id_col, rho_col, fdr_col = candidates[
        0
    ]

    out = pd.DataFrame({
        "MIMAT": df[
            id_col
        ].astype(
            str
        ).str.upper(),
        "miRNA_Interface_rho": pd.to_numeric(
            df[
                rho_col
            ],
            errors="coerce"
        )
    })

    if fdr_col is not None:
        out[
            "miRNA_Interface_FDR"
        ] = pd.to_numeric(
            df[
                fdr_col
            ],
            errors="coerce"
        )
    else:
        out[
            "miRNA_Interface_FDR"
        ] = np.nan

    out = out[
        out[
            "MIMAT"
        ].str.match(
            r"^MIMAT\d+$",
            na=False
        )
    ].drop_duplicates(
        "MIMAT"
    )

    # If a broad miRNA association table was selected rather than the
    # already-filtered high-confidence table, reproduce the frozen
    # high-confidence criterion where possible.
    if len(
        out
    ) > 600:
        keep = (
            out[
                "miRNA_Interface_FDR"
            ].notna()
            &
            (
                out[
                    "miRNA_Interface_FDR"
                ]
                <
                0.05
            )
            &
            (
                out[
                    "miRNA_Interface_rho"
                ].abs()
                >=
                0.20
            )
        )

        out = out[
            keep
        ].copy()

    log.info(
        "Frozen high-confidence miRNA table: %s",
        path
    )

    log.info(
        "High-confidence MIMAT IDs loaded: %d",
        len(
            out
        )
    )

    return out


# =====================================================================
# miRBase MIMAT -> mature miRNA name
# =====================================================================

def parse_mirbase_mature_fasta(path):
    """
    miRBase mature FASTA headers contain mature miRNA name + MIMAT accession.
    Example conceptually:
        >hsa-miR-... MIMAT........ ...
    """
    records = []

    with open(
        path,
        "rt",
        encoding="utf-8",
        errors="replace"
    ) as fh:
        for line in fh:
            if not line.startswith(
                ">"
            ):
                continue

            header = line[
                1:
            ].strip()

            parts = header.split()

            if not parts:
                continue

            name = parts[
                0
            ]

            mimat_match = re.search(
                r"\b(MIMAT\d+)\b",
                header,
                flags=re.I
            )

            if mimat_match is None:
                continue

            mimat = mimat_match.group(
                1
            ).upper()

            records.append({
                "MIMAT": mimat,
                "Mature_miRNA": name
            })

    out = pd.DataFrame(
        records
    ).drop_duplicates()

    if out.empty:
        raise ValueError(
            "No MIMAT accessions were parsed from miRBase mature.fa."
        )

    human = out[
        out[
            "Mature_miRNA"
        ].str.lower().str.startswith(
            "hsa-"
        )
    ].copy()

    log.info(
        "miRBase mature mapping: %d human MIMAT-name pairs",
        len(
            human
        )
    )

    return human



def load_mirbase_mapping_csv(path):
    """
    Load a pre-generated MIMAT -> mature miRNA mapping.
    Expected columns: MIMAT, Mature_miRNA.
    """
    df = pd.read_csv(path)

    required = {"MIMAT", "Mature_miRNA"}
    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"miRBase mapping CSV missing columns: {sorted(missing)}"
        )

    out = df[
        [
            "MIMAT",
            "Mature_miRNA"
        ]
    ].copy()

    out["MIMAT"] = out["MIMAT"].astype(str).str.upper().str.strip()
    out["Mature_miRNA"] = out["Mature_miRNA"].astype(str).str.strip()

    out = out[
        out["MIMAT"].str.match(
            r"^MIMAT\d+$",
            na=False
        )
        &
        out["Mature_miRNA"].str.lower().str.startswith(
            "hsa-",
            na=False
        )
    ].drop_duplicates()

    log.info(
        "Loaded MIMAT-name mapping CSV: %d human mappings",
        len(out)
    )

    return out


# =====================================================================
# miRTarBase
# =====================================================================

def normalize_mirna_name(x):
    s = str(
        x
    ).strip().lower()

    s = s.replace(
        "mir-",
        "miR-"
    )

    # Re-lower after cosmetic replacement; matching is case-insensitive.
    return s.lower()


def identify_mirtarbase_columns(df):
    mirna_col = None
    gene_col = None
    evidence_col = None
    support_col = None
    pmid_col = None

    for c in df.columns:
        cl = str(
            c
        ).strip().lower()

        if (
            mirna_col is None
            and
            (
                cl in {
                    "mirna",
                    "mirna name",
                    "mirna_name"
                }
                or
                (
                    "mirna" in cl
                    and
                    "species" not in cl
                )
            )
        ):
            mirna_col = c

        if (
            gene_col is None
            and
            (
                "target gene" in cl
                or
                cl in {
                    "target_gene",
                    "gene"
                }
            )
            and
            "species" not in cl
            and
            "entrez" not in cl
        ):
            gene_col = c

        if (
            evidence_col is None
            and
            (
                "experiment" in cl
                or
                "evidence" in cl
            )
            and
            "support" not in cl
        ):
            evidence_col = c

        if (
            support_col is None
            and
            "support" in cl
        ):
            support_col = c

        if (
            pmid_col is None
            and
            (
                "pmid" in cl
                or
                "pubmed" in cl
            )
        ):
            pmid_col = c

    if (
        mirna_col is None
        or
        gene_col is None
    ):
        raise ValueError(
            "Could not identify miRNA and target-gene columns in miRTarBase.\n"
            f"Columns: {list(df.columns)}"
        )

    return (
        mirna_col,
        gene_col,
        evidence_col,
        support_col,
        pmid_col
    )


def load_mirtarbase(path):
    df = pd.read_csv(
        path,
        low_memory=False
    )

    (
        mirna_col,
        gene_col,
        evidence_col,
        support_col,
        pmid_col
    ) = identify_mirtarbase_columns(
        df
    )

    log.info(
        "miRTarBase columns: miRNA=%s | target=%s | evidence=%s | support=%s",
        mirna_col,
        gene_col,
        evidence_col,
        support_col
    )

    out = pd.DataFrame({
        "Mature_miRNA": df[
            mirna_col
        ].astype(
            str
        ).str.strip(),
        "Gene": df[
            gene_col
        ].map(
            clean_gene
        )
    })

    if evidence_col is not None:
        out[
            "Experiments"
        ] = df[
            evidence_col
        ].astype(
            str
        )
    else:
        out[
            "Experiments"
        ] = ""

    if support_col is not None:
        out[
            "Support_type"
        ] = df[
            support_col
        ].astype(
            str
        )
    else:
        out[
            "Support_type"
        ] = ""

    if pmid_col is not None:
        out[
            "PMID"
        ] = df[
            pmid_col
        ].astype(
            str
        )
    else:
        out[
            "PMID"
        ] = ""

    # -------------------------------------------------------------
    # miRTarBase v10 includes both Functional MTI and
    # Non-Functional MTI rows. For primary regulatory support,
    # retain only functional interactions when Support Type exists.
    # -------------------------------------------------------------
    if support_col is not None:
        n_before_support_filter = len(out)

        support_norm = (
            out["Support_type"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        functional_mask = (
            support_norm.eq("functional mti")
            |
            (
                support_norm.str.contains(
                    "functional",
                    regex=False
                )
                &
                ~support_norm.str.contains(
                    "non-functional",
                    regex=False
                )
            )
        )

        out = out[
            functional_mask
        ].copy()

        log.info(
            "miRTarBase functional-MTI filter: %d -> %d rows retained",
            n_before_support_filter,
            len(out)
        )

    out[
        "miRNA_key"
    ] = out[
        "Mature_miRNA"
    ].map(
        normalize_mirna_name
    )

    evidence_text = (
        out[
            "Experiments"
        ].fillna(
            ""
        ).astype(
            str
        )
        +
        " | "
        +
        out[
            "Support_type"
        ].fillna(
            ""
        ).astype(
            str
        )
    ).str.lower()

    out[
        "Strong_experimental_evidence"
    ] = (
        evidence_text.str.contains(
            "reporter",
            regex=False
        )
        |
        evidence_text.str.contains(
            "western blot",
            regex=False
        )
    )

    out = out[
        out[
            "Mature_miRNA"
        ].str.lower().str.startswith(
            "hsa-"
        )
        &
        out[
            "Gene"
        ].notna()
        &
        (
            out[
                "Gene"
            ]
            !=
            ""
        )
    ].copy()

    log.info(
        "Human miRTarBase rows loaded: %d | unique miRNA-target pairs: %d",
        len(
            out
        ),
        out[
            [
                "miRNA_key",
                "Gene"
            ]
        ].drop_duplicates().shape[
            0
        ]
    )

    return out


# =====================================================================
# Expression loading
# =====================================================================

def orient_matrix_with_feature_rows(
    path,
    feature_kind
):
    """
    Load a feature x sample matrix.

    feature_kind:
        "mirna" -> rows expected to contain MIMAT IDs
        "rna"   -> rows expected to be gene symbols
    """
    raw = pd.read_csv(
        path,
        index_col=0,
        low_memory=False
    )

    raw.index = raw.index.astype(
        str
    )

    raw.columns = raw.columns.astype(
        str
    )

    if feature_kind == "mirna":
        index_fraction = pd.Series(
            raw.index
        ).str.match(
            r"^MIMAT\d+$",
            case=False,
            na=False
        ).mean()

        column_fraction = pd.Series(
            raw.columns
        ).str.match(
            r"^MIMAT\d+$",
            case=False,
            na=False
        ).mean()

        if (
            column_fraction
            >
            index_fraction
        ):
            raw = raw.T

    elif feature_kind == "rna":
        index_tcga = pd.Series(
            raw.index
        ).str.contains(
            r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}",
            case=False,
            regex=True
        ).mean()

        col_tcga = pd.Series(
            raw.columns
        ).str.contains(
            r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}",
            case=False,
            regex=True
        ).mean()

        # Samples should be columns.
        if (
            index_tcga
            >
            col_tcga
        ):
            raw = raw.T

    raw = raw.apply(
        pd.to_numeric,
        errors="coerce"
    )

    return raw


def collapse_samples_to_patients(
    matrix
):
    patient_cols = [
        tcga_patient(
            c
        )
        for c in matrix.columns
    ]

    temp = matrix.copy()
    temp.columns = patient_cols

    # Median across duplicate samples from same patient.
    collapsed = temp.T.groupby(
        level=0
    ).median(
        numeric_only=True
    ).T

    return collapsed


def load_mirna_expression():
    if not MIRNA_EXPR_FILE.exists():
        raise FileNotFoundError(
            MIRNA_EXPR_FILE
        )

    x = orient_matrix_with_feature_rows(
        MIRNA_EXPR_FILE,
        "mirna"
    )

    x.index = x.index.astype(
        str
    ).str.upper()

    x = x.groupby(
        level=0
    ).median(
        numeric_only=True
    )

    x = collapse_samples_to_patients(
        x
    )

    log.info(
        "miRNA expression: %d features x %d patients",
        x.shape[
            0
        ],
        x.shape[
            1
        ]
    )

    return x


def load_rna_expression():
    if not RNA_EXPR_FILE.exists():
        raise FileNotFoundError(
            RNA_EXPR_FILE
        )

    x = orient_matrix_with_feature_rows(
        RNA_EXPR_FILE,
        "rna"
    )

    x.index = [
        clean_gene(
            g
        )
        for g in x.index
    ]

    x = x[
        pd.Series(
            x.index
        ).notna().values
    ]

    x = x.groupby(
        level=0
    ).median(
        numeric_only=True
    )

    x = collapse_samples_to_patients(
        x
    )

    log.info(
        "RNA expression: %d genes x %d patients",
        x.shape[
            0
        ],
        x.shape[
            1
        ]
    )

    return x


# =====================================================================
# Candidate universe
# =====================================================================

def load_external_candidate_universe():
    if not GEO_STRINGENT_FILE.exists():
        raise FileNotFoundError(
            f"Missing stringent GEO validation table:\n{GEO_STRINGENT_FILE}"
        )

    d = pd.read_csv(
        GEO_STRINGENT_FILE
    )

    required = [
        "Gene",
        "Dual_FDR05_rho020"
    ]

    missing = [
        c
        for c in required
        if c not in d.columns
    ]

    if missing:
        raise ValueError(
            f"GEO stringent table missing columns: {missing}"
        )

    strong = d[
        d[
            "Dual_FDR05_rho020"
        ].astype(
            bool
        )
    ].copy()

    strong[
        "Gene"
    ] = strong[
        "Gene"
    ].map(
        clean_gene
    )

    log.info(
        "Primary externally replicated candidate universe: %d genes",
        len(
            strong
        )
    )

    exact_n = 0

    if "Exact_bridge_replication_rho030" in strong.columns:
        exact_n = int(
            strong[
                "Exact_bridge_replication_rho030"
            ].astype(
                bool
            ).sum()
        )

    log.info(
        "Of these, exact rho>=0.30 replication subset: %d",
        exact_n
    )

    return strong


# =====================================================================
# Correlation analysis
# =====================================================================

def pairwise_inverse_correlations(
    interactions,
    mirna_expr,
    rna_expr
):
    rows = []

    common_patients = sorted(
        set(
            mirna_expr.columns
        ).intersection(
            rna_expr.columns
        )
    )

    log.info(
        "Matched miRNA-RNA TCGA patients: %d",
        len(
            common_patients
        )
    )

    for _, row in interactions.iterrows():
        mimat = row[
            "MIMAT"
        ]

        gene = row[
            "Gene"
        ]

        if (
            mimat not in mirna_expr.index
            or
            gene not in rna_expr.index
        ):
            rows.append({
                **row.to_dict(),
                "Expression_pair_available": False,
                "Pair_N": 0,
                "miRNA_target_rho": np.nan,
                "miRNA_target_pvalue": np.nan
            })

            continue

        x = pd.to_numeric(
            mirna_expr.loc[
                mimat,
                common_patients
            ],
            errors="coerce"
        )

        y = pd.to_numeric(
            rna_expr.loc[
                gene,
                common_patients
            ],
            errors="coerce"
        )

        mask = (
            np.isfinite(
                x.values
            )
            &
            np.isfinite(
                y.values
            )
        )

        n = int(
            mask.sum()
        )

        if (
            n < MIN_PAIR_N
            or
            np.nanstd(
                x.values[
                    mask
                ]
            ) == 0
            or
            np.nanstd(
                y.values[
                    mask
                ]
            ) == 0
        ):
            rho = np.nan
            p = np.nan
        else:
            rho, p = spearmanr(
                x.values[
                    mask
                ],
                y.values[
                    mask
                ]
            )

        rows.append({
            **row.to_dict(),
            "Expression_pair_available": True,
            "Pair_N": n,
            "miRNA_target_rho": rho,
            "miRNA_target_pvalue": p
        })

    out = pd.DataFrame(
        rows
    )

    testable = out[
        "miRNA_target_pvalue"
    ].notna()

    out[
        "miRNA_target_FDR"
    ] = np.nan

    if testable.sum():
        out.loc[
            testable,
            "miRNA_target_FDR"
        ] = bh(
            out.loc[
                testable,
                "miRNA_target_pvalue"
            ]
        )

    out[
        "Inverse_expression"
    ] = (
        out[
            "miRNA_target_rho"
        ]
        <=
        MIN_PAIR_RHO
    )

    out[
        "Inverse_FDR05"
    ] = (
        out[
            "Inverse_expression"
        ]
        &
        (
            out[
                "miRNA_target_FDR"
            ]
            <
            FDR_THRESHOLD
        )
    )

    # Positive bridge/external candidate genes are most coherently repressed
    # by miRNAs that decrease as the Interface rises.
    out[
        "Regulatory_direction_coherent"
    ] = (
        out[
            "miRNA_Interface_rho"
        ]
        <
        0
    )

    out[
        "Primary_miRNA_gene_support"
    ] = (
        out[
            "Inverse_FDR05"
        ]
        &
        out[
            "Regulatory_direction_coherent"
        ]
    )

    out[
        "Strong_evidence_miRNA_gene_support"
    ] = (
        out[
            "Primary_miRNA_gene_support"
        ]
        &
        out[
            "Strong_experimental_evidence"
        ].astype(
            bool
        )
    )

    return out


# =====================================================================
# Gene-level summary
# =====================================================================

def aggregate_gene_level(
    pairs,
    candidate_meta
):
    rows = []

    candidate_meta = candidate_meta.drop_duplicates(
        "Gene"
    ).set_index(
        "Gene"
    )

    for gene in candidate_meta.index:
        g = pairs[
            pairs[
                "Gene"
            ]
            ==
            gene
        ].copy()

        targeted = len(
            g
        )

        testable = int(
            g[
                "miRNA_target_pvalue"
            ].notna().sum()
        ) if targeted else 0

        inverse = int(
            g[
                "Inverse_FDR05"
            ].fillna(
                False
            ).sum()
        ) if targeted else 0

        primary = int(
            g[
                "Primary_miRNA_gene_support"
            ].fillna(
                False
            ).sum()
        ) if targeted else 0

        strong = int(
            g[
                "Strong_evidence_miRNA_gene_support"
            ].fillna(
                False
            ).sum()
        ) if targeted else 0

        supported = g[
            g[
                "Primary_miRNA_gene_support"
            ].fillna(
                False
            )
        ].copy() if targeted else pd.DataFrame()

        if not supported.empty:
            best_idx = supported[
                "miRNA_target_rho"
            ].idxmin()

            best = supported.loc[
                best_idx
            ]

            best_rho = float(
                best[
                    "miRNA_target_rho"
                ]
            )

            best_fdr = float(
                best[
                    "miRNA_target_FDR"
                ]
            )

            best_mirna = str(
                best[
                    "Mature_miRNA"
                ]
            )

            support_mirnas = ";".join(
                sorted(
                    supported[
                        "Mature_miRNA"
                    ].dropna().astype(
                        str
                    ).unique()
                )
            )

            support_mimats = ";".join(
                sorted(
                    supported[
                        "MIMAT"
                    ].dropna().astype(
                        str
                    ).unique()
                )
            )

        else:
            best_rho = np.nan
            best_fdr = np.nan
            best_mirna = ""
            support_mirnas = ""
            support_mimats = ""

        meta = candidate_meta.loc[
            gene
        ]

        row = {
            "Gene": gene,
            "miRNA_targeted_in_miRTarBase": targeted > 0,
            "miRTarBase_HC_miRNA_target_count": targeted,
            "miRNA_RNA_pairs_testable": testable,
            "Inverse_FDR05_pair_count": inverse,
            "Primary_regulatory_pair_count": primary,
            "Strong_evidence_regulatory_pair_count": strong,
            "miRNA_gene_support": primary > 0,
            "miRNA_gene_support_strong_evidence": strong > 0,
            "Best_inverse_rho": best_rho,
            "Best_inverse_FDR": best_fdr,
            "Best_supporting_miRNA": best_mirna,
            "Supporting_mature_miRNAs": support_mirnas,
            "Supporting_MIMATs": support_mimats
        }

        for c in [
            "rho_Angio",
            "rho_EMT",
            "Min_dual_rho",
            "rho_Interface_LOO_safe",
            "Dual_FDR05_rho020",
            "Exact_bridge_replication_rho030",
            "Integrated_rank",
            "Integrated_rank_score",
            "Residual_Interface_rho"
        ]:
            if c in meta.index:
                row[
                    c
                ] = meta[
                    c
                ]

        rows.append(
            row
        )

    out = pd.DataFrame(
        rows
    )

    out = out.sort_values(
        [
            "miRNA_gene_support",
            "miRNA_gene_support_strong_evidence",
            "Primary_regulatory_pair_count",
            "Strong_evidence_regulatory_pair_count",
            "Integrated_rank"
        ],
        ascending=[
            False,
            False,
            False,
            False,
            True
        ]
    )

    return out


# =====================================================================
# Figure
# =====================================================================

def gene_support_figure(gene_summary):
    d = gene_summary[
        gene_summary[
            "miRNA_gene_support"
        ]
    ].copy()

    if d.empty:
        log.warning(
            "No genes met primary miRNA regulatory support; figure skipped."
        )

        return

    d = d.sort_values(
        [
            "Primary_regulatory_pair_count",
            "Integrated_rank"
        ],
        ascending=[
            False,
            True
        ]
    ).head(
        25
    )

    d = d.sort_values(
        "Primary_regulatory_pair_count",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(
            6.2,
            6.2
        )
    )

    ax.barh(
        d[
            "Gene"
        ],
        d[
            "Primary_regulatory_pair_count"
        ]
    )

    ax.set_xlabel(
        "Supported inverse miRNA–target interactions"
    )

    ax.set_ylabel(
        ""
    )

    ax.set_title(
        "miRNA regulatory support for externally replicated genes"
    )

    savefig(
        fig,
        "Figure_miRNA_gene_regulatory_support"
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
        "miRNA -> TARGET-GENE REGULATORY INTEGRATION"
    )

    log.info(
        "=" * 72
    )

    # -------------------------------------------------------------
    # Candidate universe + frozen miRNAs
    # -------------------------------------------------------------

    candidates = load_external_candidate_universe()

    hc = load_frozen_high_confidence_mirnas()

    # -------------------------------------------------------------
    # Reference databases
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # miRBase accession -> mature-name mapping
    # -------------------------------------------------------------
    # Preferred on restricted HPC/network environments:
    # use a pre-generated Bioconductor miRBaseConverter v22 mapping.
    # miRTarBase v10.0 is a 2025 resource, so v22-era mature names are
    # appropriate for target-name matching.
    if MIRBASE_MAPPING_FILE.exists() and MIRBASE_MAPPING_FILE.stat().st_size > 100:
        log.info(
            "Using existing MIMAT-name mapping: %s",
            MIRBASE_MAPPING_FILE
        )
        mirbase = load_mirbase_mapping_csv(
            MIRBASE_MAPPING_FILE
        )
    elif MIRBASE_FILE.exists() and MIRBASE_FILE.stat().st_size > 1000:
        log.info(
            "Using existing miRBase mature FASTA: %s",
            MIRBASE_FILE
        )
        mirbase = parse_mirbase_mature_fasta(
            MIRBASE_FILE
        )
    else:
        raise RuntimeError(
            "No miRBase mapping source is available.\n"
            "Preferred workaround:\n"
            "  Rscript make_mimat_mapping_v22.R "
            "tables/paper1_nature/mirna_interface_high_confidence.csv "
            "data_raw/mirna_targets/mimat_to_name_v22.csv\n"
            "Then rerun this Python script."
        )

    download_if_missing(
        MIRTARBASE_URL,
        MIRTARBASE_FILE
    )

    mirbase.to_csv(
        TABLES / "mirna_mimat_to_mature_name.csv",
        index=False
    )

    hc_named = hc.merge(
        mirbase,
        on="MIMAT",
        how="left"
    )

    hc_named[
        "miRBase_name_mapped"
    ] = hc_named[
        "Mature_miRNA"
    ].notna()

    hc_named.to_csv(
        TABLES / "mirna_high_confidence_with_names.csv",
        index=False
    )

    log.info(
        "High-confidence miRNAs mapped to mature names: %d/%d",
        int(
            hc_named[
                "miRBase_name_mapped"
            ].sum()
        ),
        len(
            hc_named
        )
    )

    mirtar = load_mirtarbase(
        MIRTARBASE_FILE
    )

    hc_named[
        "miRNA_key"
    ] = hc_named[
        "Mature_miRNA"
    ].map(
        normalize_mirna_name
    )

    candidate_genes = set(
        candidates[
            "Gene"
        ]
    )

    hc_keys = set(
        hc_named[
            "miRNA_key"
        ].dropna()
    )

    target_hits = mirtar[
        mirtar[
            "miRNA_key"
        ].isin(
            hc_keys
        )
        &
        mirtar[
            "Gene"
        ].isin(
            candidate_genes
        )
    ].copy()

    target_hits = target_hits.merge(
        hc_named[
            [
                "MIMAT",
                "Mature_miRNA",
                "miRNA_key",
                "miRNA_Interface_rho",
                "miRNA_Interface_FDR"
            ]
        ],
        on=[
            "Mature_miRNA",
            "miRNA_key"
        ],
        how="inner"
    )

    # Collapse repeated publications/experiments to a unique miRNA-gene pair
    # while preserving evidence indicators and IDs.
    pair_rows = []

    for (
        mimat,
        mature,
        key,
        gene
    ), g in target_hits.groupby(
        [
            "MIMAT",
            "Mature_miRNA",
            "miRNA_key",
            "Gene"
        ],
        dropna=False
    ):
        pair_rows.append({
            "MIMAT": mimat,
            "Mature_miRNA": mature,
            "miRNA_key": key,
            "Gene": gene,
            "miRNA_Interface_rho": pd.to_numeric(
                g[
                    "miRNA_Interface_rho"
                ],
                errors="coerce"
            ).iloc[
                0
            ],
            "miRNA_Interface_FDR": pd.to_numeric(
                g[
                    "miRNA_Interface_FDR"
                ],
                errors="coerce"
            ).iloc[
                0
            ],
            "Strong_experimental_evidence": bool(
                g[
                    "Strong_experimental_evidence"
                ].astype(
                    bool
                ).any()
            ),
            "miRTarBase_record_count": len(
                g
            ),
            "Experiments": "; ".join(
                sorted(
                    set(
                        g[
                            "Experiments"
                        ].dropna().astype(
                            str
                        )
                    )
                )
            ),
            "Support_type": "; ".join(
                sorted(
                    set(
                        g[
                            "Support_type"
                        ].dropna().astype(
                            str
                        )
                    )
                )
            ),
            "PMIDs": ";".join(
                sorted(
                    set(
                        g[
                            "PMID"
                        ].dropna().astype(
                            str
                        )
                    )
                )
            )
        })

    interactions = pd.DataFrame(
        pair_rows
    )

    interactions.to_csv(
        TABLES / "mirna_mirtarbase_candidate_interactions.csv",
        index=False
    )

    log.info(
        "Unique HC-miRNA -> candidate target pairs from miRTarBase: %d",
        len(
            interactions
        )
    )

    # -------------------------------------------------------------
    # TCGA inverse-expression testing
    # -------------------------------------------------------------

    mirna_expr = load_mirna_expression()

    rna_expr = load_rna_expression()

    if interactions.empty:
        raise RuntimeError(
            "No high-confidence miRNA -> externally replicated candidate "
            "interactions were found in miRTarBase."
        )

    pairs = pairwise_inverse_correlations(
        interactions,
        mirna_expr,
        rna_expr
    )

    pairs.to_csv(
        TABLES / "mirna_target_pair_correlations.csv",
        index=False
    )

    supported_pairs = pairs[
        pairs[
            "Primary_miRNA_gene_support"
        ]
    ].copy()

    supported_pairs.to_csv(
        TABLES / "mirna_target_pair_regulatory_support.csv",
        index=False
    )

    # -------------------------------------------------------------
    # Gene-level support
    # -------------------------------------------------------------

    gene_summary = aggregate_gene_level(
        pairs,
        candidates
    )

    gene_summary.to_csv(
        TABLES / "mirna_gene_level_summary.csv",
        index=False
    )

    supported_genes = gene_summary[
        gene_summary[
            "miRNA_gene_support"
        ]
    ].copy()

    supported_genes.to_csv(
        TABLES / "mirna_gene_level_supported.csv",
        index=False
    )

    gene_support_figure(
        gene_summary
    )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    summary = pd.DataFrame([
        {
            "High_confidence_Interface_miRNAs": len(
                hc
            ),
            "High_confidence_miRNAs_mapped_to_miRBase_name": int(
                hc_named[
                    "miRBase_name_mapped"
                ].sum()
            ),
            "Externally_replicated_candidate_genes_rho020": len(
                candidates
            ),
            "miRTarBase_unique_candidate_pairs": len(
                interactions
            ),
            "Expression_testable_pairs": int(
                pairs[
                    "miRNA_target_pvalue"
                ].notna().sum()
            ),
            "Inverse_pairs_FDR05_rho_le_minus020": int(
                pairs[
                    "Inverse_FDR05"
                ].sum()
            ),
            "Direction_coherent_regulatory_pairs": int(
                pairs[
                    "Primary_miRNA_gene_support"
                ].sum()
            ),
            "Strong_experimental_regulatory_pairs": int(
                pairs[
                    "Strong_evidence_miRNA_gene_support"
                ].sum()
            ),
            "Genes_with_primary_miRNA_support": int(
                gene_summary[
                    "miRNA_gene_support"
                ].sum()
            ),
            "Genes_with_strong_evidence_miRNA_support": int(
                gene_summary[
                    "miRNA_gene_support_strong_evidence"
                ].sum()
            ),
            "Pair_minimum_N": MIN_PAIR_N,
            "Pair_rho_threshold": MIN_PAIR_RHO,
            "Pair_FDR_threshold": FDR_THRESHOLD
        }
    ])

    summary.to_csv(
        TABLES / "mirna_target_integration_summary.csv",
        index=False
    )

    log.info(
        "=" * 72
    )

    log.info(
        "miRNA TARGET INTEGRATION COMPLETE"
    )

    log.info(
        "=" * 72
    )

    log.info(
        "Frozen high-confidence miRNAs: %d",
        len(
            hc
        )
    )

    log.info(
        "MIMAT -> mature-name mapping: %d/%d",
        int(
            hc_named[
                "miRBase_name_mapped"
            ].sum()
        ),
        len(
            hc
        )
    )

    log.info(
        "miRTarBase HC-miRNA/candidate pairs: %d",
        len(
            interactions
        )
    )

    log.info(
        "Expression-testable pairs: %d",
        int(
            pairs[
                "miRNA_target_pvalue"
            ].notna().sum()
        )
    )

    log.info(
        "Inverse pairs FDR<0.05 and rho<=%.2f: %d",
        MIN_PAIR_RHO,
        int(
            pairs[
                "Inverse_FDR05"
            ].sum()
        )
    )

    log.info(
        "Direction-coherent regulatory pairs: %d",
        int(
            pairs[
                "Primary_miRNA_gene_support"
            ].sum()
        )
    )

    log.info(
        "Genes with primary miRNA support: %d/%d",
        int(
            gene_summary[
                "miRNA_gene_support"
            ].sum()
        ),
        len(
            gene_summary
        )
    )

    log.info(
        "Genes with strong experimental miRNA support: %d",
        int(
            gene_summary[
                "miRNA_gene_support_strong_evidence"
            ].sum()
        )
    )

    log.info(
        "Review: %s",
        TABLES / "mirna_target_integration_summary.csv"
    )


if __name__ == "__main__":
    main()
