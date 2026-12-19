#!/usr/bin/env python3
"""
OSCC Paper 1 — External validation in GSE30784 v3

Dataset
-------
GSE30784 / GPL570 (Affymetrix Human Genome U133 Plus 2.0 Array)
Processed sample values are gcRMA-normalized in GEO.

Primary validation goals
------------------------
1. Reproduce Angiogenesis–EMT coupling in independent OSCC samples.
2. Recalculate the same Angiogenesis and EMT program scores used in TCGA.
3. Build the same non-circular Interface score:
       zscore((Angiogenesis_score + EMT_score) / 2)
4. Validate the 308 multiomics + TME-robust candidate genes by testing
   gene expression vs external Interface score.
5. Report probe->gene mapping and sample-classification QC explicitly.

Important
---------
- This script uses the SAME rank_score() function from paper1_master.py.
- It extracts the Angiogenesis and EMT gene lists from program_scores()
  in paper1_master.py using Python AST inspection.
- If those exact signatures cannot be found, the script STOPS rather than
  silently substituting a different gene set.
- Multiple GPL570 probes per gene are collapsed by median.
- Candidate-gene validation is secondary and BH-FDR controlled.

Outputs
-------
tables/paper1_nature/
    GSE30784_sample_metadata.csv
    GSE30784_signature_genes.csv
    GSE30784_probe_annotation_qc.csv
    GSE30784_program_scores.csv
    GSE30784_coupling_summary.csv
    GSE30784_candidate_validation.csv
    GSE30784_candidate_validation_FDR05.csv
    GSE30784_validation_summary.csv

figures/paper1_nature/
    Figure_GSE30784_Angio_EMT_coupling.png/pdf
    Figure_GSE30784_top_candidate_validation.png/pdf
"""

from pathlib import Path
import ast
import gzip
import importlib.util
import logging
import re
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, mannwhitneyu
from statsmodels.stats.multitest import multipletests


# =====================================================================
# Paths / settings
# =====================================================================

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

MASTER = ROOT / "src" / "paper1" / "paper1_master.py"
CANDIDATE_FILE = ROOT / "tables" / "paper1_nature" / "multiomics_TME_robust_candidates.csv"

RAW = ROOT / "data_raw" / "geo" / "GSE30784"
RAW.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = RAW / "GSE30784_series_matrix.txt.gz"
GPL_FILE = RAW / "GPL570.annot.gz"

TABLES = ROOT / "tables" / "paper1_nature"
FIGURES = ROOT / "figures" / "paper1_nature"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE30nnn/"
    "GSE30784/matrix/GSE30784_series_matrix.txt.gz"
)

GPL_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/"
    "GPL570/annot/GPL570.annot.gz"
)

MIN_OSCC_N = 50
MIN_GENE_N = 50
FDR_THRESHOLD = 0.05
VALIDATION_RHO = 0.20

log = logging.getLogger("GSE30784_validation")

if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =====================================================================
# Style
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

def download_if_missing(url, dest):
    if dest.exists() and dest.stat().st_size > 1000:
        log.info(
            "Using existing file: %s",
            dest
        )
        return

    log.info(
        "Downloading %s",
        url
    )

    try:
        urllib.request.urlretrieve(
            url,
            dest
        )
    except Exception as e:
        if dest.exists():
            try:
                dest.unlink()
            except Exception:
                pass

        raise RuntimeError(
            f"Download failed for {url}\n"
            f"If HiPerGator blocks network access, download the file "
            f"manually and place it at:\n{dest}\n"
            f"Original error: {e}"
        )

    log.info(
        "Downloaded: %s (%0.1f MB)",
        dest,
        dest.stat().st_size / 1e6
    )


def clean_gene(x):
    s = str(x).strip()

    if "|" in s:
        s = s.split("|", 1)[0]

    return s.upper().strip()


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


def zscore(s):
    x = pd.to_numeric(
        s,
        errors="coerce"
    )

    sd = x.std(
        ddof=0
    )

    if (
        not np.isfinite(sd)
        or
        sd == 0
    ):
        raise ValueError(
            "Cannot z-score a constant/invalid score."
        )

    return (
        x - x.mean()
    ) / sd


# =====================================================================
# Import TCGA master methods
# =====================================================================

def import_master():
    if not MASTER.exists():
        raise FileNotFoundError(
            f"Missing master pipeline: {MASTER}"
        )

    spec = importlib.util.spec_from_file_location(
        "paper1_master_external_validation",
        MASTER
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    if not hasattr(
        module,
        "rank_score"
    ):
        raise AttributeError(
            "paper1_master.py does not expose rank_score(). "
            "External validation must use the same scoring function."
        )

    return module


def literal_string_list(node):
    """
    Return a string list if node is a literal list/tuple/set of strings.
    """
    if isinstance(
        node,
        (
            ast.List,
            ast.Tuple,
            ast.Set
        )
    ):
        vals = []

        for elt in node.elts:
            if isinstance(
                elt,
                ast.Constant
            ) and isinstance(
                elt.value,
                str
            ):
                vals.append(
                    elt.value
                )
            else:
                return None

        return vals

    return None


def assignment_name(node):
    if isinstance(
        node,
        ast.Assign
    ):
        if len(
            node.targets
        ) != 1:
            return None

        target = node.targets[0]

        if isinstance(
            target,
            ast.Name
        ):
            return target.id

    if isinstance(
        node,
        ast.AnnAssign
    ):
        if isinstance(
            node.target,
            ast.Name
        ):
            return node.target.id

    return None


def extract_signatures_from_master():
    """
    Find literal Angio/EMT gene lists in paper1_master.py.

    We prioritize assignments inside program_scores(), then globals.
    We explicitly stop if a unique Angio and EMT list cannot be resolved.
    """
    source = MASTER.read_text(
        encoding="utf-8"
    )

    tree = ast.parse(
        source
    )

    candidate_records = []

    def record_assignments(nodes, scope):
        for node in nodes:
            if isinstance(
                node,
                (
                    ast.Assign,
                    ast.AnnAssign
                )
            ):
                name = assignment_name(
                    node
                )

                if name is None:
                    continue

                value = (
                    node.value
                    if hasattr(
                        node,
                        "value"
                    )
                    else None
                )

                vals = literal_string_list(
                    value
                )

                if (
                    vals is not None
                    and
                    3 <= len(vals) <= 500
                ):
                    candidate_records.append({
                        "scope": scope,
                        "name": name,
                        "values": vals
                    })

    # First, inspect program_scores function.
    for node in tree.body:
        if isinstance(
            node,
            ast.FunctionDef
        ) and node.name == "program_scores":
            record_assignments(
                ast.walk(
                    node
                ),
                "program_scores"
            )

    # Then inspect globals.
    record_assignments(
        tree.body,
        "global"
    )

    def pick(kind):
        hits = []

        for rec in candidate_records:
            name = rec[
                "name"
            ].upper()

            if kind == "ANGIO":
                matched = (
                    "ANGIO" in name
                    or
                    "ANGIOGEN" in name
                )
            else:
                matched = (
                    "EMT" in name
                    and
                    "INTERFACE" not in name
                )

            if matched:
                score = 0

                if rec[
                    "scope"
                ] == "program_scores":
                    score += 100

                if "GENE" in name:
                    score += 20

                if "SCORE" not in name:
                    score += 10

                score += min(
                    len(
                        rec["values"]
                    ),
                    50
                ) / 100

                hits.append(
                    (
                        score,
                        rec
                    )
                )

        if not hits:
            return None

        hits = sorted(
            hits,
            key=lambda x: x[0],
            reverse=True
        )

        return hits[0][1]

    angio = pick(
        "ANGIO"
    )

    emt = pick(
        "EMT"
    )

    if angio is None or emt is None:
        diagnostic = "\n".join(
            [
                f"{x['scope']}::{x['name']} -> {len(x['values'])} strings"
                for x in candidate_records
            ]
        )

        raise RuntimeError(
            "Could not uniquely extract the Angiogenesis and EMT gene "
            "signatures from paper1_master.py.\n"
            "I will not substitute a different signature silently.\n\n"
            "Literal-list assignments detected:\n"
            f"{diagnostic}"
        )

    angio_genes = sorted(
        {
            clean_gene(g)
            for g in angio[
                "values"
            ]
        }
    )

    emt_genes = sorted(
        {
            clean_gene(g)
            for g in emt[
                "values"
            ]
        }
    )

    log.info(
        "Extracted Angiogenesis signature: %s | n=%d",
        angio[
            "name"
        ],
        len(
            angio_genes
        )
    )

    log.info(
        "Extracted EMT signature: %s | n=%d",
        emt[
            "name"
        ],
        len(
            emt_genes
        )
    )

    sig = pd.DataFrame(
        [
            {
                "Program": "Angiogenesis",
                "Master_variable": angio["name"],
                "N_genes": len(angio_genes),
                "Genes": ";".join(angio_genes)
            },
            {
                "Program": "EMT",
                "Master_variable": emt["name"],
                "N_genes": len(emt_genes),
                "Genes": ";".join(emt_genes)
            }
        ]
    )

    sig.to_csv(
        TABLES / "GSE30784_signature_genes.csv",
        index=False
    )

    return angio_genes, emt_genes


# =====================================================================
# GEO matrix / metadata
# =====================================================================

def strip_geo_value(x):
    s = str(
        x
    ).strip()

    if (
        len(s) >= 2
        and
        s[0] == '"'
        and
        s[-1] == '"'
    ):
        s = s[
            1:-1
        ]

    return s


def read_geo_metadata(matrix_file):
    """
    Parse !Sample_* records from the GEO series matrix.
    Repeated characteristics lines are concatenated.
    """
    metadata = {}

    with gzip.open(
        matrix_file,
        "rt",
        encoding="utf-8",
        errors="replace"
    ) as fh:
        for line in fh:
            if line.startswith(
                "!series_matrix_table_begin"
            ):
                break

            if not line.startswith(
                "!Sample_"
            ):
                continue

            fields = line.rstrip(
                "\n"
            ).split(
                "\t"
            )

            key = fields[0].lstrip(
                "!"
            )

            vals = [
                strip_geo_value(x)
                for x in fields[1:]
            ]

            metadata.setdefault(
                key,
                []
            ).append(
                vals
            )

    if "Sample_geo_accession" not in metadata:
        raise ValueError(
            "Series matrix metadata lacks !Sample_geo_accession."
        )

    gsm = metadata[
        "Sample_geo_accession"
    ][0]

    out = pd.DataFrame({
        "GSM": gsm
    })

    for key, groups in metadata.items():
        if key == "Sample_geo_accession":
            continue

        # Some Sample_characteristics_ch1 records are repeated.
        if len(groups) == 1:
            vals = groups[0]
        else:
            vals = []

            for i in range(
                len(gsm)
            ):
                pieces = []

                for group in groups:
                    if i < len(group):
                        val = group[i]

                        if val:
                            pieces.append(
                                val
                            )

                vals.append(
                    " | ".join(
                        pieces
                    )
                )

        if len(vals) == len(gsm):
            out[
                key
            ] = vals

    return out


def classify_sample(row):
    pieces = []

    for c in row.index:
        if c == "GSM":
            continue

        val = str(
            row[c]
        )

        if val.lower() != "nan":
            pieces.append(
                val
            )

    text = " | ".join(
        pieces
    ).lower()

    # Explicit status tags have priority.
    if re.search(
        r"status\s*:\s*(oscc|cancer|tumou?r|squamous)",
        text
    ):
        return "OSCC"

    if re.search(
        r"status\s*:\s*dysplasia",
        text
    ):
        return "Dysplasia"

    if re.search(
        r"status\s*:\s*(normal|control)",
        text
    ):
        return "Normal"

    # Description/source fallbacks.
    if (
        "oral squamous cell carcinoma" in text
        or
        "oscc tissue" in text
        or
        "oral cancer tissue" in text
    ):
        return "OSCC"

    if "dysplasia" in text:
        return "Dysplasia"

    if (
        "normal oral" in text
        or
        "control oral" in text
        or
        "normal tissue" in text
    ):
        return "Normal"

    return "Unknown"


def load_series_matrix(matrix_file):
    """
    Read the processed gcRMA matrix: probes x samples.
    """
    expr = pd.read_csv(
        matrix_file,
        sep="\t",
        comment="!",
        compression="gzip",
        index_col=0,
        low_memory=False
    )

    expr.index = [
        strip_geo_value(x)
        for x in expr.index
    ]

    expr.columns = [
        strip_geo_value(x)
        for x in expr.columns
    ]

    expr = expr.apply(
        pd.to_numeric,
        errors="coerce"
    )

    log.info(
        "GSE30784 matrix: %d probes x %d samples",
        expr.shape[0],
        expr.shape[1]
    )

    return expr


# =====================================================================
# GPL570 probe mapping
# =====================================================================

def load_gpl_annotation(gpl_file):
    """
    Robustly parse GEO GPL570.annot.gz.

    GEO annotation files begin with a metadata preamble containing
    single-field lines, followed by the real tab-delimited table.
    We first locate the true annotation header, then let pandas parse
    starting from that line.
    """
    header_index = None

    with gzip.open(
        gpl_file,
        "rt",
        encoding="utf-8",
        errors="replace"
    ) as fh:
        for i, line in enumerate(fh):
            fields = line.rstrip("\n").split("\t")

            normalized = [
                str(x).strip().lower()
                for x in fields
            ]

            has_id = (
                len(normalized) >= 2
                and
                normalized[0] in {
                    "id",
                    "id_ref"
                }
            )

            has_gene_symbol = any(
                (
                    x == "gene symbol"
                    or
                    x == "gene_symbol"
                    or
                    "gene symbol" in x
                )
                for x in normalized
            )

            if has_id and has_gene_symbol:
                header_index = i
                break

    if header_index is None:
        preview = []

        with gzip.open(
            gpl_file,
            "rt",
            encoding="utf-8",
            errors="replace"
        ) as fh:
            for _, line in zip(
                range(60),
                fh
            ):
                preview.append(
                    line.rstrip("\n")
                )

        raise ValueError(
            "Could not locate the GPL570 annotation table header.\n"
            "First 60 lines were:\n"
            +
            "\n".join(
                preview
            )
        )

    log.info(
        "GPL570 annotation table header found at gzip line %d",
        header_index + 1
    )

    gpl = pd.read_csv(
        gpl_file,
        sep="\t",
        compression="gzip",
        skiprows=header_index,
        dtype=str,
        low_memory=False
    )

    if gpl.empty:
        raise ValueError(
            "GPL570 annotation parsed as empty."
        )

    first_col = gpl.columns[0]

    gpl = gpl[
        ~gpl[
            first_col
        ].astype(
            str
        ).str.startswith(
            "!"
        )
    ].copy()

    id_col = None
    gene_col = None

    for c in gpl.columns:
        cl = str(
            c
        ).lower().strip()

        if (
            cl in {
                "id",
                "id_ref"
            }
            and
            id_col is None
        ):
            id_col = c

        if (
            (
                "gene symbol" in cl
                or
                cl == "gene_symbol"
            )
            and
            gene_col is None
        ):
            gene_col = c

    if id_col is None:
        id_col = gpl.columns[0]

    if gene_col is None:
        possible = [
            c
            for c in gpl.columns
            if (
                "symbol" in str(
                    c
                ).lower()
                and
                "unigene" not in str(
                    c
                ).lower()
            )
        ]

        if possible:
            gene_col = possible[0]

    if gene_col is None:
        raise ValueError(
            "Could not identify Gene Symbol column in GPL570 annotation.\n"
            f"Columns: {list(gpl.columns)}"
        )

    log.info(
        "GPL570 annotation columns: probe=%s | gene=%s",
        id_col,
        gene_col
    )

    mapping = gpl[
        [
            id_col,
            gene_col
        ]
    ].copy()

    mapping.columns = [
        "Probe",
        "Gene_raw"
    ]

    mapping = mapping.dropna()

    def split_symbols(s):
        s = str(
            s
        ).strip()

        if (
            not s
            or
            s.upper() in {
                "---",
                "NA",
                "NAN"
            }
        ):
            return []

        parts = re.split(
            r"\s*///\s*|\s*//\s*|[;,|]",
            s
        )

        genes = []

        for p in parts:
            p = clean_gene(
                p
            )

            if (
                p
                and
                p not in {
                    "---",
                    "NA",
                    "NAN"
                }
                and
                re.match(
                    r"^[A-Z0-9][A-Z0-9._-]*$",
                    p
                )
            ):
                genes.append(
                    p
                )

        return sorted(
            set(
                genes
            )
        )

    mapping[
        "Gene"
    ] = mapping[
        "Gene_raw"
    ].map(
        split_symbols
    )

    mapping = mapping.explode(
        "Gene"
    )

    mapping = mapping.dropna(
        subset=[
            "Gene"
        ]
    )

    mapping[
        "Probe"
    ] = mapping[
        "Probe"
    ].astype(
        str
    ).str.strip()

    mapping = mapping[
        [
            "Probe",
            "Gene"
        ]
    ].drop_duplicates()

    log.info(
        "GPL570 mapping: %d probe-gene links | %d genes",
        len(
            mapping
        ),
        mapping[
            "Gene"
        ].nunique()
    )

    return mapping


def collapse_probes_to_genes(expr, mapping):
    common = mapping[
        mapping["Probe"].isin(
            expr.index
        )
    ].copy()

    if common.empty:
        raise ValueError(
            "No GPL570 probes overlap expression matrix."
        )

    x = expr.loc[
        common["Probe"].unique()
    ].copy()

    # Join by probe then duplicate rows for probes annotated to >1 symbol.
    temp = (
        common
        .merge(
            x.reset_index().rename(
                columns={
                    x.index.name
                    if x.index.name is not None
                    else "index": "Probe"
                }
            ),
            on="Probe",
            how="inner"
        )
    )

    sample_cols = [
        c
        for c in temp.columns
        if c not in {
            "Probe",
            "Gene"
        }
    ]

    gene_expr = (
        temp
        .groupby(
            "Gene"
        )[
            sample_cols
        ]
        .median(
            numeric_only=True
        )
    )

    gene_expr = gene_expr.loc[
        gene_expr.index.notna()
    ]

    log.info(
        "Gene-level GEO matrix: %d genes x %d samples",
        gene_expr.shape[0],
        gene_expr.shape[1]
    )

    qc = pd.DataFrame([
        {
            "Expression_probes": expr.shape[0],
            "Expression_samples": expr.shape[1],
            "Annotated_probe_gene_links": len(mapping),
            "Expression_probes_with_annotation": common["Probe"].nunique(),
            "Unique_annotated_genes_in_expression": gene_expr.shape[0]
        }
    ])

    qc.to_csv(
        TABLES / "GSE30784_probe_annotation_qc.csv",
        index=False
    )

    return gene_expr


# =====================================================================
# Same TCGA scoring in GEO
# =====================================================================

def apply_master_rank_score(
    master,
    gene_expr,
    genes
):
    present = [
        g
        for g in genes
        if g in gene_expr.index
    ]

    missing = sorted(
        set(
            genes
        )
        -
        set(
            present
        )
    )

    if len(
        present
    ) < 3:
        raise ValueError(
            f"Only {len(present)} signature genes mapped in GSE30784."
        )

    log.info(
        "Signature mapping: %d/%d present",
        len(
            present
        ),
        len(
            genes
        )
    )

    result = master.rank_score(
        gene_expr,
        present
    )

    # Accommodate master helper returning either Series or (Series, genes).
    if isinstance(
        result,
        tuple
    ):
        score = result[0]
    else:
        score = result

    if not isinstance(
        score,
        pd.Series
    ):
        score = pd.Series(
            np.asarray(
                score
            ).ravel(),
            index=gene_expr.columns
        )

    # Make sure sample IDs are the index.
    if len(
        score
    ) != gene_expr.shape[1]:
        raise ValueError(
            "paper1_master.rank_score returned an unexpected length."
        )

    if not set(
        score.index
    ).intersection(
        gene_expr.columns
    ):
        score.index = gene_expr.columns

    score = score.reindex(
        gene_expr.columns
    )

    return score, present, missing


# =====================================================================
# Candidate validation
# =====================================================================

def _corr_gene_to_score(x, score):
    common = x.index.intersection(
        score.dropna().index
    )

    xx = pd.to_numeric(
        x.loc[common],
        errors="coerce"
    )

    yy = pd.to_numeric(
        score.loc[common],
        errors="coerce"
    )

    mask = (
        np.isfinite(
            xx.values
        )
        &
        np.isfinite(
            yy.values
        )
    )

    n = int(
        mask.sum()
    )

    if (
        n < MIN_GENE_N
        or
        np.nanstd(
            xx.values[
                mask
            ]
        ) == 0
        or
        np.nanstd(
            yy.values[
                mask
            ]
        ) == 0
    ):
        return n, np.nan, np.nan

    rho, p = spearmanr(
        xx.values[
            mask
        ],
        yy.values[
            mask
        ]
    )

    return n, float(rho), float(p)


def candidate_validation_stringent(
    master,
    oscc_expr,
    scores,
    angio_genes,
    emt_genes
):
    """
    External candidate validation using the same dual-program logic as
    discovery.

    Primary external criteria:
      1) positive association with Angiogenesis
      2) positive association with EMT
      3) BH-FDR < 0.05 for BOTH programs

    Two effect-size tiers are reported:
      - strong replication: min(rho_Angio, rho_EMT) >= 0.20
      - exact discovery-effect replication: both rho >= 0.30

    Circularity protection:
    If a candidate gene is itself a member of the Angiogenesis or EMT
    signature, that program score is recalculated after removing that
    gene (leave-one-gene-out, LOO) before correlation testing. The LOO
    program scores are also used to construct the gene-specific Interface.
    """
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Missing candidate file: {CANDIDATE_FILE}"
        )

    candidates = pd.read_csv(
        CANDIDATE_FILE
    )

    if "Gene" not in candidates.columns:
        raise ValueError(
            "Candidate file lacks Gene column."
        )

    candidates[
        "Gene"
    ] = candidates[
        "Gene"
    ].map(
        clean_gene
    )

    candidates = candidates.drop_duplicates(
        "Gene"
    )

    angio_set = set(
        angio_genes
    )

    emt_set = set(
        emt_genes
    )

    # Cache LOO program scores so each overlapping gene is recalculated once.
    angio_loo_cache = {}
    emt_loo_cache = {}

    rows = []

    for _, meta in candidates.iterrows():
        gene = meta[
            "Gene"
        ]

        overlap_angio = gene in angio_set
        overlap_emt = gene in emt_set
        overlap_any = overlap_angio or overlap_emt

        if gene not in oscc_expr.index:
            rows.append({
                "Gene": gene,
                "Mapped_in_GSE30784": False,
                "Signature_overlap": overlap_any,
                "Angio_signature_overlap": overlap_angio,
                "EMT_signature_overlap": overlap_emt,
                "LOO_applied": False,
                "N_Angio": 0,
                "N_EMT": 0,
                "N_Interface": 0,
                "rho_Angio": np.nan,
                "p_Angio": np.nan,
                "rho_EMT": np.nan,
                "p_EMT": np.nan,
                "rho_Interface_LOO_safe": np.nan,
                "p_Interface_LOO_safe": np.nan
            })

            continue

        x = pd.to_numeric(
            oscc_expr.loc[
                gene
            ],
            errors="coerce"
        )

        # ---------------------------------------------------------
        # Leave-one-out program scores when candidate is a member
        # of the score-defining signature.
        # ---------------------------------------------------------
        if overlap_angio:
            if gene not in angio_loo_cache:
                reduced = [
                    g
                    for g in angio_genes
                    if g != gene
                ]

                loo_score, _, _ = apply_master_rank_score(
                    master,
                    oscc_expr,
                    reduced
                )

                angio_loo_cache[
                    gene
                ] = loo_score.reindex(
                    oscc_expr.columns
                )

            angio_score = angio_loo_cache[
                gene
            ]

        else:
            angio_score = scores[
                "Angiogenesis_score"
            ].reindex(
                oscc_expr.columns
            )

        if overlap_emt:
            if gene not in emt_loo_cache:
                reduced = [
                    g
                    for g in emt_genes
                    if g != gene
                ]

                loo_score, _, _ = apply_master_rank_score(
                    master,
                    oscc_expr,
                    reduced
                )

                emt_loo_cache[
                    gene
                ] = loo_score.reindex(
                    oscc_expr.columns
                )

            emt_score = emt_loo_cache[
                gene
            ]

        else:
            emt_score = scores[
                "EMT_score"
            ].reindex(
                oscc_expr.columns
            )

        interface_score = zscore(
            (
                angio_score
                +
                emt_score
            )
            /
            2.0
        )

        n_a, rho_a, p_a = _corr_gene_to_score(
            x,
            angio_score
        )

        n_e, rho_e, p_e = _corr_gene_to_score(
            x,
            emt_score
        )

        n_i, rho_i, p_i = _corr_gene_to_score(
            x,
            interface_score
        )

        rows.append({
            "Gene": gene,
            "Mapped_in_GSE30784": True,
            "Signature_overlap": overlap_any,
            "Angio_signature_overlap": overlap_angio,
            "EMT_signature_overlap": overlap_emt,
            "LOO_applied": overlap_any,
            "N_Angio": n_a,
            "N_EMT": n_e,
            "N_Interface": n_i,
            "rho_Angio": rho_a,
            "p_Angio": p_a,
            "rho_EMT": rho_e,
            "p_EMT": p_e,
            "rho_Interface_LOO_safe": rho_i,
            "p_Interface_LOO_safe": p_i
        })

    out = pd.DataFrame(
        rows
    )

    for pcol, fdrcol in [
        (
            "p_Angio",
            "FDR_Angio"
        ),
        (
            "p_EMT",
            "FDR_EMT"
        ),
        (
            "p_Interface_LOO_safe",
            "FDR_Interface_LOO_safe"
        )
    ]:
        out[
            fdrcol
        ] = np.nan

        good = (
            out[
                "Mapped_in_GSE30784"
            ]
            &
            out[
                pcol
            ].notna()
        )

        if good.sum():
            out.loc[
                good,
                fdrcol
            ] = bh(
                out.loc[
                    good,
                    pcol
                ]
            )

    out[
        "Direction_concordant_dual"
    ] = (
        (
            out[
                "rho_Angio"
            ]
            >
            0
        )
        &
        (
            out[
                "rho_EMT"
            ]
            >
            0
        )
    )

    out[
        "Min_dual_rho"
    ] = out[
        [
            "rho_Angio",
            "rho_EMT"
        ]
    ].min(
        axis=1
    )

    out[
        "Dual_FDR05"
    ] = (
        out[
            "Mapped_in_GSE30784"
        ]
        &
        out[
            "Direction_concordant_dual"
        ]
        &
        (
            out[
                "FDR_Angio"
            ]
            <
            FDR_THRESHOLD
        )
        &
        (
            out[
                "FDR_EMT"
            ]
            <
            FDR_THRESHOLD
        )
    )

    out[
        "Dual_FDR05_rho020"
    ] = (
        out[
            "Dual_FDR05"
        ]
        &
        (
            out[
                "Min_dual_rho"
            ]
            >=
            0.20
        )
    )

    out[
        "Exact_bridge_replication_rho030"
    ] = (
        out[
            "Dual_FDR05"
        ]
        &
        (
            out[
                "Min_dual_rho"
            ]
            >=
            0.30
        )
    )

    out[
        "Interface_FDR05_LOO_safe"
    ] = (
        out[
            "Mapped_in_GSE30784"
        ]
        &
        (
            out[
                "rho_Interface_LOO_safe"
            ]
            >
            0
        )
        &
        (
            out[
                "FDR_Interface_LOO_safe"
            ]
            <
            FDR_THRESHOLD
        )
    )

    # Merge TCGA prioritization information.
    meta_cols = [
        c
        for c in [
            "Gene",
            "Bridge_score",
            "CNV_expression_rho",
            "Methylation_best_abs_rho",
            "Residual_Interface_rho",
            "Evidence_layers",
            "Integrated_rank_score",
            "Integrated_rank"
        ]
        if c in candidates.columns
    ]

    out = out.merge(
        candidates[
            meta_cols
        ],
        on="Gene",
        how="left"
    )

    out = out.sort_values(
        [
            "Exact_bridge_replication_rho030",
            "Dual_FDR05_rho020",
            "Dual_FDR05",
            "Min_dual_rho",
            "Integrated_rank_score"
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False
        ]
    )

    return out


def tumor_normal_effect_analysis(
    master,
    gene_expr,
    oscc_samples,
    normal_samples,
    angio_genes,
    emt_genes
):
    """
    Quantify tumor-vs-normal differences with direction and effect size.
    Rank-biserial correlation is calculated from the Mann-Whitney U
    statistic; positive values mean higher scores in OSCC.
    """
    if (
        len(
            oscc_samples
        )
        <
        10
        or
        len(
            normal_samples
        )
        <
        10
    ):
        return pd.DataFrame()

    combined_samples = (
        oscc_samples
        +
        normal_samples
    )

    combined = gene_expr[
        combined_samples
    ]

    a_all, _, _ = apply_master_rank_score(
        master,
        combined,
        angio_genes
    )

    e_all, _, _ = apply_master_rank_score(
        master,
        combined,
        emt_genes
    )

    i_all = zscore(
        (
            a_all
            +
            e_all
        )
        /
        2.0
    )

    programs = {
        "Angiogenesis_score": a_all,
        "EMT_score": e_all,
        "Interface_score": i_all
    }

    rows = []

    for name, values in programs.items():
        tumor = pd.to_numeric(
            values.reindex(
                oscc_samples
            ),
            errors="coerce"
        ).dropna()

        normal = pd.to_numeric(
            values.reindex(
                normal_samples
            ),
            errors="coerce"
        ).dropna()

        u, p = mannwhitneyu(
            tumor,
            normal,
            alternative="two-sided"
        )

        rbc = (
            2.0
            *
            float(
                u
            )
            /
            (
                len(
                    tumor
                )
                *
                len(
                    normal
                )
            )
            -
            1.0
        )

        rows.append({
            "Program": name,
            "OSCC_N": len(
                tumor
            ),
            "Normal_N": len(
                normal
            ),
            "OSCC_median": float(
                tumor.median()
            ),
            "Normal_median": float(
                normal.median()
            ),
            "Median_difference_OSCC_minus_Normal": float(
                tumor.median()
                -
                normal.median()
            ),
            "OSCC_mean": float(
                tumor.mean()
            ),
            "Normal_mean": float(
                normal.mean()
            ),
            "MannWhitney_U": float(
                u
            ),
            "pvalue": float(
                p
            ),
            "Rank_biserial_correlation": float(
                rbc
            ),
            "Direction": (
                "Higher_in_OSCC"
                if rbc > 0
                else
                "Higher_in_Normal"
                if rbc < 0
                else
                "No_direction"
            )
        })

    out = pd.DataFrame(
        rows
    )

    out[
        "FDR"
    ] = bh(
        out[
            "pvalue"
        ]
    )

    return out


# =====================================================================
# Figures
# =====================================================================

def coupling_figure(scores):
    fig, ax = plt.subplots(
        figsize=(
            5.0,
            4.6
        )
    )

    ax.scatter(
        scores[
            "Angiogenesis_score"
        ],
        scores[
            "EMT_score"
        ],
        s=18,
        alpha=0.65
    )

    rho, p = spearmanr(
        scores[
            "Angiogenesis_score"
        ],
        scores[
            "EMT_score"
        ]
    )

    ax.set_xlabel(
        "Angiogenesis score"
    )

    ax.set_ylabel(
        "EMT score"
    )

    ax.set_title(
        "GSE30784 OSCC external validation\n"
        f"Spearman rho={rho:.2f}, p={p:.2e}"
    )

    savefig(
        fig,
        "Figure_GSE30784_Angio_EMT_coupling"
    )


def candidate_bar_figure(validation):
    d = validation[
        validation[
            "Mapped_in_GSE30784"
        ]
        &
        validation[
            "rho_Interface"
        ].notna()
    ].copy()

    if d.empty:
        return

    # Show strongest positive external correlations among top candidates.
    d = d.sort_values(
        "rho_Interface",
        ascending=False
    ).head(
        20
    )

    d = d.sort_values(
        "rho_Interface"
    )

    fig, ax = plt.subplots(
        figsize=(
            6.2,
            5.4
        )
    )

    ax.barh(
        d["Gene"],
        d[
            "rho_Interface"
        ]
    )

    ax.axvline(
        0,
        lw=0.8
    )

    ax.set_xlabel(
        "Spearman rho with external Interface score"
    )

    ax.set_ylabel(
        ""
    )

    ax.set_title(
        "Top externally supported candidate genes"
    )

    savefig(
        fig,
        "Figure_GSE30784_top_candidate_validation"
    )


# =====================================================================
# Main
# =====================================================================


def stringent_validation_figure(validation):
    d = validation[
        validation[
            "Mapped_in_GSE30784"
        ]
        &
        validation[
            "rho_Angio"
        ].notna()
        &
        validation[
            "rho_EMT"
        ].notna()
    ].copy()

    if d.empty:
        return

    fig, ax = plt.subplots(
        figsize=(
            5.3,
            5.0
        )
    )

    ax.scatter(
        d[
            "rho_Angio"
        ],
        d[
            "rho_EMT"
        ],
        s=20,
        alpha=0.65
    )

    ax.axvline(
        0,
        lw=0.8
    )

    ax.axhline(
        0,
        lw=0.8
    )

    ax.axvline(
        0.20,
        lw=0.8,
        ls="--"
    )

    ax.axhline(
        0.20,
        lw=0.8,
        ls="--"
    )

    ax.axvline(
        0.30,
        lw=0.8,
        ls=":"
    )

    ax.axhline(
        0.30,
        lw=0.8,
        ls=":"
    )

    strong_n = int(
        d[
            "Dual_FDR05_rho020"
        ].sum()
    )

    exact_n = int(
        d[
            "Exact_bridge_replication_rho030"
        ].sum()
    )

    ax.set_xlabel(
        "External rho: gene vs Angiogenesis score"
    )

    ax.set_ylabel(
        "External rho: gene vs EMT score"
    )

    ax.set_title(
        "GSE30784 stringent dual-program validation\n"
        f"rho≥0.20: {strong_n} | rho≥0.30: {exact_n}"
    )

    savefig(
        fig,
        "Figure_GSE30784_stringent_dual_program_validation"
    )

def main():
    publication_style()

    log.info(
        "=" * 72
    )
    log.info(
        "GSE30784 EXTERNAL VALIDATION"
    )
    log.info(
        "=" * 72
    )

    download_if_missing(
        MATRIX_URL,
        MATRIX_FILE
    )

    download_if_missing(
        GPL_URL,
        GPL_FILE
    )

    master = import_master()

    angio_genes, emt_genes = extract_signatures_from_master()

    metadata = read_geo_metadata(
        MATRIX_FILE
    )

    metadata[
        "Class"
    ] = metadata.apply(
        classify_sample,
        axis=1
    )

    metadata.to_csv(
        TABLES / "GSE30784_sample_metadata.csv",
        index=False
    )

    class_counts = metadata[
        "Class"
    ].value_counts(
        dropna=False
    )

    log.info(
        "Sample classes:\n%s",
        class_counts.to_string()
    )

    expr_probe = load_series_matrix(
        MATRIX_FILE
    )

    mapping = load_gpl_annotation(
        GPL_FILE
    )

    gene_expr = collapse_probes_to_genes(
        expr_probe,
        mapping
    )

    # Restrict to samples found in both matrix and metadata.
    meta_map = metadata.set_index(
        "GSM"
    )

    common_samples = [
        s
        for s in gene_expr.columns
        if s in meta_map.index
    ]

    gene_expr = gene_expr[
        common_samples
    ]

    oscc_samples = [
        s
        for s in common_samples
        if meta_map.at[
            s,
            "Class"
        ] == "OSCC"
    ]

    normal_samples = [
        s
        for s in common_samples
        if meta_map.at[
            s,
            "Class"
        ] == "Normal"
    ]

    dysplasia_samples = [
        s
        for s in common_samples
        if meta_map.at[
            s,
            "Class"
        ] == "Dysplasia"
    ]

    log.info(
        "Classified matrix samples: OSCC=%d | Normal=%d | Dysplasia=%d",
        len(
            oscc_samples
        ),
        len(
            normal_samples
        ),
        len(
            dysplasia_samples
        )
    )

    if len(
        oscc_samples
    ) < MIN_OSCC_N:
        raise RuntimeError(
            f"Only {len(oscc_samples)} OSCC samples were classified. "
            "Expected approximately 167. Inspect "
            "GSE30784_sample_metadata.csv before continuing."
        )

    oscc_expr = gene_expr[
        oscc_samples
    ]

    # -------------------------------------------------------------
    # Same TCGA program scoring
    # -------------------------------------------------------------

    angio_score, angio_present, angio_missing = apply_master_rank_score(
        master,
        oscc_expr,
        angio_genes
    )

    emt_score, emt_present, emt_missing = apply_master_rank_score(
        master,
        oscc_expr,
        emt_genes
    )

    scores = pd.DataFrame({
        "GSM": oscc_samples,
        "Angiogenesis_score": angio_score.reindex(
            oscc_samples
        ).values,
        "EMT_score": emt_score.reindex(
            oscc_samples
        ).values
    }).set_index(
        "GSM"
    )

    scores[
        "Interface_score"
    ] = zscore(
        (
            scores[
                "Angiogenesis_score"
            ]
            +
            scores[
                "EMT_score"
            ]
        )
        /
        2.0
    )

    scores.to_csv(
        TABLES / "GSE30784_program_scores.csv"
    )

    rho, p = spearmanr(
        scores[
            "Angiogenesis_score"
        ],
        scores[
            "EMT_score"
        ]
    )

    coupling = pd.DataFrame([
        {
            "Dataset": "GSE30784",
            "Platform": "GPL570",
            "OSCC_N": len(
                scores
            ),
            "Angiogenesis_genes_requested": len(
                angio_genes
            ),
            "Angiogenesis_genes_mapped": len(
                angio_present
            ),
            "EMT_genes_requested": len(
                emt_genes
            ),
            "EMT_genes_mapped": len(
                emt_present
            ),
            "Angio_EMT_rho": float(
                rho
            ),
            "Angio_EMT_pvalue": float(
                p
            )
        }
    ])

    coupling.to_csv(
        TABLES / "GSE30784_coupling_summary.csv",
        index=False
    )

    coupling_figure(
        scores
    )

    # -------------------------------------------------------------
    # Stringent external candidate validation
    # -------------------------------------------------------------

    validation = candidate_validation_stringent(
        master,
        oscc_expr,
        scores,
        angio_genes,
        emt_genes
    )

    validation.to_csv(
        TABLES / "GSE30784_stringent_candidate_validation.csv",
        index=False
    )

    validation[
        validation[
            "Dual_FDR05"
        ]
    ].to_csv(
        TABLES / "GSE30784_stringent_candidate_validation_DualFDR05.csv",
        index=False
    )

    validation[
        validation[
            "Dual_FDR05_rho020"
        ]
    ].to_csv(
        TABLES / "GSE30784_stringent_candidate_validation_rho020.csv",
        index=False
    )

    validation[
        validation[
            "Exact_bridge_replication_rho030"
        ]
    ].to_csv(
        TABLES / "GSE30784_exact_bridge_replication_rho030.csv",
        index=False
    )

    stringent_validation_figure(
        validation
    )

    mapped_n = int(
        validation[
            "Mapped_in_GSE30784"
        ].sum()
    )

    overlap_n = int(
        validation[
            "Signature_overlap"
        ].sum()
    )

    dual_direction_n = int(
        validation[
            "Direction_concordant_dual"
        ].fillna(
            False
        ).sum()
    )

    dual_fdr_n = int(
        validation[
            "Dual_FDR05"
        ].sum()
    )

    strong_n = int(
        validation[
            "Dual_FDR05_rho020"
        ].sum()
    )

    exact_n = int(
        validation[
            "Exact_bridge_replication_rho030"
        ].sum()
    )

    interface_loo_n = int(
        validation[
            "Interface_FDR05_LOO_safe"
        ].sum()
    )

    # -------------------------------------------------------------
    # Tumor-vs-normal direction and effect size
    # -------------------------------------------------------------

    tumor_normal = tumor_normal_effect_analysis(
        master,
        gene_expr,
        oscc_samples,
        normal_samples,
        angio_genes,
        emt_genes
    )

    tumor_normal.to_csv(
        TABLES / "GSE30784_tumor_normal_program_effects.csv",
        index=False
    )

    interface_tn_p = np.nan
    interface_tn_rbc = np.nan
    interface_tn_median_diff = np.nan
    interface_tn_direction = ""

    if not tumor_normal.empty:
        row = tumor_normal[
            tumor_normal[
                "Program"
            ]
            ==
            "Interface_score"
        ]

        if not row.empty:
            row = row.iloc[
                0
            ]

            interface_tn_p = float(
                row[
                    "pvalue"
                ]
            )

            interface_tn_rbc = float(
                row[
                    "Rank_biserial_correlation"
                ]
            )

            interface_tn_median_diff = float(
                row[
                    "Median_difference_OSCC_minus_Normal"
                ]
            )

            interface_tn_direction = str(
                row[
                    "Direction"
                ]
            )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    summary = pd.DataFrame([
        {
            "Dataset": "GSE30784",
            "Platform": "GPL570",
            "Total_matrix_samples": gene_expr.shape[1],
            "OSCC_samples": len(
                oscc_samples
            ),
            "Normal_samples": len(
                normal_samples
            ),
            "Dysplasia_samples": len(
                dysplasia_samples
            ),
            "Angio_EMT_rho": float(
                rho
            ),
            "Angio_EMT_pvalue": float(
                p
            ),
            "Candidates_requested": len(
                validation
            ),
            "Candidates_mapped": mapped_n,
            "Signature_overlap_candidates": overlap_n,
            "LOO_protected_candidates": overlap_n,
            "Dual_direction_concordant": dual_direction_n,
            "Dual_FDR05": dual_fdr_n,
            "Dual_FDR05_minrho020": strong_n,
            "Exact_bridge_replication_minrho030": exact_n,
            "Interface_FDR05_LOO_safe": interface_loo_n,
            "Tumor_vs_normal_Interface_pvalue": interface_tn_p,
            "Tumor_vs_normal_Interface_rank_biserial": interface_tn_rbc,
            "Tumor_vs_normal_Interface_median_difference": interface_tn_median_diff,
            "Tumor_vs_normal_Interface_direction": interface_tn_direction
        }
    ])

    summary.to_csv(
        TABLES / "GSE30784_stringent_validation_summary.csv",
        index=False
    )

    log.info(
        "=" * 72
    )
    log.info(
        "GSE30784 STRINGENT VALIDATION COMPLETE"
    )
    log.info(
        "=" * 72
    )

    log.info(
        "OSCC samples: %d",
        len(
            oscc_samples
        )
    )

    log.info(
        "Angio–EMT coupling: rho=%.4f | p=%.3g",
        rho,
        p
    )

    log.info(
        "Candidate mapping: %d/%d",
        mapped_n,
        len(
            validation
        )
    )

    log.info(
        "Signature-overlap candidates protected by LOO: %d",
        overlap_n
    )

    log.info(
        "Dual direction-concordant candidates: %d",
        dual_direction_n
    )

    log.info(
        "Dual-program FDR<0.05 candidates: %d",
        dual_fdr_n
    )

    log.info(
        "Strong external dual-program support "
        "FDR<0.05 and min rho>=0.20: %d",
        strong_n
    )

    log.info(
        "Exact discovery-effect replication "
        "FDR<0.05 and both rho>=0.30: %d",
        exact_n
    )

    if np.isfinite(
        interface_tn_p
    ):
        log.info(
            "Tumor-vs-normal Interface: %s | median diff=%.4f | "
            "rank-biserial=%.4f | p=%.3g",
            interface_tn_direction,
            interface_tn_median_diff,
            interface_tn_rbc,
            interface_tn_p
        )

    log.info(
        "Review: %s",
        TABLES / "GSE30784_stringent_validation_summary.csv"
    )


if __name__ == "__main__":
    main()
