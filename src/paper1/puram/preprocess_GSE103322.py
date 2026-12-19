#!/usr/bin/env python3

from pathlib import Path
import gzip
import pandas as pd
import numpy as np

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

RAW = (
    ROOT
    / "data_raw"
    / "puram_GSE103322"
    / "GSE103322_HNSCC_all_data.txt.gz"
)

OUTDIR = (
    ROOT
    / "data_processed_new"
    / "puram_GSE103322"
)

OUTDIR.mkdir(parents=True, exist_ok=True)

EXPR_OUT = OUTDIR / "puram_expression.csv.gz"
META_OUT = OUTDIR / "puram_metadata.csv"
QC_OUT = OUTDIR / "puram_preprocessing_qc.txt"


# ------------------------------------------------------------
# Read header + the five metadata rows
# ------------------------------------------------------------

with gzip.open(RAW, "rt") as fh:
    header = fh.readline().rstrip("\n").split("\t")

    maxima = fh.readline().rstrip("\n").split("\t")
    lymph = fh.readline().rstrip("\n").split("\t")
    cancer = fh.readline().rstrip("\n").split("\t")
    noncancer = fh.readline().rstrip("\n").split("\t")
    nctype = fh.readline().rstrip("\n").split("\t")


cells = header[1:]

if not (
    len(cells)
    == len(maxima[1:])
    == len(lymph[1:])
    == len(cancer[1:])
    == len(noncancer[1:])
    == len(nctype[1:])
):
    raise RuntimeError("Metadata rows do not have consistent cell counts.")


# ------------------------------------------------------------
# Build metadata
# ------------------------------------------------------------

meta = pd.DataFrame({
    "cell_id": cells,
    "processed_by_maxima": maxima[1:],
    "lymph_node": lymph[1:],
    "cancer_raw": cancer[1:],
    "noncancer_raw": noncancer[1:],
    "cell_type_raw": nctype[1:],
})


# Confident author classifications only
is_malignant = (
    (meta["cancer_raw"] == "1")
    & (meta["noncancer_raw"] == "0")
)

is_nonmalignant = (
    (meta["cancer_raw"] == "0")
    & (meta["noncancer_raw"] == "1")
)

is_unclassified = (
    (meta["cancer_raw"] == "0")
    & (meta["noncancer_raw"] == "0")
)


meta["classification"] = "Unclassified"
meta.loc[is_malignant, "classification"] = "Malignant"
meta.loc[is_nonmalignant, "classification"] = "Non-malignant"


# Boolean needed by oscc_upgrade_master.py
meta["malignant"] = is_malignant


# Analysis compartment:
#   malignant cells -> Malignant
#   non-malignant -> authors' annotation
#   unclassified -> Unclassified
meta["cell_type"] = "Unclassified"

meta.loc[is_malignant, "cell_type"] = "Malignant"

meta.loc[
    is_nonmalignant,
    "cell_type"
] = meta.loc[
    is_nonmalignant,
    "cell_type_raw"
].astype(str)


# Keep author's "-Fibroblast" label exactly as supplied.
# Do not silently merge it with Fibroblast.
#
# Exclude cells without a confident cancer/non-cancer assignment
# from the primary expression matrix / Step 2 analysis.
keep = is_malignant | is_nonmalignant

meta_all = meta.copy()
meta = meta.loc[keep].copy()


# ------------------------------------------------------------
# Sanity checks
# ------------------------------------------------------------

if meta["cell_id"].duplicated().any():
    raise RuntimeError("Duplicate cell IDs found.")

if (meta["cell_type"] == "Unclassified").any():
    raise RuntimeError(
        "Unclassified cells unexpectedly survived filtering."
    )

if meta["malignant"].sum() != 2215:
    raise RuntimeError(
        f"Expected 2215 malignant cells, found {meta['malignant'].sum()}."
    )

if len(meta) != 5578:
    raise RuntimeError(
        f"Expected 5578 classified cells, found {len(meta)}."
    )


# ------------------------------------------------------------
# Read expression portion only
#
# File:
# line 1 = header
# lines 2-6 = metadata
# line 7 onward = genes
#
# We use header=None and provide original column names.
# ------------------------------------------------------------

selected_cells = meta["cell_id"].tolist()

# column 0 = gene symbol
selected_column_indices = [0] + [
    header.index(cell)
    for cell in selected_cells
]

print("Reading expression matrix...")
print("Selected cells:", len(selected_cells))

expr = pd.read_csv(
    RAW,
    sep="\t",
    compression="gzip",
    header=None,
    names=header,
    skiprows=6,
    usecols=selected_column_indices,
    low_memory=False
)

gene_col = expr.columns[0]

expr = expr.set_index(gene_col)


# ------------------------------------------------------------
# Clean gene symbols
# Examples in source look like:
# 'MMP2'
# 'APBB2'
# ------------------------------------------------------------

expr.index = (
    expr.index
    .astype(str)
    .str.strip()
    .str.strip("'")
    .str.strip('"')
    .str.upper()
)


# Remove empty / invalid symbols
bad_gene = (
    expr.index.isna()
    | (expr.index == "")
    | (expr.index == "NAN")
)

expr = expr.loc[~bad_gene]


# Force numeric
for c in expr.columns:
    expr[c] = pd.to_numeric(
        expr[c],
        errors="coerce",
        downcast="float"
    )


# ------------------------------------------------------------
# Handle duplicate gene symbols
#
# Step 2 requires one row per gene.
# Mean is used only when the supplied processed matrix contains
# duplicate symbols.
# ------------------------------------------------------------

n_before = len(expr)
n_unique_before = expr.index.nunique()

if expr.index.duplicated().any():
    print(
        "Duplicate gene symbols detected:",
        n_before - n_unique_before
    )

    expr = (
        expr.groupby(level=0, sort=False)
        .mean()
    )


# ------------------------------------------------------------
# Ensure expression columns match metadata exactly
# ------------------------------------------------------------

expr = expr.loc[:, meta["cell_id"]]

if list(expr.columns) != meta["cell_id"].tolist():
    raise RuntimeError(
        "Expression and metadata cell order mismatch."
    )


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

expr.to_csv(
    EXPR_OUT,
    compression="gzip"
)

meta.to_csv(
    META_OUT,
    index=False
)


# ------------------------------------------------------------
# QC report
# ------------------------------------------------------------

counts = (
    meta["cell_type"]
    .value_counts()
    .sort_values(ascending=False)
)

with open(QC_OUT, "w") as fh:
    fh.write("Puram GSE103322 preprocessing QC\n")
    fh.write("================================\n\n")

    fh.write(f"Raw cells: {len(meta_all)}\n")
    fh.write(
        f"Malignant cells: "
        f"{int(is_malignant.sum())}\n"
    )
    fh.write(
        f"Non-malignant cells: "
        f"{int(is_nonmalignant.sum())}\n"
    )
    fh.write(
        f"Unclassified excluded: "
        f"{int(is_unclassified.sum())}\n"
    )
    fh.write(
        f"Classified cells retained: "
        f"{len(meta)}\n\n"
    )

    fh.write(
        f"Gene rows before duplicate collapse: "
        f"{n_before}\n"
    )
    fh.write(
        f"Unique gene symbols before collapse: "
        f"{n_unique_before}\n"
    )
    fh.write(
        f"Final gene rows: "
        f"{len(expr)}\n\n"
    )

    fh.write("Cell-type counts\n")
    fh.write("----------------\n")

    for ct, n in counts.items():
        fh.write(f"{ct}\t{n}\n")


print("\n===== PREPROCESSING COMPLETE =====")
print("Expression:", expr.shape)
print("Metadata:", meta.shape)

print("\nCell types:")
print(counts.to_string())

print("\nMalignant:", int(meta["malignant"].sum()))
print(
    "Non-malignant:",
    int((~meta["malignant"]).sum())
)

print("\nOutputs:")
print(EXPR_OUT)
print(META_OUT)
print(QC_OUT)
