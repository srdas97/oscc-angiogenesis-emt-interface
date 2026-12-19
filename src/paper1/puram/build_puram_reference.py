#!/usr/bin/env python3

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

expr = pd.read_csv(
    ROOT / "data_processed_new/puram_GSE103322/puram_expression.csv.gz",
    index_col=0
)

meta = pd.read_csv(
    ROOT / "data_processed_new/puram_GSE103322/puram_metadata.csv"
).set_index("cell_id")

meta = meta.loc[expr.columns]

# Published matrix is approximately log2(TPM/10 + 1)
# Back-transform to TPM-like abundance.
tpm = 10.0 * (np.power(2.0, expr.astype(float)) - 1.0)

# Merge the tiny "-Fibroblast" group into Fibroblast for reference construction.
cell_type = meta["cell_type"].astype(str).replace({
    "-Fibroblast": "Fibroblast"
})

profiles = {}

for ct in sorted(cell_type.unique()):
    cells = cell_type.index[cell_type == ct]

    if len(cells) < 20:
        print("Skipping small compartment:", ct, len(cells))
        continue

    profiles[ct] = tpm.loc[:, cells].mean(axis=1)

ref = pd.DataFrame(profiles)

# Remove genes with zero expression across all reference compartments.
ref = ref.loc[ref.sum(axis=1) > 0]

outdir = ROOT / "results/03_deconvolution_input"
outdir.mkdir(parents=True, exist_ok=True)

ref.to_csv(
    outdir / "puram_reference_GEP_tpm_like.csv"
)

counts = (
    cell_type.value_counts()
    .rename_axis("cell_type")
    .reset_index(name="Ncells")
)

counts.to_csv(
    outdir / "puram_reference_cell_counts.csv",
    index=False
)

print("\nReference shape:", ref.shape)
print("\nCell counts:")
print(counts.to_string(index=False))

print("\nReference compartments:")
print(ref.columns.tolist())

print("\nSaved:")
print(outdir / "puram_reference_GEP_tpm_like.csv")
