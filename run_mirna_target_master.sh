#!/bin/bash
set -euo pipefail

# ================================================================
# MASTER: install reference files + install script + run miRNA
# target-gene integration + print final summaries
# ================================================================

ROOT="/blue/rcstudents/sr.das/oscc_project"
SRC="$ROOT/src/paper1"
REF="$ROOT/data_raw/mirna_targets"
TAB="$ROOT/tables/paper1_nature"
LOG="$ROOT/logs/paper1_nature"

PY_SCRIPT_NAME="mirna_target_integration_v2.py"
DEST_PY="$SRC/$PY_SCRIPT_NAME"

mkdir -p "$SRC" "$REF" "$TAB" "$LOG"

cd "$ROOT"

echo "============================================================"
echo "miRNA TARGET INTEGRATION MASTER RUN"
echo "Project: $ROOT"
echo "============================================================"

# ------------------------------------------------
# 1. Find transferred files
# ------------------------------------------------

find_file () {
    local name="$1"

    for p in \
        "$ROOT/$name" \
        "$PWD/$name" \
        "$HOME/$name" \
        "$HOME/Downloads/$name"
    do
        if [[ -f "$p" ]]; then
            echo "$p"
            return 0
        fi
    done

    return 1
}

echo
echo "========== LOCATING TRANSFERRED FILES =========="

# miRBase can be transferred as mature.fa or mature.fa.gz
MIRBASE_SRC=""
if MIRBASE_SRC=$(find_file "mature.fa"); then
    :
elif MIRBASE_SRC=$(find_file "mature.fa.gz"); then
    :
elif MIRBASE_SRC=$(find_file "mirbase_release23_mature.fa"); then
    :
else
    echo "ERROR: Could not find mature.fa, mature.fa.gz, or mirbase_release23_mature.fa"
    echo "Upload it into: $ROOT"
    exit 1
fi

MIRTAR_SRC=""
if MIRTAR_SRC=$(find_file "hsa_MTI.csv"); then
    :
elif MIRTAR_SRC=$(find_file "miRTarBase_v10_hsa_MTI.csv"); then
    :
else
    echo "ERROR: Could not find hsa_MTI.csv or miRTarBase_v10_hsa_MTI.csv"
    echo "Upload it into: $ROOT"
    exit 1
fi

PY_SRC=""
if PY_SRC=$(find_file "$PY_SCRIPT_NAME"); then
    :
elif [[ -f "$DEST_PY" ]]; then
    PY_SRC="$DEST_PY"
else
    echo "ERROR: Could not find $PY_SCRIPT_NAME"
    echo "Upload it into: $ROOT"
    exit 1
fi

echo "miRBase source:    $MIRBASE_SRC"
echo "miRTarBase source: $MIRTAR_SRC"
echo "Python source:     $PY_SRC"

# ------------------------------------------------
# 2. Install miRBase
# ------------------------------------------------

echo
echo "========== INSTALLING MIRBASE =========="

MIRBASE_DEST="$REF/mirbase_release23_mature.fa"

if [[ "$MIRBASE_SRC" == *.gz ]]; then
    echo "Decompressing $MIRBASE_SRC"
    gzip -cd "$MIRBASE_SRC" > "$MIRBASE_DEST"
else
    if [[ "$MIRBASE_SRC" != "$MIRBASE_DEST" ]]; then
        cp -f "$MIRBASE_SRC" "$MIRBASE_DEST"
    fi
fi

# ------------------------------------------------
# 3. Install miRTarBase
# ------------------------------------------------

echo
echo "========== INSTALLING MIRTARBASE =========="

MIRTAR_DEST="$REF/miRTarBase_v10_hsa_MTI.csv"

if [[ "$MIRTAR_SRC" != "$MIRTAR_DEST" ]]; then
    cp -f "$MIRTAR_SRC" "$MIRTAR_DEST"
fi

# ------------------------------------------------
# 4. Install analysis script
# ------------------------------------------------

echo
echo "========== INSTALLING ANALYSIS SCRIPT =========="

if [[ "$PY_SRC" != "$DEST_PY" ]]; then
    cp -f "$PY_SRC" "$DEST_PY"
fi

# Remove possible Windows CRLF line endings safely.
sed -i 's/\r$//' "$DEST_PY"

# ------------------------------------------------
# 5. Validate files BEFORE analysis
# ------------------------------------------------

echo
echo "========== PRE-FLIGHT QC =========="

test -s "$MIRBASE_DEST" || { echo "ERROR: miRBase file is empty"; exit 1; }
test -s "$MIRTAR_DEST" || { echo "ERROR: miRTarBase file is empty"; exit 1; }
test -s "$DEST_PY" || { echo "ERROR: Python script is empty"; exit 1; }

echo
ls -lh \
    "$MIRBASE_DEST" \
    "$MIRTAR_DEST" \
    "$DEST_PY"

echo
echo "miRBase preview:"
head -n 4 "$MIRBASE_DEST"

echo
echo "miRTarBase preview:"
head -n 2 "$MIRTAR_DEST"

if ! head -n 20 "$MIRBASE_DEST" | grep -q '^>'; then
    echo "ERROR: miRBase file does not look like FASTA."
    exit 1
fi

if ! head -n 2 "$MIRTAR_DEST" | grep -qi 'miRNA'; then
    echo "WARNING: miRTarBase header does not obviously contain 'miRNA'."
    echo "The Python parser will perform a stricter check."
fi

# ------------------------------------------------
# 6. Compile
# ------------------------------------------------

echo
echo "========== PYTHON SYNTAX CHECK =========="

python -m py_compile "$DEST_PY"

echo "Syntax check: PASSED"

# ------------------------------------------------
# 7. Run analysis
# ------------------------------------------------

RUN_LOG="$LOG/mirna_target_integration_$(date +%Y%m%d_%H%M%S).log"

echo
echo "========== RUNNING ANALYSIS =========="
echo "Log: $RUN_LOG"
echo

python "$DEST_PY" 2>&1 | tee "$RUN_LOG"

# ------------------------------------------------
# 8. Required-output QC
# ------------------------------------------------

echo
echo "========== OUTPUT QC =========="

REQUIRED=(
    "$TAB/mirna_target_integration_summary.csv"
    "$TAB/mirna_gene_level_summary.csv"
    "$TAB/mirna_target_pair_correlations.csv"
    "$TAB/mirna_target_pair_regulatory_support.csv"
)

for f in "${REQUIRED[@]}"; do
    if [[ ! -s "$f" ]]; then
        echo "ERROR: Required output missing or empty:"
        echo "  $f"
        exit 1
    fi
    echo "OK: $f"
done

# ------------------------------------------------
# 9. Print summary
# ------------------------------------------------

echo
echo "============================================================"
echo "FINAL miRNA INTEGRATION SUMMARY"
echo "============================================================"

cat "$TAB/mirna_target_integration_summary.csv"

echo
echo "========== TOP miRNA-SUPPORTED GENES =========="

python - <<'PY'
import pandas as pd
from pathlib import Path

root = Path("/blue/rcstudents/sr.das/oscc_project")
f = root / "tables/paper1_nature/mirna_gene_level_summary.csv"
d = pd.read_csv(f)

print("Externally replicated genes:", len(d))
print("Genes with miRNA support:",
      int(d["miRNA_gene_support"].fillna(False).sum()))
print("Genes with strong experimental support:",
      int(d["miRNA_gene_support_strong_evidence"].fillna(False).sum()))

cols = [
    "Gene",
    "Primary_regulatory_pair_count",
    "Strong_evidence_regulatory_pair_count",
    "Best_inverse_rho",
    "Best_inverse_FDR",
    "Best_supporting_miRNA",
    "rho_Angio",
    "rho_EMT",
    "Min_dual_rho",
    "Integrated_rank",
    "Residual_Interface_rho"
]

x = d[d["miRNA_gene_support"].fillna(False)].copy()

if x.empty:
    print("\nNo genes met primary miRNA-support criteria.")
else:
    print("\nTop supported genes:")
    print(
        x[[c for c in cols if c in x.columns]]
        .head(40)
        .to_string(index=False)
    )
PY

echo
echo "========== TOP SUPPORTED miRNA-TARGET PAIRS =========="

python - <<'PY'
import pandas as pd
from pathlib import Path

root = Path("/blue/rcstudents/sr.das/oscc_project")
f = root / "tables/paper1_nature/mirna_target_pair_regulatory_support.csv"
d = pd.read_csv(f)

print("Supported regulatory pairs:", len(d))

cols = [
    "MIMAT",
    "Mature_miRNA",
    "Gene",
    "miRNA_Interface_rho",
    "miRNA_target_rho",
    "miRNA_target_FDR",
    "Strong_experimental_evidence",
    "Pair_N"
]

if d.empty:
    print("No supported pairs met the primary criteria.")
else:
    if "miRNA_target_rho" in d.columns:
        d = d.sort_values("miRNA_target_rho")

    print(
        d[[c for c in cols if c in d.columns]]
        .head(40)
        .to_string(index=False)
    )
PY

echo
echo "============================================================"
echo "MASTER RUN COMPLETE"
echo "============================================================"
echo "Main summary:"
echo "$TAB/mirna_target_integration_summary.csv"
echo
echo "Full log:"
echo "$RUN_LOG"
