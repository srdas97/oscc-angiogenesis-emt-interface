#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SRC="$ROOT/src/paper1"
OUT="$ROOT/results/paper1_publication_v2"
FIG="$ROOT/figures/paper1_publication_v2"
PACKAGE="$ROOT/paper1_publication_v2_outputs.tar.gz"

cd "$ROOT"
module load python/3.12

echo "============================================================"
echo "PAPER 1 PUBLICATION V2 — SCIENTIFIC REBUILD"
echo "============================================================"

for s in \
  paper1_v2_score_tme_audit.py \
  paper1_v2_regulatory_methylation.py \
  paper1_v2_consensus_and_figures.py
do
  test -s "$SRC/$s" || { echo "ERROR: missing $SRC/$s"; exit 1; }
  python -m py_compile "$SRC/$s"
done

echo
echo "[1/3] Score construction + separate TME residualization"
python "$SRC/paper1_v2_score_tme_audit.py"

echo
echo "[2/3] Regulatory methylation refinement"
python "$SRC/paper1_v2_regulatory_methylation.py"

echo
echo "[3/3] Evidence-balanced ranking + publication figures"
python "$SRC/paper1_v2_consensus_and_figures.py"

echo
echo "Outputs:"
find "$OUT" -maxdepth 1 -type f -printf "%f\n" | sort

echo
echo "Figures:"
find "$FIG" -maxdepth 1 -type f -printf "%f\n" | sort

echo
echo "Packing publication-v2 outputs..."
rm -f "$PACKAGE"
tar -czf "$PACKAGE" \
  results/paper1_publication_v2 \
  figures/paper1_publication_v2

echo
ls -lh "$PACKAGE"
sha256sum "$PACKAGE"

echo
echo "============================================================"
echo "PUBLICATION V2 REBUILD COMPLETE"
echo "============================================================"
echo "$PACKAGE"
