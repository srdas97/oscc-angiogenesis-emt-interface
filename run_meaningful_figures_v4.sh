#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_meaningful_figures_v4.py"
OUT="$ROOT/figures/paper1_meaningful_v4"
PKG="$ROOT/paper1_meaningful_v4_figures.tar.gz"

cd "$ROOT"
module load python/3.12

echo "============================================================"
echo "PAPER 1 — MEANINGFUL FIGURE BUILD V4"
echo "============================================================"

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
cat "$OUT/figure_manifest.csv"

if grep -q "FAILED" "$OUT/figure_manifest.csv"; then
  echo "ERROR: figure build contains a failure."
  exit 1
fi

rm -f "$PKG"
tar -czf "$PKG" \
  figures/paper1_meaningful_v4/*.png \
  figures/paper1_meaningful_v4/*.pdf \
  figures/paper1_meaningful_v4/figure_manifest.csv \
  figures/paper1_meaningful_v4/detected_inputs.txt

echo
ls -lh "$PKG"
sha256sum "$PKG"
echo
echo "DONE: $PKG"
