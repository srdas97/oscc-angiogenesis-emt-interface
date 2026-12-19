#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_individual_panels_v2.py"
OUT="$ROOT/figures/paper1_individual_panels_v2"
PKG="$ROOT/paper1_individual_panels_v2.tar.gz"

cd "$ROOT"
module load python/3.12

echo "============================================================"
echo "PAPER 1 — READABLE INDIVIDUAL PANELS V2"
echo "============================================================"

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
echo "Manifest:"
cat "$OUT/panel_manifest.csv"

echo
echo "Scientific questions:"
cat "$OUT/panel_questions.csv"

echo
echo "Packing all Figure folders..."
rm -f "$PKG"
tar -czf "$PKG" \
  figures/paper1_individual_panels_v2/Figure1 \
  figures/paper1_individual_panels_v2/Figure2 \
  figures/paper1_individual_panels_v2/Figure3 \
  figures/paper1_individual_panels_v2/Figure4 \
  figures/paper1_individual_panels_v2/Figure5 \
  figures/paper1_individual_panels_v2/Figure6 \
  figures/paper1_individual_panels_v2/panel_manifest.csv \
  figures/paper1_individual_panels_v2/panel_questions.csv

ls -lh "$PKG"
sha256sum "$PKG"

echo
echo "DONE: $PKG"
