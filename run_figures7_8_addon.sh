#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_additional_figures7_8_v1.py"
OUT="$ROOT/figures/paper1_individual_panels_v2"
PKG="$ROOT/paper1_figures7_8_addon.tar.gz"

cd "$ROOT"
module load python/3.12

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
cat "$OUT/additional_figure7_8_manifest.csv"

rm -f "$PKG"
tar -czf "$PKG" \
  figures/paper1_individual_panels_v2/Figure7 \
  figures/paper1_individual_panels_v2/Figure8 \
  figures/paper1_individual_panels_v2/additional_figure7_8_manifest.csv

echo
ls -lh "$PKG"
sha256sum "$PKG"
echo
echo "DONE: $PKG"
