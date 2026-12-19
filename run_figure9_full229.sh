#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_figure9_full229_disease_state.py"
OUT="$ROOT/figures/paper1_individual_panels_v2/Figure9"
PKG="$ROOT/paper1_figure9_full229.tar.gz"

cd "$ROOT"
module load python/3.12

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
echo "Figure 9 files:"
find "$OUT" -maxdepth 1 -type f | sort

rm -f "$PKG"
tar -czf "$PKG" "$OUT"

echo
ls -lh "$PKG"
sha256sum "$PKG"
echo
echo "DONE: $PKG"
