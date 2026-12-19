#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_final_visual_cleanup_v2_no_dashed.py"
OUT="$ROOT/figures/paper1_final_cleaned"
PKG="$ROOT/paper1_final_cleaned_figures_no_dashed.tar.gz"

cd "$ROOT"
module load python/3.12

python -m py_compile "$SCRIPT"

echo "Checking that the final plotting script contains no dashed-line style requests..."
if grep -nE "linestyle[[:space:]]*=[[:space:]]*['\"](--|dashed)['\"]|ls[[:space:]]*=[[:space:]]*['\"](--|dashed)['\"]" "$SCRIPT"; then
    echo "ERROR: dashed-line plotting code found."
    exit 1
else
    echo "PASS: no dashed-line plotting code found."
fi

python "$SCRIPT"

rm -f "$PKG"
tar -czf "$PKG" "$OUT"

echo
echo "Cleaned figures:"
find "$OUT" -maxdepth 2 -type f | sort

echo
ls -lh "$PKG"
sha256sum "$PKG"
echo "DONE: $PKG"
