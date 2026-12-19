#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_figure10_candidate_mechanism.py"
OUT="$ROOT/figures/paper1_individual_panels_v2/Figure10"
PKG="$ROOT/paper1_figure10_candidate_mechanism.tar.gz"

cd "$ROOT"
module load python/3.12

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
echo "Figure 10 files:"
find "$OUT" -maxdepth 1 -type f | sort

rm -f "$PKG"
tar -czf "$PKG" "$OUT"

echo
ls -lh "$PKG"
sha256sum "$PKG"
echo
echo "DONE: $PKG"
