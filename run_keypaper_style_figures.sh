#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_keypaper_style_figures_v3.py"
OUT="$ROOT/figures/paper1_keypaper_style"
PKG="$ROOT/paper1_keypaper_style_figures.tar.gz"

cd "$ROOT"
module load python/3.12

echo "============================================================"
echo "PAPER 1 — KEY-PAPER-STYLE FIGURE BUILD"
echo "Reference: Simkin et al., Nature Genetics 2026"
echo "============================================================"

python --version
python - <<'PY'
import numpy, pandas, scipy, matplotlib
print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("scipy", scipy.__version__)
print("matplotlib", matplotlib.__version__)
PY

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
echo "Manifest:"
cat "$OUT/figure_manifest.csv"

if grep -q "FAILED" "$OUT/figure_manifest.csv"; then
  echo "ERROR: one or more figures failed."
  exit 1
fi

echo
echo "Packing figure set..."
rm -f "$PKG"
tar -czf "$PKG" \
  figures/paper1_keypaper_style/*.png \
  figures/paper1_keypaper_style/*.pdf \
  figures/paper1_keypaper_style/figure_manifest.csv \
  figures/paper1_keypaper_style/detected_inputs.txt

ls -lh "$PKG"
sha256sum "$PKG"

echo
echo "DONE:"
echo "$PKG"
