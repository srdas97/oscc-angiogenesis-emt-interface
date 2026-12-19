#!/usr/bin/env bash
set -euo pipefail

ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/paper1_publication_figures_v2.py"
OUT="$ROOT/figures/paper1_submission"
PACKAGE="$ROOT/paper1_final_figures.tar.gz"

cd "$ROOT"

echo "============================================================"
echo "OSCC PAPER 1 — FINAL FIGURE BUILD"
echo "============================================================"

module load python/3.12

echo
echo "Python:"
python --version

echo
echo "Checking required Python packages..."
python - <<'PY'
import pandas, numpy, scipy, matplotlib
print("pandas", pandas.__version__)
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("matplotlib", matplotlib.__version__)
PY

echo
echo "Checking frozen inputs..."
for f in \
  results/paper1_frozen/final_candidates/paper1_final_candidate_freeze_146.csv \
  results/paper1_frozen/final_candidates/paper1_four_layer_supported_128.csv \
  results/paper1_frozen/final_candidates/paper1_strong_mirna_evidence_15.csv \
  results/paper1_frozen/final_candidates/paper1_exact_external_replication_91.csv
do
  test -s "$f" || { echo "ERROR: missing $f"; exit 1; }
  echo "OK: $f"
done

echo
echo "Syntax check..."
python -m py_compile "$SCRIPT"

echo
echo "Generating figures..."
python "$SCRIPT"

echo
echo "Figure files:"
ls -lh "$OUT"

echo
echo "Checking manifest..."
cat "$OUT/figure_generation_manifest.csv"

if grep -q "FAILED" "$OUT/figure_generation_manifest.csv"; then
    echo "ERROR: At least one figure failed."
    exit 1
fi

echo
echo "Packing PNG + PDF + manifest..."
rm -f "$PACKAGE"
tar -czf "$PACKAGE" \
  figures/paper1_submission/*.png \
  figures/paper1_submission/*.pdf \
  figures/paper1_submission/figure_generation_manifest.csv

echo
echo "Package created:"
ls -lh "$PACKAGE"

echo
echo "SHA256:"
sha256sum "$PACKAGE"

echo
echo "============================================================"
echo "FIGURE BUILD COMPLETE"
echo "============================================================"
echo "$PACKAGE"
