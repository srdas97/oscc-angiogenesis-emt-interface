#!/usr/bin/env bash
set -euo pipefail
ROOT="/blue/rcstudents/sr.das/oscc_project"
SCRIPT="$ROOT/src/paper1/repair_figure10_regulatory_v2.py"
OUT="$ROOT/figures/paper1_individual_panels_v2/Figure10"

cd "$ROOT"
module load python/3.12

python -m py_compile "$SCRIPT"
python "$SCRIPT"

echo
echo "Refined Figure 10 outputs:"
ls -lh \
"$OUT"/Figure10_selected_candidates_refined_regulatory.csv \
"$OUT"/Figure10_regulatory_definition_audit.txt \
"$OUT"/Fig10E_candidate_regulatory_matrix_REFINED.png \
"$OUT"/Fig10F_candidate_integrated_landscape_REFINED.png \
"$OUT"/Fig10G_core_three_layer_candidates.png

echo
cat "$OUT/Figure10_regulatory_definition_audit.txt"
