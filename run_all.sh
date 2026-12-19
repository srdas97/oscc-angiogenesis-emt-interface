#!/usr/bin/env bash
set -euo pipefail

# ==========================
# OSCC Project: Full Runner
# ==========================
# Run from project root:
#   cd /mnt/c/Users/sreya/OneDrive/Desktop/OSCC_Project
#   bash run_all.sh
#
# Optional env var:
#   RUN_WSI=1 bash run_all.sh   # run histopathology stage too (requires .svs in wsi/slides)

ROOT="$(pwd)"
echo "✅ Project root: $ROOT"

# ---------- Config ----------
CAND_XLSX="candidate_db/Master_Candidate_List_v1_filled.xlsx"

TCGA_RNA="data_raw/tcga/rna.tsv"
TCGA_MIRNA="data_raw/tcga/mirna.tsv"
TCGA_CLIN="data_raw/tcga/clinical.tsv"

PROCESSED="data_processed_new"
RESULTS="results"
FIGURES="figures"

RUN_WSI="${RUN_WSI:-0}"

# ---------- Helpers ----------
need_file () {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "❌ Missing required file: $f"
    exit 1
  fi
}

need_py () {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "❌ Missing required script: $f"
    exit 1
  fi
}

pycheck () {
  python - <<'PY'
import sys
mods = ["numpy","pandas","scipy","sklearn","matplotlib"]
missing=[]
for m in mods:
    try:
        __import__(m)
    except Exception:
        missing.append(m)
if missing:
    print("❌ Missing python packages:", missing)
    print("Run: pip install -U numpy pandas scipy scikit-learn matplotlib")
    sys.exit(1)
print("✅ Python packages OK")
PY
}

# ---------- Create folders ----------
mkdir -p src candidate_db data_raw/tcga "$PROCESSED" "$RESULTS" "$FIGURES" models networks structures
mkdir -p wsi/slides wsi/tiles wsi/embeddings wsi/slide_features

# ---------- Checks ----------
pycheck

need_file "$CAND_XLSX"
need_file "$TCGA_RNA"
need_file "$TCGA_MIRNA"
need_file "$TCGA_CLIN"

for s in \
  src/01_parse_candidate_xlsx.py \
  src/02_build_priors.py \
  src/03_load_tcga_from_files.py \
  src/04_signature_scores.py \
  src/05_gene_correlations.py \
  src/06_merge_priors_and_correlations.py \
  src/07_mirna_program_correlations.py \
  src/08_mirna_bridge_gene_links.py \
  src/20_plot_program_scatter.py \
  src/21_plot_bridge_heatmap.py \
  src/22_plot_top_table.py \
  src/50_build_ml_features.py \
  src/51_make_labels.py \
  src/52_train_ml_models.py \
  src/60_train_dl_multimodal.py
do
  need_py "$s"
done

echo
echo "=============================="
echo "  STAGE A: Candidates → CSV"
echo "=============================="
python src/01_parse_candidate_xlsx.py \
  --xlsx "$CAND_XLSX" \
  --outdir candidate_db

echo
echo "=============================="
echo "  STAGE B: Priors"
echo "=============================="
python src/02_build_priors.py \
  --genes candidate_db/genes.csv \
  --out candidate_db/gene_prior_table.csv

echo
echo "=============================="
echo "  STAGE C: Load TCGA/Xena TSV"
echo "=============================="
python src/03_load_tcga_from_files.py \
  --rna "$TCGA_RNA" \
  --mirna "$TCGA_MIRNA" \
  --clinical "$TCGA_CLIN" \
  --outdir "$PROCESSED"

echo
echo "=============================="
echo "  STAGE D: Program Scores"
echo "=============================="
python src/04_signature_scores.py \
  --expr "$PROCESSED/tcga_rna.csv" \
  --genes candidate_db/genes.csv \
  --out "$RESULTS/program_scores.csv"

echo
echo "=============================="
echo "  STAGE E: Bridge Genes"
echo "=============================="
python src/05_gene_correlations.py \
  --expr "$PROCESSED/tcga_rna.csv" \
  --program "$RESULTS/program_scores.csv" \
  --genes candidate_db/genes.csv \
  --out "$RESULTS/gene_program_correlations.csv"

python src/06_merge_priors_and_correlations.py \
  --priors candidate_db/gene_prior_table.csv \
  --corr "$RESULTS/gene_program_correlations.csv" \
  --out "$RESULTS/final_ranked_targets.csv"

echo
echo "=============================="
echo "  STAGE F: Figures"
echo "=============================="
python src/20_plot_program_scatter.py \
  --program "$RESULTS/program_scores.csv" \
  --out "$FIGURES/Fig1_angio_vs_emt.png"

python src/21_plot_bridge_heatmap.py \
  --corr "$RESULTS/gene_program_correlations.csv" \
  --top 30 \
  --out "$FIGURES/Fig2_bridge_heatmap.png"

python src/22_plot_top_table.py \
  --ranked "$RESULTS/final_ranked_targets.csv" \
  --top 20 \
  --out "$FIGURES/Fig3_top_targets_table.png"

echo
echo "=============================="
echo "  STAGE G: miRNA Analyses"
echo "=============================="
python src/07_mirna_program_correlations.py \
  --mirna "$PROCESSED/tcga_mirna.csv" \
  --program "$RESULTS/program_scores.csv" \
  --out "$RESULTS/mirna_program_correlations.csv"

python src/08_mirna_bridge_gene_links.py \
  --mirna "$PROCESSED/tcga_mirna.csv" \
  --expr "$PROCESSED/tcga_rna.csv" \
  --bridge "$RESULTS/gene_program_correlations.csv" \
  --mirna_rank "$RESULTS/mirna_program_correlations.csv" \
  --out "$RESULTS/mirna_bridge_gene_links.csv"

echo
echo "=============================="
echo "  STAGE H: ML/DL on Omics"
echo "=============================="
python src/50_build_ml_features.py \
  --expr "$PROCESSED/tcga_rna.csv" \
  --mirna "$PROCESSED/tcga_mirna.csv" \
  --bridge_corr "$RESULTS/gene_program_correlations.csv" \
  --mirna_rank "$RESULTS/mirna_program_correlations.csv" \
  --top_genes 50 --top_mirna 50 \
  --out "$RESULTS/ml_features.csv"

python src/51_make_labels.py \
  --program "$RESULTS/program_scores.csv" \
  --out "$RESULTS/ml_labels.csv"

python src/52_train_ml_models.py \
  --features "$RESULTS/ml_features.csv" \
  --labels "$RESULTS/ml_labels.csv" \
  --target y_coupled_highhigh \
  --out "$RESULTS/ml_perf_coupled.csv"

python src/60_train_dl_multimodal.py \
  --features "$RESULTS/ml_features.csv" \
  --labels "$RESULTS/ml_labels.csv" \
  --target y_coupled_highhigh \
  --epochs 60

echo
echo "✅ Omics pipeline completed."
echo "Key outputs:"
echo " - $RESULTS/final_ranked_targets.csv"
echo " - $RESULTS/program_scores.csv"
echo " - $RESULTS/gene_program_correlations.csv"
echo " - $RESULTS/mirna_bridge_gene_links.csv"
echo " - $FIGURES/Fig1_angio_vs_emt.png"
echo " - $FIGURES/Fig2_bridge_heatmap.png"
echo " - $FIGURES/Fig3_top_targets_table.png"

# ---------- Optional WSI Stage ----------
if [[ "$RUN_WSI" == "1" ]]; then
  echo
  echo "=============================="
  echo "  STAGE I: Histopathology WSI"
  echo "=============================="

  for s in \
    src/70_wsi_tile_extract.py \
    src/71_wsi_embed_resnet50.py \
    src/72_wsi_aggregate_slide_features.py \
    src/73_map_wsi_to_tcga_samples.py \
    src/74_train_wsi_classifier.py \
    src/75_train_multimodal_omics_wsi.py
  do
    need_py "$s"
  done

  python - <<'PY'
import sys
try:
    import openslide, cv2, torch
except Exception as e:
    print("❌ WSI stage requires openslide-python + opencv-python + torch.")
    print("Install:")
    print("  pip install openslide-python opencv-python torch torchvision")
    print("And system:")
    print("  sudo apt-get update && sudo apt-get install -y openslide-tools")
    sys.exit(1)
print("✅ WSI dependencies OK")
PY

  # ensure slides exist
  if ! ls wsi/slides/*.svs >/dev/null 2>&1; then
    echo "❌ No .svs slides found in wsi/slides/"
    echo "Put TCGA H&E slides (*.svs) there or skip by running: bash run_all.sh"
    exit 1
  fi

  python src/70_wsi_tile_extract.py \
    --slides_dir wsi/slides \
    --outdir wsi/tiles \
    --tile 256 --level 1 --stride 256 --max_tiles 3000

  python src/71_wsi_embed_resnet50.py \
    --tiles_dir wsi/tiles \
    --outdir wsi/embeddings \
    --batch 64

  python src/72_wsi_aggregate_slide_features.py \
    --emb_dir wsi/embeddings \
    --out wsi/slide_features/wsi_slide_features.csv

  python src/73_map_wsi_to_tcga_samples.py \
    --wsi_features wsi/slide_features/wsi_slide_features.csv \
    --program "$RESULTS/program_scores.csv" \
    --out "$RESULTS/wsi_plus_program.csv"

  python src/74_train_wsi_classifier.py \
    --wsi_program "$RESULTS/wsi_plus_program.csv" \
    --epochs 60 \
    --out "$RESULTS/wsi_auc.csv"

  python src/75_train_multimodal_omics_wsi.py \
    --omics_features "$RESULTS/ml_features.csv" \
    --wsi_program "$RESULTS/wsi_plus_program.csv" \
    --out "$RESULTS/multimodal_auc.csv"

  echo "✅ WSI stage completed."
  echo "WSI outputs:"
  echo " - $RESULTS/wsi_auc.csv"
  echo " - $RESULTS/multimodal_auc.csv"
fi

echo
echo "🎉 ALL DONE."
