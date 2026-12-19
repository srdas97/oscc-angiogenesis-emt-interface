#!/bin/bash
#SBATCH --job-name=methods_verif
#SBATCH --output=logs/methods_verification_%j.out
#SBATCH --error=logs/methods_verification_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=02:00:00
##SBATCH --account=rcstudents
##SBATCH --qos=rcstudents

# Read-only check of the Methods placeholders and the Author checklist.
# It writes only to results/methods_verification_<date_time>/ inside the project.
#
# Submit from the project root:
#   cd /blue/rcstudents/sr.das/oscc_project
#   sbatch src/paper1/verification/run_methods_verification.sbatch
#
# Extra options are passed through to the Python script, for example:
#   sbatch src/paper1/verification/run_methods_verification.sbatch --hgnc data_raw/annotation/hgnc_complete_set.txt
#   sbatch src/paper1/verification/run_methods_verification.sbatch --sections G,I,J
#
# Reference lookups need internet; run them on a login node instead (takes ~1 min):
#   python src/paper1/verification/oscc_methods_verification.py --sections K --references

set -eo pipefail

PROJECT=/blue/rcstudents/sr.das/oscc_project
ENV_NAME=oscc_env   # EDIT: name or path of the conda environment used for the final runs
R_MODULE=R          # EDIT: the R module used for estimate / InstaPrism (for example R/4.4)

cd "$PROJECT"
mkdir -p logs

module purge
module load conda
eval "$(conda shell.bash hook)" 2>/dev/null || true
conda activate "$ENV_NAME"

echo "Host: $(hostname)   Start: $(date)"
echo "Python: $(which python)"
python --version
module list 2>&1 || true

python src/paper1/verification/oscc_methods_verification.py \
    --project "$PROJECT" \
    --r-module "$R_MODULE" \
    "$@"

echo "End: $(date)"
