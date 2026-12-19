#!/bin/bash
#SBATCH --job-name=final_brackets
#SBATCH --output=final_brackets_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=03:00:00
##SBATCH --account=rcstudents
##SBATCH --qos=rcstudents
#
# Find the information for the brackets still left in the Methods (read-only).
# Writes <project>/results/final_brackets_<date_time>/FINAL_BRACKETS.md and a zip of it.
#
# Files (unzip final_brackets_finder.zip in the project folder and they land here):
#     src/paper1/verification/resolve_final_brackets.py
#     src/paper1/verification/run_resolve_final_brackets.sh    this file
#
# Run from the project folder:
#     cd /blue/rcstudents/sr.das/oscc_project
#     sbatch src/paper1/verification/run_resolve_final_brackets.sh
#     squeue -u $USER
#     cat final_brackets_<jobid>.log
#
# Options are passed on, for example:
#     sbatch src/paper1/verification/run_resolve_final_brackets.sh --puram-table puram_2017_tableS5.xlsx
#     sbatch src/paper1/verification/run_resolve_final_brackets.sh --github-user <name> --author "Das, Sreyashi"
#     sbatch src/paper1/verification/run_resolve_final_brackets.sh --only fig9d
#
# Downloads (Xena, LinkedOmics, KEGG, Crossref, GitHub, Zenodo) need internet. If the report says they failed,
# run those sections on a login node, where they take a minute or two:
#     bash src/paper1/verification/run_resolve_final_brackets.sh --only mirna,cptac,code,refs

set -eo pipefail

PROJECT="${PROJECT:-/blue/rcstudents/sr.das/oscc_project}"
CONDA_ENV="${CONDA_ENV:-oscc_env}"
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

echo "== Start $(date '+%Y-%m-%d %H:%M:%S')   host $(hostname)   job ${SLURM_JOB_ID:-none}"
if [[ ! -d "$PROJECT" ]]; then
    echo "ERROR: project folder not found: $PROJECT (edit PROJECT near the top of this file)"
    exit 2
fi
cd "$PROJECT"

SCRIPT=""
for c in "$PROJECT/src/paper1/verification/resolve_final_brackets.py" "$SUBMIT_DIR/resolve_final_brackets.py" \
         "$SUBMIT_DIR/src/paper1/verification/resolve_final_brackets.py"; do
    if [[ -f "$c" ]]; then SCRIPT="$c"; break; fi
done
if [[ -z "$SCRIPT" ]]; then
    echo "ERROR: resolve_final_brackets.py not found in $PROJECT/src/paper1/verification/"
    echo "       Upload final_brackets_finder.zip to $PROJECT and run:  unzip -o final_brackets_finder.zip"
    exit 2
fi
echo "== Code: $SCRIPT"

if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
        # shellcheck source=/dev/null
        if [[ -f "$f" ]]; then source "$f" >/dev/null 2>&1 || true; break; fi
    done
fi
have_module=0
if type module >/dev/null 2>&1; then have_module=1; fi

ok() { "$1" -c 'import sys, numpy, pandas, scipy; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; }

PY=""
if [[ $have_module -eq 1 ]]; then
    module load python >/dev/null 2>&1 || true
fi
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && ok "$(command -v "$c")"; then PY="$(command -v "$c")"; break; fi
done
if [[ -z "$PY" && $have_module -eq 1 ]]; then
    module load conda >/dev/null 2>&1 || true
    eval "$(conda shell.bash hook 2>/dev/null)" >/dev/null 2>&1 || true
    if conda activate "$CONDA_ENV" >/dev/null 2>&1 && ok "$(command -v python)"; then PY="$(command -v python)"; fi
fi
if [[ -z "$PY" ]]; then
    echo "ERROR: no Python 3.8+ with numpy, pandas and scipy (try: module load python)"
    exit 3
fi
echo "== Python: $PY ($("$PY" -c 'import sys, pandas; print(sys.version.split()[0], "| pandas", pandas.__version__)'))"
if "$PY" -c 'import gseapy' >/dev/null 2>&1; then
    echo "== gseapy found: ssGSEA is included in the Fig. 9D search"
else
    echo "   Note: gseapy not found, so ssGSEA is left out of the Fig. 9D search."
fi
# R on the PATH for the default query; the script also loads the R module named in your job scripts
if [[ $have_module -eq 1 ]]; then module load R >/dev/null 2>&1 || true; fi

set +e
"$PY" "$SCRIPT" --project "$PROJECT" "$@"
status=$?
set -e
if [[ $status -ne 0 ]]; then
    echo "== ERROR: stopped with exit status $status; see the messages above."
    exit "$status"
fi
echo "== Open FINAL_BRACKETS.md (path above), or download the .zip next to its folder."
echo "== Done $(date '+%Y-%m-%d %H:%M:%S')"
