#!/bin/bash
#SBATCH --job-name=oscc_verify
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/oscc_verify_%j.out
#SBATCH --error=logs/oscc_verify_%j.err

set -eo pipefail

cd /blue/rcstudents/sr.das/oscc_project
module load python/3.12

python3 -I -u "oscc_verify_remaining.py" \
    --project "$PWD"
