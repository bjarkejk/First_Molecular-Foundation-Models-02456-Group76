#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_eval_conformers
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 01:00
#BSUB -o outputs/cyp_%J.out
#BSUB -e outputs/cyp_%J.err
set -euo pipefail

# Run directories separated by spaces, chosen at submission:
#   bsub -env "RUNS=runs/regression/atom_jepa/<run> runs/classification/atom_jepa/<run>" < eval_conformers.sh
RUNS="${RUNS:?Set RUNS}"
SPLIT="${SPLIT:-val}"  # test only for the final comparison

cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
for run in $RUNS; do
    echo "== $run"
    python -u eval_conformers.py "$run" --split "$SPLIT"
done
