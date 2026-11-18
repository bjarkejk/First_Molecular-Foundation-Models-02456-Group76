#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_conformers
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:00
#BSUB -o outputs/cyp_conformers_%J.out
#BSUB -e outputs/cyp_conformers_%J.err
set -euo pipefail

# Submit from the starter directory, after prepare_data.sh has finished:  bsub < make_conformers.sh
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Rerunning reuses existing files in data/conformers_multi/.
python -u make_conformers.py --data data --n 10 --workers 8 --seed 42
