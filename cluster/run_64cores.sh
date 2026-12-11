#!/bin/bash -l
#SBATCH --partition=mpi
#SBATCH --account=c6601
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --job-name=CLLJ_N2
#SBATCH --output=CLLJ_N2_Forcing_Off%j.log
#SBATCH --mail-user=estiven.hernandez@ucr.ac.cr
#SBATCH --mail-type=END,FAIL

set -e

cd ~/fluidsim_pixi/env-fluidsim-mpi
eval "$(pixi shell-hook)"

export RUN_PATH_FILE=~/run_path_${SLURM_JOB_ID}.txt


cd ~/Inestabilidad_Barotropica/simulation

srun --mpi=pmix python CLLJ_simulation.py

RUN_DIR="$(cat "$RUN_PATH_FILE")"

cd ~/Inestabilidad_Barotropica/analysis
srun --mpi=pmix python processing_data.py "$RUN_DIR"
