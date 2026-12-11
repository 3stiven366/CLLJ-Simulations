#!/bin/bash -l
#SBATCH --partition=mpi
#SBATCH --account=c6601
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --job-name=Analysis_CLLJ_N2
#SBATCH --output=Analysis_CLLJ_N2_%j.log
#SBATCH --mail-user=estiven.hernandez@ucr.ac.cr
#SBATCH --mail-type=END,FAIL


cd ~/fluidsim_pixi/env-fluidsim-mpi
eval "$(pixi shell-hook)"


RUN_DIR=/home/estiven.hernandez/Sim_data/barotropic_cllj_W_N/Experimento1


cd ~/Inestabilidad_Barotropica/analysis
srun --mpi=pmix python processing_data.py "$RUN_DIR"

