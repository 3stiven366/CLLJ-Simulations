#!/bin/bash
#SBATCH --job-name=fluidsim_test
#SBATCH --partition=debug
#SBATCH --account=c6601
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --nodes=1
#SBATCH --time=00:03:00
#SBATCH --output=test_CLLJ_N2_%j.log
#SBATCH --mail-user=estiven.hernandez@ucr.ac.cr
#SBATCH --mail-type=END,FAIL


cd ~/fluidsim_pixi/env-fluidsim-mpi
eval "$(pixi shell-hook)"

cd ~/Inestabilidad_Barotropica/simulation
srun --mpi=pmix python CLLJ_simulation.py


