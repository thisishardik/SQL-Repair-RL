#!/bin/bash

#SBATCH --job-name={model}_{job}_{task}
#SBATCH --mail-user=hardiksr@uw.edu
#SBATCH --mail-type=FAIL,END

#SBATCH --account=ifml1
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --mem=100GB
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=6
#SBATCH --time=24:00:00

#SBATCH --chdir=/mmfs1/home/hardiksr/repository/SQL-Repair-RL
#SBATCH --export=all
#SBATCH --output=/gscratch/stf/hardiksr/sql-repair-rl/logs/{model}_{task}_{account}_{partition}.out
#SBATCH --error=/gscratch/stf/hardiksr/sql-repair-rl/logs/{model}_{task}_{account}_{partition}.err

source /mmfs1/home/hardiksr/.bashrc
cd /mmfs1/home/hardiksr/repository/SQL-Repair-RL/scripts
conda activate sql-repair-rl
module load cuda gcc

