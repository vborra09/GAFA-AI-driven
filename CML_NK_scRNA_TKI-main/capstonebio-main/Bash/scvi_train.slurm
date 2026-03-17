#!/bin/bash
#SBATCH -J scvi_train
#SBATCH -p quartz
#SBATCH -A vborra
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o scvi_train.%j.out
#SBATCH -e scvi_train.%j.err

cd /N/slate/n/vborra/NK_export_scvi

module load python/3.10 || true
source ~/miniconda3/etc/profile.d/conda.sh
conda activate scvi-env

python scvi_train.py
