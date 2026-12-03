#!/bin/bash
# ESM-2 650M per-protein embeddings on one GPU (ZHAW HPC).
# Full run:  sbatch esm2.slurm
# Test run:  sbatch --export=ALL,LIMIT=50,OUT=esm2_test.h5 --time=00:30:00 esm2.slurm
#SBATCH --job-name=esm2
#SBATCH --partition=earth-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/cfs/earth/scratch/gioratri/adl_esm2/logs/esm2_%j.out
#SBATCH --error=/cfs/earth/scratch/gioratri/adl_esm2/logs/esm2_%j.err

set -euo pipefail
WORK=/cfs/earth/scratch/gioratri/adl_esm2
source /cfs/software/uss/2022/spack/linux-rocky8-x86_64/gcc-9.4.0/miniconda3-4.12.0-7riiqd3uthjsmxqkabjrfhfxhyh5epcl/etc/profile.d/conda.sh
conda activate /cfs/earth/scratch/gioratri/.conda/envs/esm2

export HF_HOME=$WORK/hf_cache      # model was downloaded here on the login node
export HF_HUB_OFFLINE=1            # compute nodes do not need internet

cd $WORK
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python 06_esm2_embeddings.py --fasta sequences.fasta --out ${OUT:-esm2_per_protein.h5} ${LIMIT:+--limit $LIMIT}
