#!/bin/bash
# Step 8 (Person 3) on the ZHAW HPC: one array task per split x model, so Biological Process
# (1,282 terms, 8 models) finishes in about an hour instead of six on a laptop.
#
#   sbatch --array=0-55 --export=ALL,ASPECT=P hpc/evaluate.slurm
#   python scripts/08_merge.py --aspect P        # afterwards: one table per kind
#   robustness: --export=ALL,ASPECT=P,MEASURE=bin_cov,SUFFIX=_cov, then 08_merge.py --suffix _cov
#
# Expects $WORK/repo with src/, scripts/, config.yaml and results/predictions/*.npz.
# Each task writes results/<name>_<aspect>__<split>__<model>.csv; the common n and the common
# terms for the cross-split comparison are computed over all splits in every task, so the
# pieces fit together.
#SBATCH --job-name=adl-eval
#SBATCH --partition=earth-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_%A_%a.out      # relative to the submit folder ($WORK/repo)

set -euo pipefail
WORK=/cfs/earth/scratch/$USER/adl
ASPECT=${ASPECT:-P}
SPLITS=(random_s1 random_s2 random_s3 identity_s1 identity_s2 identity_s3 time_$ASPECT)
MODELS=(freq diamond logreg mlp ens5 logreg-esm2 mlp-esm2 ens5-esm2)

i=${SLURM_ARRAY_TASK_ID}
split=${SPLITS[$((i / ${#MODELS[@]}))]}
model=${MODELS[$((i % ${#MODELS[@]}))]}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $WORK/repo
echo "$(date) $split $model"
$WORK/env/bin/python -u scripts/08_calibrate_evaluate.py --boot --aspect $ASPECT \
    --splits $split --models $model --suffix "${SUFFIX:-}__${split}__${model}" ${MEASURE:+--measure $MEASURE}
echo "$(date) done"
