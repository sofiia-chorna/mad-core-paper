#!/bin/bash
#SBATCH --job-name=qcml-run
#SBATCH --account=cosmo
#SBATCH --partition=rtx6000
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH --mem=180G
#SBATCH --output=${QCML_ROOT}/logs/%x-%j.out
# usage: sbatch run.sbatch auto|featurize|nn     (resumable; resubmit until complete)
# PROCS = featurization processes per GPU, MAXATOMS = atoms per batch
STAGE=${1:-featurize}
PROCS=${PROCS:-4}
MAXATOMS=${MAXATOMS:-80000}
ROOT=${QCML_ROOT}
cd $ROOT/code
source $ROOT/venv/bin/activate
NBLOCKS=341
if [ "$STAGE" = auto ]; then
    if [ $(ls $ROOT/features | grep -c "npz$") -lt $NBLOCKS ]; then STAGE=featurize
    elif [ $(ls $ROOT/nn 2>/dev/null | grep -c "npz$") -lt $NBLOCKS ]; then STAGE=nn
    else STAGE=final; fi
fi
NGPU=$(nvidia-smi -L | wc -l)
echo "stage $STAGE on $(hostname), $NGPU gpus"; date
# only one job runs at a time under the debug QoS: locks left behind are stale
if [ "$STAGE" = featurize ]; then
    rm -f $ROOT/features/*.lock $ROOT/features/*.tmp*
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    for g in $(seq 0 $((NGPU - 1))); do
        for p in $(seq $PROCS); do
            CUDA_VISIBLE_DEVICES=$g python -I 03_featurize.py $ROOT --minutes 50 \
                --max-atoms $MAXATOMS > $ROOT/logs/feat_${SLURM_JOB_ID}_${g}_${p}.log 2>&1 &
        done
    done
elif [ "$STAGE" = final ]; then
    python -I 06_summary.py $ROOT --features && python -I 07_select.py $ROOT \
        && python -I 07_energy.py $ROOT && touch $ROOT/out/DONE
else
    rm -f $ROOT/nn/*.lock $ROOT/nn/*.tmp*
    python -I 05_nn.py $ROOT prepare
    export OMP_NUM_THREADS=8
    for g in $(seq 0 $((NGPU - 1))); do
        extra=""; [ $g = 0 ] && extra="--check"
        CUDA_VISIBLE_DEVICES=$g python -I 05_nn.py $ROOT run --minutes 45 $extra \
            > $ROOT/logs/nn_${SLURM_JOB_ID}_${g}.log 2>&1 &
    done
fi
wait
date
echo "features $(ls $ROOT/features 2>/dev/null | grep -c npz) nn $(ls $ROOT/nn 2>/dev/null | grep -c npz)"
