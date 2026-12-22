#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=qcml-a4
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=qcml-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "run-$SLURM_JOB_ID"
cd "run-$SLURM_JOB_ID"
ln -s ../{madcore_scaled,candidates,cand_index,ckpt_k19}.npy .
cp ../{distance.cu,compare.py,pilot.sbatch} .
# Only two devices are required. The partition allocates whole GH200 nodes.
nvidia-smi --query-gpu=name,memory.total --format=csv
nvcc -arch=sm_90 -O3 --shared -Xcompiler -fPIC distance.cu -o distance.so
python -B compare.py fresh 0 16384 >fresh.log 2>&1 &
fresh=$!
python -B compare.py replay 1 16384 >replay.log 2>&1 &
replay=$!
status=0
wait "$fresh" || status=1
wait "$replay" || status=1
cat fresh.log replay.log
if [[ -s fresh.csv && -s replay.csv ]]; then
    python -B compare.py summary
    tail -10 comparison.csv
fi
exit "$status"
