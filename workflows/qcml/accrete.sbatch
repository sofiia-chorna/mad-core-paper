#!/bin/bash -l
#SBATCH --job-name=qcml-accrete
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
# Accretion of QCML onto MAD-CORE (resumable: resubmit until coreset.npy exists)
ROOT=${QCML_ROOT}
MAXK=${MAXK:-24}
module load gcc/14.3.0 cuda/12.9.1
source $ROOT/venv/bin/activate
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export TORCH_EXTENSIONS_DIR=$ROOT/ext/torch_extensions_$SLURM_JOB_PARTITION PYTHONPATH=$ROOT/ext/coresets/src
export CORESETS_FILL_CHUNK=256 CORESETS_BISECT_SEED=1
nvcc --version | tail -1
if [ ! -e $ROOT/ext/example_ok ]; then
    echo "== coresets example (single GPU)"
    (cd $ROOT/ext/coresets && python examples/accrete_example.py single 2>&1 | tail -22) && touch $ROOT/ext/example_ok
fi
cd $ROOT/code
[ -e $ROOT/out/accrete/candidates.npy ] || python 11_accrete.py $ROOT prepare
echo "== accretion, max_k $MAXK"; date
torchrun --nproc_per_node=2 11_accrete.py $ROOT run --max-k $MAXK 2>&1 | grep -v -E "UserWarning|warnings.warn"
date
