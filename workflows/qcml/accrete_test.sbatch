#!/bin/bash
#SBATCH --job-name=qcml-acctest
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
ROOT=${QCML_ROOT}
source $ROOT/venv/bin/activate
cd $ROOT/ext/coresets
module load gcc 2>&1 | tail -1; module load cuda/12.9.1 2>&1 | tail -2
which nvcc gcc ninja; nvcc --version | tail -2
export CUDA_HOME=$(dirname $(dirname $(which nvcc))) TORCH_EXTENSIONS_DIR=$ROOT/ext/torch_extensions
export PYTHONPATH=$ROOT/ext/coresets/src
echo "== single"; time python examples/accrete_example.py single 2>&1 | tail -25
echo "== sharded"; time torchrun --nproc_per_node=2 examples/accrete_example.py sharded 2>&1 | tail -25
echo "== fps floor 0.218"
cd $ROOT/code
python -I 10_fps.py $ROOT --floor 0.218 --name qcml_fps_0218 --minutes 40 2>&1 | grep -v Warn | tail -25
