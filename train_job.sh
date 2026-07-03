#!/bin/bash
#SBATCH --job-name="ro47020_radar"
#SBATCH --partition=gpu-a100-small
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --account=education-me-courses-ro47020

EXP_NAME=${1:?"Error: You must provide an experiment name. Usage: sbatch script.sh <name>"}

# Now you can have empty lines and comments
module load 2024r1 miniconda3/4.12.0 cuda/12.5

# Initialize conda
source $(conda info --base)/etc/profile.d/conda.sh
conda activate amp

# Run the training
srun --mpi=pmix python src/tools/train.py \
    exp_id=$EXP_NAME \
    batch_size=4 \
    num_workers=2 \
    epochs=12