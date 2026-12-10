#!/bin/bash
#SBATCH --job-name=yolo-plate
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/%u/MScThesis/training/plate/slurm-%j.out
#SBATCH --error=/scratch/%u/MScThesis/training/plate/slurm-%j.err

# Load Python module
module load Python/3.12.3-GCCcore-13.3.0

# Activate virtual environment
source /home2/$USER/MScThesis/.venv/bin/activate

# Move to project directory
cd /home2/$USER/MScThesis

# Run training
python -u experiments/train_yolo_plate.py
