#!/usr/bin/env bash
# Train 3 seeds at once (one job, vmapped on the GPU).
#
#   ./run_3_seeds.sh                        # seeds 1-3
#   ./run_3_seeds.sh experiment.seed_offset=3   # seeds 4-6; any other Hydra override works the same way
#
# Needs the micromamba env:  micromamba activate imitation
set -euo pipefail
cd "$(dirname "$0")"

export MUJOCO_GL=egl                          # off-screen video at the end (no display needed)
export XLA_PYTHON_CLIENT_PREALLOCATE=false    # use only the memory the run needs
export WANDB_MODE="${WANDB_MODE:-offline}"    # set WANDB_MODE=online to sync to wandb

mkdir -p logs
log="logs/3seeds_$(date +%Y-%m-%d_%H-%M-%S).log"
echo "logging to $log"
python experiment.py experiment.n_seeds=3 "$@" 2>&1 | tee "$log"
