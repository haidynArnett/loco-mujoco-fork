#!/usr/bin/env bash
# Train one seed in chunks and keep a checkpoint after every chunk (training resumes from the previous chunk's full
# state: policy, critic, posterior, optimizer moments and update counters).
#
#   ./run_checkpoints.sh                                    # conf_K, 10 chunks x 10M steps = 100M
#   CHUNKS=5 CHUNK_STEPS=20e6 ./run_checkpoints.sh          # 5 checkpoints, 20M apart
#   ./run_checkpoints.sh experiment.seed_offset=10          # another seed (one seed per call: n_seeds must be 1)
#   CONFIG=conf ./run_checkpoints.sh                        # another config
#
# Extra Hydra overrides only shape chunk 1: a resumed chunk keeps the checkpoint's configuration and changes only the
# number of steps. Each chunk compiles again (about a minute). Chunks are 348 updates for 10M steps, so 10 chunks are
# 3480 updates against 3487 for one 100M run.
#
# Output: checkpoints/<date_time>/chunk_NN/CLIPSupervisionJax_saved.pkl (+ training_metrics.npz, .hydra/), one log per
# chunk, and training_metrics_all.npz + summary.csv from merge_checkpoint_metrics.py.
#
# Needs the micromamba env:  micromamba activate imitation
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${CONFIG:-conf_K}"
CHUNKS="${CHUNKS:-10}"
CHUNK_STEPS="${CHUNK_STEPS:-10e6}"

export MUJOCO_GL=egl                          # off-screen rendering
export XLA_PYTHON_CLIENT_PREALLOCATE=false    # use only the memory the run needs
# No persistent compilation cache: the training program contains host callbacks (progress bar, metric logging), and
# JAX hashes their in-process pointers into the cache key, so a new process never finds a cached entry.
export WANDB_MODE="${WANDB_MODE:-online}"    # set WANDB_MODE=online to sync to wandb

out="$PWD/checkpoints/$(date +%Y-%m-%d_%H-%M-%S)"
export WANDB_RUN_GROUP="ckpt_$(basename "$out")"   # the chunks' wandb runs are grouped together
mkdir -p "$out"
echo "checkpoints in $out  ($CHUNKS x $CHUNK_STEPS steps, --config-name $CONFIG)"

prev=""
for i in $(seq 1 "$CHUNKS"); do
    dir="$out/chunk_$(printf %02d "$i")"
    args=(--config-name "$CONFIG" "hydra.run.dir=$dir" "experiment.total_timesteps=$CHUNK_STEPS"
          "experiment.record_video=false")
    [ -n "$prev" ] && args+=("experiment.resume_path=$prev")
    echo "=== chunk $i / $CHUNKS ${prev:+(resume from $prev)}"
    python experiment.py "${args[@]}" "$@" 2>&1 | tee "$out/chunk_$(printf %02d "$i").log"
    prev="$(ls "$dir"/*_saved.pkl 2>/dev/null | head -1)"   # <AlgorithmClass>_saved.pkl
    if [ -z "$prev" ]; then
        echo "chunk $i saved no agent; stopping (see $out/chunk_$(printf %02d "$i").log)"
        exit 1
    fi
done

python merge_checkpoint_metrics.py "$out"
