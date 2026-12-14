#!/usr/bin/env bash
# 20 s evaluation of a language-conditioned agent on the 16 frozen prompts: build the condition file, record the
# rollouts, score them (M1-M6). Output in runs/ (not committed).
#
#   ./run_lang_eval.sh AGENT.pkl ALGO_CLASS NAME [extra rollout files to score alongside]
#
#   ./run_lang_eval.sh ../final_models/LInfoGAIL/LInfoGAILJax_saved.pkl LInfoGAILJax linfogail
#   ./run_lang_eval.sh ../examples/training_examples/jax_clip_supervision/outputs/2026-12-13/18-46-43/CLIPEncoderSupervisionJax_saved.pkl \
#       CLIPEncoderSupervisionJax clip_encoder
#   ./run_lang_eval.sh <agent> LInfoGAILJax linfogail runs/clip_encoder.npz    # score next to another method
#
# Writes runs/NAME_conds.json, runs/NAME.npz (rollouts, about 200 MB), runs/eval_NAME/ (report.md, CSVs).
# Env vars: TRAIN_SEED (default 0, the agent's training seed label), SEED (default 0, start states; keep 0 to match
# the other methods), N_ENVS (default 32).
#
# Needs the micromamba env:  micromamba activate imitation
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -lt 3 ]; then
    sed -n 2,16p "$0"; exit 1
fi
AGENT="$1"; ALGO="loco_mujoco.algorithms:$2"; NAME="$3"; shift 3
TRAIN_SEED="${TRAIN_SEED:-0}"; SEED="${SEED:-0}"; N_ENVS="${N_ENVS:-32}"
TRAJ=../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz

export H1_XML="${H1_XML:-$(python -c "import loco_mujoco_models as m, os; print(os.path.join(os.path.dirname(m.__file__), 'unitree_h1', 'h1.xml'))")}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p runs

echo "=== 1/3 condition vectors for the 16 prompts"
python -X utf8 code/make_lang_conds.py --agent "$AGENT" --algo "$ALGO" --out "runs/${NAME}_conds.json"

echo "=== 2/3 rollouts: 16 prompts x $N_ENVS episodes x 20 s"
python -X utf8 code/rollout_eval.py --agent "$AGENT" --algo "$ALGO" --loader native --traj "$TRAJ" \
    --cond_file "runs/${NAME}_conds.json" --method "$NAME" --train-seed "$TRAIN_SEED" --seed "$SEED" \
    --n_envs "$N_ENVS" --out "runs/${NAME}.npz"

echo "=== 3/3 scores"
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz "runs/${NAME}.npz" "$@" \
    --out "runs/eval_${NAME}" --no-figures

echo
grep -A6 "^| method | seeds" "runs/eval_${NAME}/report.md" | grep -v "^|---" | cut -d'|' -f2-10
echo
echo "full report: $(pwd)/runs/eval_${NAME}/report.md"
