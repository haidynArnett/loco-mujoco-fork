# H1 style evaluation

Scores H1 walking policies trained on `h1_style_data`: every method and the expert the same way, from joint positions
only (never the policy's Q(c|s) or the discriminator).

| Path | What it is |
|---|---|
| `code/rollout_eval.py`, `map_codes.py`, `check_rollout_file.py` | Record a saved agent, map InfoGAIL codes to styles, check the rollout files. |
| `code/evaluate.py`, `render_rollout.py` | Metrics M1–M8 (CSV tables, `report.md`, figures); videos, filmstrips and user-study clips. |
| other `code/*.py` | Shared modules, `reference/` rebuild (`make_expert_*.py`), tests (`run_tests.py`). |
| `reference/` | Expert reference values, strides and rollouts. |
| `prompts/text_eval.json` | Frozen language prompts: 4 training templates and 4 held-out paraphrases per style. |
| `examples/` | Test outputs and `cond_file_example.json`. |
| `fork_patches/` | Lets GAIL train on our file; already applied. |
| `results/K_s8/` | Our best InfoGAIL K run (seed s8) and the results of all 24 K seeds. |

Run the scripts from this folder in bash (Git Bash on Windows): `rollout_eval.py`, `map_codes.py` and
`check_rollout_file.py` in the fork environment (JAX and the team fork), the others in a metrics environment (numpy,
pandas, matplotlib, mujoco, imageio, pillow).

## Quick start

```bash
AGENT=/path/to/InfoGAILJax_saved.pkl
NAME=infogail_t0
TS=0                                     # training seed

# 1. record (fork environment)
# on a GPU: export XLA_FLAGS=--xla_gpu_deterministic_ops=true   (reproducible recordings)
export H1_XML=$(python -c "import loco_mujoco_models as m, os; print(os.path.join(os.path.dirname(m.__file__), 'unitree_h1', 'h1.xml'))")
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 1000 --out runs/calib_$NAME.npz
python -X utf8 code/map_codes.py runs/calib_$NAME.npz --out runs/code_map_$NAME.json
MAP="--code-map runs/code_map_$NAME.json"; A=code0; B=code1
# if map_codes.py printed "no map":  MAP=""
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 0 $MAP --out runs/$NAME.npz
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 0 $MAP --alpha-grid $A,$B,11 --out runs/${NAME}_alpha.npz
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 0 $MAP --switch $A,$B,10 --switch $B,$A,10 --out runs/${NAME}_switch.npz

# GAIL (one pkl with 3 training seeds)
GAIL_AGENT=/path/to/GAILJax_saved.pkl
for i in 0 1 2; do python -X utf8 code/rollout_eval.py --agent $GAIL_AGENT --train_seed_index $i --seed 0 --out runs/gail_t$i.npz; done
python -X utf8 code/check_rollout_file.py runs/*.npz --traj ../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz

# 2. score (metrics environment)
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/gail_t*.npz runs/infogail_t*.npz --out results

# 3. look (metrics environment)
python -X utf8 code/render_rollout.py runs/$NAME.npz --list --stomp
python -X utf8 code/render_rollout.py runs/gail_t0.npz runs/$NAME.npz@$A,$B --out results/gail_vs_${NAME}_ep0.mp4
```

- Results: `results/report.md`, `results/*.csv`, `results/fig_*.png`.
- `map_codes.py` prints which code is March and a margin; below 0.3 the codes barely differ in style.
- More training seeds: repeat with `NAME=infogail_t1; TS=1` and so on. A pkl with `n_seeds` > 1 needs
  `--train_seed_index i` on every `rollout_eval.py` line, with `TS=i`.
- If a pkl does not load here, record on the training machine and copy the `.npz` files.

## Metrics

Strides count from 2 s on, up to 0.5 s before a fall, so read the style metrics next to M1. `stomp_score`: 0 = typical
Neutral, 1 = typical March; above 0.5 counts as March. A fall: pelvis height outside the data range ±0.3 m (the same
rule for every agent), a pelvis tilt over 30°, or an invalid state. CIs: 95% bootstrap over episodes.

- M1 Stability: fall rate, time to fall, distance, walking success (no fall, at least 5 strides).
- M2 Style accuracy: share of strides on the commanded side of 0.5, balanced over the styles (chance 0.5).
- M3 Distance to the expert: Fréchet distance on 9 stride features to expert strides of the commanded style.
- M4 Attributes: knee and hip flexion, foot clearance, elbow bend, cadence, touch-down speed.
- M5 Confounds: how well speed and turn rate alone predict the style (0.5 = no confound); codes can differ in these
  instead of gait.
- M6 Language: M2 on the training templates and held-out paraphrases.
- M7 Interpolation: median stomp as the condition is mixed between the styles (Spearman ρ, span, largest jump).
- M8 Switching: share that switches when the command changes at 10 s, latency, falls.

## GAIL and the language policy

Train GAIL in `examples/training_examples/jax_gail/`, with 3 seeds in one job (separate jobs get the same seeds):
`python experiment.py experiment.custom_traj_path=../../../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz experiment.env_params.goal_type=NoGoal experiment.total_timesteps=100e6 experiment.n_seeds=3`

The language policy's input must be the 49-dim NoGoal observation followed by the text vector. Give the 16 texts of
`prompts/text_eval.json`, each with its `vector`, as the `--cond_file` (format: `examples/cond_file_example.json`):

```bash
# if rollout_eval.py notes that the pkl stores no trajectory sha1, add --traj ../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz
LANG_AGENT=/path/to/the_language_checkpoint.pkl
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --out runs/lang_t0.npz
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --alpha-grid neutral_t1,stomp_t1,11 --out runs/lang_t0_alpha.npz
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --switch neutral_t1,stomp_t1,10 --switch stomp_t1,neutral_t1,10 --out runs/lang_t0_switch.npz
# then add runs/lang_t*.npz to the evaluate.py line
```
