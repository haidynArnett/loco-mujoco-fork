# H1 style evaluation

Scores H1 walking policies trained on `h1_style_data` (**Neutral** = normal walking, **March** = high knees, bent-arm
swing). Policies are recorded in the simulator, and one script scores every method and the expert data the same
way. All metrics come from joint positions; the policy's Q(c|s) and the discriminator are never used.

| Path | What it is |
|---|---|
| `code/rollout_eval.py` | Records rollouts of a saved GAIL, InfoGAIL or condition-vector agent. |
| `code/map_codes.py` | Maps InfoGAIL codes to styles from a calibration run. |
| `code/check_rollout_file.py` | Checks a rollout file. |
| `code/evaluate.py` | Metrics M1–M8: CSV tables, `report.md`, figures. Full definitions at the top of the file. |
| `code/render_rollout.py` | Side-by-side videos, filmstrips and unlabelled user-study clips. |
| `code/gait_metrics.py`, `style_metrics.py`, `rollout_io.py`, `figures.py` | Gait features, statistics, file I/O (rollout file format at the top of `rollout_io.py`), plots. |
| `code/make_expert_reference.py`, `make_expert_rollouts.py` | Rebuild `reference/` from `h1_style_data`. |
| `code/make_test_rollouts.py`, `run_tests.py` | Evaluator tests. |
| `reference/` | Expert reference values, expert strides, and the expert clips as rollouts (`expert_rollouts_20s.npz`). |
| `prompts/text_eval.json` | Frozen language prompts: 4 training templates and 4 held-out paraphrases per style. |
| `examples/` | Test outputs, `cond_file_example.json`, and `RESULTS_SANITY.md` (test results next to expected values). |
| `fork_patches/gail_custom_traj.patch` | Lets the fork's GAIL example train on our file; already applied in this repository. |
| `results/K_s8/` | Our best InfoGAIL K run (seed s8): agent, training output, scores, video, and all 24 seeds. |

Two Python environments: the **fork environment** (JAX and the team fork) for `rollout_eval.py`, `map_codes.py` and
`check_rollout_file.py`; a **metrics environment** (numpy, pandas, matplotlib, mujoco, imageio, pillow) for
`evaluate.py` and `render_rollout.py`. Run the commands from this folder in bash (Git Bash on Windows).

## Quick start

Set the three variables (and `GAIL_AGENT` below), then run the lines in order.

```bash
AGENT=/path/to/InfoGAILJax_saved.pkl     # the checkpoint as received
NAME=infogail_t0                         # method and training seed: names the files
TS=0                                     # training seed of this checkpoint

# 1. record (fork environment)
# on a GPU: export XLA_FLAGS=--xla_gpu_deterministic_ops=true   (reproducible recordings)
export H1_XML=$(python -c "import loco_mujoco_models as m, os; print(os.path.join(os.path.dirname(m.__file__), 'unitree_h1', 'h1.xml'))")
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 1000 --out runs/calib_$NAME.npz
python -X utf8 code/map_codes.py runs/calib_$NAME.npz --out runs/code_map_$NAME.json
MAP="--code-map runs/code_map_$NAME.json"; A=code0; B=code1
# only if map_codes.py printed "no map" (no code has strides):  MAP=""
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 0 $MAP --out runs/$NAME.npz
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 0 $MAP --alpha-grid $A,$B,11 --out runs/${NAME}_alpha.npz
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed $TS --seed 0 $MAP --switch $A,$B,10 --switch $B,$A,10 --out runs/${NAME}_switch.npz

# GAIL (retrained with goal_type NoGoal): one condition, no codes
GAIL_AGENT=/path/to/GAILJax_saved.pkl
python -X utf8 code/rollout_eval.py --agent $GAIL_AGENT --train-seed 0 --seed 0 --out runs/gail_t0.npz
python -X utf8 code/check_rollout_file.py runs/*.npz --traj ../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz

# 2. score (metrics environment): the expert row, GAIL and every InfoGAIL file in one table
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/gail_t*.npz runs/infogail_t*.npz --out results

# 3. look (metrics environment)
python -X utf8 code/render_rollout.py runs/$NAME.npz --list --stomp
python -X utf8 code/render_rollout.py runs/gail_t0.npz runs/$NAME.npz@$A,$B --out results/gail_vs_${NAME}_ep0.mp4
```

- Results: `results/report.md`, tables `results/*.csv`, figures `results/fig_*.png`.
- `map_codes.py` prints which code is March and a margin; below 0.3 the codes barely differ in style.
- More training seeds: repeat with `NAME=infogail_t1; TS=1` and so on. For a checkpoint with `n_seeds` > 1, add
  `--train_seed_index i` to every `rollout_eval.py` line and set `TS=i`.
- If a pkl does not load here, run `rollout_eval.py` on the training machine and copy the `.npz` files.

## Metrics

Strides count from 2 s on, up to 0.5 s before a fall. `stomp_score` of a stride: 0 = typical Neutral, 1 = typical
March (knee lift, hip flexion, foot clearance); above 0.5 counts as March. A fall is env termination (pelvis
height outside the data range ±0.3 m, for every agent), a pelvis tilt over 30° or an
invalid state. CIs: 95% bootstrap over episodes.

| | Metric | Measures |
|---|---|---|
| M1 | Stability | Fall rate, time to fall, distance, walking success (no fall, at least 5 strides). |
| M2 | Style accuracy | Share of strides on the commanded side of 0.5, balanced over the two styles (chance 0.5). |
| M3 | Distance to the expert | Fréchet distance on 9 stride features to expert strides of the commanded style. |
| M4 | Attributes | Knee and hip flexion, foot clearance, elbow bend, cadence, touch-down speed. |
| M5 | Confounds | Speed and turn rate per style, and how well they alone predict the style (0.5 = no confound). |
| M6 | Language | M2 on the training templates and on the held-out paraphrases. |
| M7 | Interpolation | Median stomp as the condition is mixed from one style to the other (Spearman ρ, span, largest jump). |
| M8 | Switching | Command switched at 10 s: share that switches, latency, falls. |

## Training the other methods

- **GAIL:** in `examples/training_examples/jax_gail/`, train with
  `experiment.custom_traj_path=../../../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz experiment.env_params.goal_type=NoGoal`
  and everything else as in the InfoGAIL run, with `n_seeds: 3` in one job (separate jobs get the same seed).
- **Language policy:** its input must be the 49-dim NoGoal observation followed by the text vector. Give the 16 texts
  of `prompts/text_eval.json`, each with its `vector`, as a `--cond_file` (format: `examples/cond_file_example.json`).

## More commands

```bash
# language policy (fork environment); runs/lang_conds.json = the 16 texts with their vectors
LANG_AGENT=/path/to/the_language_checkpoint.pkl
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --out runs/lang_t0.npz
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --alpha-grid neutral_t1,stomp_t1,11 --out runs/lang_t0_alpha.npz
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --switch neutral_t1,stomp_t1,10 --switch stomp_t1,neutral_t1,10 --out runs/lang_t0_switch.npz
# then add runs/lang_t*.npz to the evaluate.py line

# load check of a new pkl, writes nothing (fork environment)
python -X utf8 code/rollout_eval.py --agent $AGENT --probe

# rebuild reference/ and run the tests (metrics environment)
python -X utf8 code/make_expert_reference.py
python -X utf8 code/make_expert_rollouts.py
python -X utf8 code/run_tests.py
```

## Reading the results

- Start with M1: the style metrics use only strides before a fall.
- Codes can differ in turning or speed instead of gait: check M5.
- `stomp_score` uses the legs only: report elbow bend (M4) next to M2.
- Training episodes end at 10 s and evaluation runs 20 s, so a fall soon after 10 s points to the horizon.
