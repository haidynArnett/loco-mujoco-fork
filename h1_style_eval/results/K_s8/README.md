# InfoGAIL K, seed s8

Our best InfoGAIL K run: `conf_K.yaml` with seed s8 (`experiment.seed_offset=80`), trained in deterministic mode on
`h1_neutral_march_100hz_pinstraight.npz`. It is our pick from 24 seeds (`seeds_24.md`).

| File | Content |
|---|---|
| `training_output/` | The run's Hydra output folder: agent `InfoGAILJax_saved.pkl`, per-update training metrics `training_metrics.npz`, `experiment.log`, `.hydra/config.yaml`, `.hydra/overrides.yaml` (`.hydra/hydra.yaml` left out: Hydra's own settings and local paths). |
| `code_map_i3det_Kgpind_ctr_spd5_s8.json` | Which code is which style, from the calibration rollouts (rollout seed 1000). |
| `eval/` | `evaluate.py` report and tables, expert vs s8: 32 episodes of 20 s per code, rollout seed 0. |
| `eval_m7_m8/` | The same for interpolation (M7, 11 alphas) and switching (M8, switch at 10 s). |
| `K_s8_codes.mp4` | Expert March, expert Neutral, s8 March code, s8 Neutral code: episode 3, 2–10 s. |
| `K_s8_codes_strip.png` | The same, 6 frames from 4.0 to 5.2 s. |
| `seeds_24.md` | The four checks and the results of all 24 seeds. |

Agent sha1 `cff9fca8cdfee8d575426fb2c6b75171c3865dc8`, training data sha1 `602b84f44c3724d52cc4832c7e9f20744ff1f130`.
In the reports the method is called `InfoGAIL-K-v3-gpind-center-speed5-det`; `code0` is Neutral and `code1` is March.

## Commands

From `h1_style_eval/`, with the two environments and `H1_XML` of the Quick start in `../../README.md`.
Everything is written to `runs/` (not tracked), so the files here stay as they are.

```bash
AGENT=results/K_s8/training_output/InfoGAILJax_saved.pkl
TRAJ=../h1_style_data/data/h1_neutral_march_100hz_pinstraight.npz
export XLA_FLAGS=--xla_gpu_deterministic_ops=true    # as for these recordings

# record (fork environment)
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed 8 --seed 1000 --traj $TRAJ --out runs/calib_K_s8.npz
python -X utf8 code/map_codes.py runs/calib_K_s8.npz --out runs/code_map_K_s8.json
MAP="--code-map runs/code_map_K_s8.json"
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed 8 --seed 0 --traj $TRAJ $MAP --out runs/K_s8.npz
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed 8 --seed 0 --traj $TRAJ $MAP --alpha-grid neutral,stomp,11 --out runs/K_s8_alpha.npz
python -X utf8 code/rollout_eval.py --agent $AGENT --train-seed 8 --seed 0 --traj $TRAJ $MAP --switch neutral,stomp,10 --switch stomp,neutral,10 --out runs/K_s8_switch.npz

# score and render (metrics environment)
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/K_s8.npz --out runs/eval_K_s8 --no-figures
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/K_s8_alpha.npz runs/K_s8_switch.npz --out runs/eval_m7_m8_K_s8 --no-figures
V=(reference/expert_rollouts_20s.npz@stomp,neutral runs/K_s8.npz@stomp,neutral --names expert "InfoGAIL K (s8)" --match index --episode 3 --cols 1)
python -X utf8 code/render_rollout.py "${V[@]}" --start 2 --seconds 8 --out runs/K_s8_codes.mp4
python -X utf8 code/render_rollout.py "${V[@]}" --filmstrip 6 --start 4 --seconds 1.2 --out runs/K_s8_codes_strip.png
```

## Rules

- Report s8 together with the 24-seed result (10 of 24 passed), not alone.
- Retraining with `experiment.seed_offset=80` in normal GPU mode gives a different run.
- `--save-q-logits` stops with an error for this agent: its Q reads a 15-frame window of 6 joint angles.
