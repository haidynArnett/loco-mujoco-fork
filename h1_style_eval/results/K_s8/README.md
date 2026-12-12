# InfoGAIL K, seed s8

Our best InfoGAIL K run, picked from 24 seeds: `conf_K.yaml` with seed s8 (`experiment.seed_offset=80`), trained in
deterministic mode. Report it together with all 24 (`seeds_24.md`).

| File | Content |
|---|---|
| `training_output/` | The run's Hydra folder without `.hydra/hydra.yaml` (local paths): agent `InfoGAILJax_saved.pkl`, `training_metrics.npz`, `experiment.log`, `.hydra/config.yaml`, `.hydra/overrides.yaml`. |
| `code_map_i3det_Kgpind_ctr_spd5_s8.json` | From calibration rollouts: `code0` = Neutral, `code1` = March. |
| `eval/` | Scores: expert vs. s8, 32 episodes of 20 s per code. |
| `eval_m7_m8/` | Scores: interpolation (M7) and switching (M8). |
| `K_s8_codes.mp4`, `K_s8_codes_strip.png` | Expert March, expert Neutral, s8 March, s8 Neutral: episode 3, 2–10 s (strip 4.0–5.2 s). |
| `seeds_24.md` | The four checks and all 24 seeds. |

Agent sha1 `cff9fca8cdfee8d575426fb2c6b75171c3865dc8`, training data sha1 `602b84f44c3724d52cc4832c7e9f20744ff1f130`.
The reports call the method `InfoGAIL-K-v3-gpind-center-speed5-det`.

## Commands

From `h1_style_eval/`: step 1 of the Quick start in `h1_style_eval/README.md` without the GAIL lines, with
`AGENT=results/K_s8/training_output/InfoGAILJax_saved.pkl NAME=K_s8 TS=8`, on a GPU with its `XLA_FLAGS` line. Then, in
the metrics environment (output in `runs/`, so nothing here is overwritten):

```bash
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/K_s8.npz --out runs/eval_K_s8 --no-figures
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/K_s8_alpha.npz runs/K_s8_switch.npz --out runs/eval_m7_m8_K_s8 --no-figures
V=(reference/expert_rollouts_20s.npz@stomp,neutral runs/K_s8.npz@stomp,neutral --names expert "InfoGAIL K (s8)" --match index --episode 3 --cols 1)
python -X utf8 code/render_rollout.py "${V[@]}" --start 2 --seconds 8 --out runs/K_s8_codes.mp4
python -X utf8 code/render_rollout.py "${V[@]}" --filmstrip 6 --start 4 --seconds 1.2 --out runs/K_s8_codes_strip.png
```
