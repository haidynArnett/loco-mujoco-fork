# Final models

Artifacts from the latest InfoGAIL and LInfoGAIL `conf_K` runs. Each model folder contains its checkpoint, run config, per-update training metrics, W&B final summary (including validation measures), and rollout videos.

| Model | Training return | Validation return | Checkpoint | W&B run |
|---|---:|---:|---|---|
| InfoGAIL | 198.15 | NaN in the final W&B summary | `InfoGAIL/InfoGAILJax_saved.pkl` | [dashing-blaze-19](https://forge.coreweave.com/wandb/elec-skills/infogail/runs/osgnr9ud) |
| LInfoGAIL | 243.54 | 25.25 | `LInfoGAIL/LInfoGAILJax_saved.pkl` | [twilight-wildflower-10](https://forge.coreweave.com/wandb/elec-skills/linfogail/runs/9yy3rd9y) |

Both runs reached 99,979,264 environment steps. `training_metrics.npz` contains the per-update training series; `wandb-summary.json` contains the final W&B summary and validation similarity measures. InfoGAIL's validation episode return and length are NaN in that summary, though its validation distance measures are present.

## Rollout videos

- InfoGAIL: `InfoGAIL/walking.mp4` (code 0) and `InfoGAIL/marching.mp4` (code 1).
- LInfoGAIL: `LInfoGAIL/walking.mp4` ("walk normally") and `LInfoGAIL/marching.mp4` ("march with high knees").

Each video records a 10,000-step rollout. FFmpeg was unavailable during rendering, so the videos were saved without compression.
