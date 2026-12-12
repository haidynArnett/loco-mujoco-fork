# H1 style data

Unitree H1 clips retargeted from the 100STYLE dataset: Neutral (normal walking) and March (high knees, bent-arm swing).

| Path | What it is |
|---|---|
| `data/h1_neutral_march_100hz_pinstraight.npz` | Train every method on this file. Turns removed before retargeting (stance feet stay planted). |
| `data/h1_neutral_march_100hz_straight.npz` | Turns removed after retargeting (stance feet slide). |
| `data/h1_neutral_march_100hz.npz` | Turns kept. LocoMuJoCo `Trajectory`, 100 Hz; clip 0 = Neutral (118.6 s), clip 1 = March (104.4 s); `split_points = [0, 11861, 22298]`. The evaluation reference is built from it. |
| `data/h1_neutral_march_report.json` | Conversion report of that file. |
| `data/raw_30hz/*.npz` | 30 Hz retargeted clips (`qpos`, `qvel`). |
| `labels/stride_labels.csv` | One row per stride: style, gait features, `stomp_score`, text. |
| `labels/style_summary.csv` | Median gait features per style. |
| `labels/text_templates.json` | Four text instructions per style. |
| `preview/neutral_vs_march.mp4`, `.gif` | Side-by-side video (left Neutral, right March). |
| `code/` | Retargeting, labelling, checking and conversion scripts. |
| `code/locomujoco_patch/` | Custom-data patch for `jax_infogail`, already applied. |

## Training

InfoGAIL: `examples/training_examples/jax_infogail/README.md`; GAIL and the language policy: `h1_style_eval/README.md`.
The pinstraight file needs this repository's `loco_mujoco`: without the `traj.py` fix, the root-rotation termination
never fires on it.
