# H1 style data: normal walking vs. high-knee marching

Two walking styles for the Unitree H1 in LocoMuJoCo, retargeted from the 100STYLE motion-capture dataset:
**Neutral** (normal walking) and **March** (high knees, bent-arm swing). Same actor and speed, so the clips differ
mainly in style.

| Path | What it is |
|---|---|
| `data/h1_neutral_march_100hz_straight.npz` | **Train on this file.** The file below with the turns taken out (both clips walk along +x). |
| `data/h1_neutral_march_100hz.npz` | LocoMuJoCo `Trajectory`, 100 Hz. Clip 0 = Neutral (118.6 s), clip 1 = March (104.4 s), `split_points = [0, 11861, 22298]`. |
| `data/h1_neutral_march_report.json` | Conversion report of that file. |
| `data/raw_30hz/*.npz` | The retargeted clips at 30 Hz (`qpos`, `qvel`). |
| `labels/stride_labels.csv` | One row per stride: style, gait features, `stomp_score` (0 = typical Neutral, 1 = typical March), text. |
| `labels/style_summary.csv` | Median of each gait feature per style. |
| `labels/text_templates.json` | Four text instructions per style. |
| `preview/neutral_vs_march.mp4`, `.gif` | Side-by-side video (left Neutral, right March). |
| `code/` | Retargeting, labelling, checking and conversion scripts; usage at the top of each. |
| `code/locomujoco_patch/` | Lets `jax_infogail` train on a custom file; already applied in this repository. |

## Training

From the repository root:

```bash
cd examples/training_examples/jax_infogail
python experiment.py experiment.custom_traj_path=../../../h1_style_data/data/h1_neutral_march_100hz_straight.npz
python eval.py --path <run folder>/InfoGAILJax_saved.pkl     # replay a saved agent
```
