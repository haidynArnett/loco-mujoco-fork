# H1 style data: normal walking vs. high-knee marching

Two walking styles for the Unitree H1 in LocoMuJoCo, retargeted from the 100STYLE motion-capture dataset:
**Neutral** (normal walking) and **March** (high knees, bent-arm swing). Same actor and speed, so the clips differ
mainly in style.

| Path | What it is |
|---|---|
| `data/h1_neutral_march_100hz_pinstraight.npz` | **Train on this file** (used by `conf_K.yaml`). The same clips with the turns taken out *before* retargeting, so the retargeting keeps the stance feet planted (median stance-foot slide about 3 cm/s). |
| `data/h1_neutral_march_100hz_straight.npz` | The file below with the turns taken out after retargeting (both clips walk along +x); the stance feet slide (median about 12 cm/s). |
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
python experiment.py --config-name conf_K                   # K setting, trains on the pinstraight file
python eval.py --path <run folder>/InfoGAILJax_saved.pkl     # replay a saved agent
```

Settings and options: `examples/training_examples/jax_infogail/README.md`.

- Train every method (InfoGAIL, GAIL, language policy) on the pinstraight file with this repository's `loco_mujoco`.
  Its `traj.py` takes the sign of the root-rotation centroid from the data; with older code the 30° root-rotation
  termination never fires on this file. Nothing changes for the other two files.
