# H1 style data: normal walking vs. high-knee marching

Two walking styles for the Unitree H1 in LocoMuJoCo, retargeted from the 100STYLE motion-capture dataset:
**Neutral** (normal walking) and **March** (high knees, bent-arm swing, harder foot strikes). Same actor, same
capture area, same walking speed, so the main difference between the two clips is the style.

## Contents

| Path | What it is |
|---|---|
| `data/h1_neutral_march_100hz.npz` | LocoMuJoCo `Trajectory` (saved with `Trajectory.save`). Clip 0 = Neutral (118.6 s), clip 1 = March (104.4 s), 100 Hz, full body/site kinematics, `split_points = [0, 11861, 22298]`. Ready for `CustomDatasetConf`. |
| `data/h1_neutral_march_report.json` | Conversion report (joint ranges, qvel check, root height range). File paths in it are relative to `data/` (e.g. `raw_30hz/...`) or bare file names, never absolute paths. |
| `data/raw_30hz/*.npz` | Retargeter output at 30 Hz: `qpos (T,26)`, `qvel (T,25)`, `joint_names`, `frequency`, `split_points`, human stance flags. Loads with `allow_pickle=False`. |
| `labels/stride_labels.csv` | One row per stride (180 strides). Frame indices refer to the 30 Hz raw files. Columns: style, H1-measured gait features, `stomp_score`, `turn_deg`, `straight`, `text`. |
| `labels/style_summary.csv` | Median of each feature per style. |
| `labels/text_templates.json` | Four text instructions per style. |
| `preview/neutral_vs_march.mp4` / `.gif` | Side-by-side H1 rendering (left Neutral, right March). |
| `code/` | Retargeter, labelling and checking scripts, the LocoMuJoCo trajectory converter, and a patch for the InfoGAIL training script. |
| `code/render_compare.py` | Renders `preview/` from the two 30 Hz files (command in *Reproducing*). |
| `code/validate_lafan1.py` | The LAFAN1 check in *How it was made*. Its extra inputs and its output are listed in *Reproducing*. |
| `code/locomujoco_patch/patched_files/` | The three `jax_infogail` files (`conf.yaml`, `experiment.py`, `eval.py`) with the patch applied, for reference. |

## Training on it

1. In this repository (the team fork) the patch `code/locomujoco_patch/infogail_custom_traj.patch` is already
   applied, with the GAIL patch of `h1_style_eval/`: there is nothing to apply. It adds `experiment.custom_traj_path`
   to `conf.yaml`, builds `CustomDatasetConf` from that path in `experiment.py` and `eval.py`, and names the
   expert-data cache after the file content. Without the patch, a stale `expert_traj.npz` is silently reused.
   `code/locomujoco_patch/patched_files/` holds the three patched `jax_infogail` files. To use the data with another
   copy of the fork at commit 2cc1c05, put this folder at its root as `h1_style_data/` and run, in the root of the
   fork, `git apply --check h1_style_data/code/locomujoco_patch/infogail_custom_traj.patch`, then
   `git apply h1_style_data/code/locomujoco_patch/infogail_custom_traj.patch`; `git status` then lists `.gitignore`
   and the three `jax_infogail` files as modified. If that copy has an earlier version of the patch applied, first
   restore the files from 2cc1c05: `git checkout 2cc1c05 -- .gitignore examples/training_examples/jax_infogail`.
2. Run (shown for this folder at the root of the fork as `h1_style_data/`):
   `cd examples/training_examples/jax_infogail && python experiment.py experiment.custom_traj_path=../../../h1_style_data/data/h1_neutral_march_100hz.npz`
   Give the path relative to the folder you start in, as here, not as an absolute path: Hydra writes it as typed
   into `outputs/<run>/.hydra/config.yaml` and `overrides.yaml`, and wandb into the run's config. The agent is saved
   without local folders: its config holds the file's path relative to the repository root, e.g.
   `h1_style_data/data/h1_neutral_march_100hz.npz` (only the file name for a file outside the repository), and the
   file's sha1 in `experiment.custom_traj_sha1`.
3. Replay with `python eval.py --path <run folder>/InfoGAILJax_saved.pkl`. It looks for the trajectory at the saved
   path from the repository root (agents saved by the earlier patch: at their absolute path); for a file elsewhere
   add `--traj /path/to/h1_neutral_march_100hz.npz`. If the file's sha1 differs from the saved one, `eval.py` stops
   (with `--traj` it warns and goes on).
4. Hydra and wandb record local paths on their own: `outputs/<run>/.hydra/` holds the launch and output folders and
   your command line. The fork's `experiment.py` sends wandb the absolute path of the saved agent (`agent_save_path`,
   with your user name and folders); wandb keeps it and your command line in `wandb/` and in your wandb account. The
   fork git-ignores `outputs/`, `multirun/` and `wandb/`: never force-add them, and share only the `*_saved.pkl`. An
   agent saved by an earlier version of the patch (no `custom_traj_sha1` in its config) is the exception: its config
   holds the data file's absolute path, with your user name and folders. Do not share or commit it; retrain, or send
   rollouts recorded with `h1_style_eval/code/rollout_eval.py`, which name the data by file name and sha1 only. After
   a crash, `experiment_crash.log` in the launch folder holds a traceback with local paths; the patch git-ignores it,
   so never force-add it.
5. Without the patch you must pass `CustomDatasetConf(traj=Trajectory.load(path))` in code and delete
   `expert_traj.npz`. A path string does not work, because `CustomDatasetConf` only accepts a `Trajectory` object.

Tested on Windows, CPU only, with JAX 0.10.2, MuJoCo 4.1.0 and the fork at 2cc1c05:
- 32/32 environment checks pass for both `MjxUnitreeH1` and `UnitreeH1`. They cover the expert dataset (22296 × 49), reset observation equal to the expert observation, MimicReward 0.9998 at the reference state, and cache round trip.
- An InfoGAIL smoke run (2 updates) gives finite metrics.
- Step 1 for a copy of the fork at 2cc1c05 and step 2 as written (2026-12-05), on a clean copy with this folder and `h1_style_eval/` at its root, with tiny settings (4 envs, 112 timesteps): exit code 0. The data loads, the agent is saved, validation metrics are logged, and the policy video is recorded and compressed. The agent's config holds `custom_traj_path = h1_style_data/data/h1_neutral_march_100hz.npz` and the file's sha1, the expert cache is `expert_traj_custom_175417e51841.npz`, and Hydra's `config.yaml` and `overrides.yaml` hold the path as typed, with no local folder.
- The same run with an absolute path to this file saves the same config and gives the same weights; with a copy of the file outside the repository, only `h1_neutral_march_100hz.npz` is saved, again with the same weights.
- Step 3 with the viewer stubbed out: `eval.py` loads the file from the saved path, from `--traj`, and for agents of the earlier patch from their absolute path. It stops with a message asking for `--traj` when the file is missing or its sha1 differs; with `--traj` it only warns.
- After a forced crash (missing data file), `experiment_crash.log` holds a traceback with local paths, and `git status` lists it, the cache and `outputs/` as ignored.

## Style contrast on H1 (median per stride)

| | Neutral | March |
|---|---|---|
| strides (turning < 30°) | 84 (29) | 96 (42) |
| speed (m/s) | 0.71 | 0.70 |
| cadence (steps/min) | 86 | 116 |
| stride length (m) | 1.04 | 0.79 |
| peak knee flexion (deg) | 63 | 91 |
| peak hip flexion (deg) | 28 | 52 |
| peak lowest-sole height in swing (cm) | 4.5 | 13.6 |
| touch-down speed of the sole (m/s) | 0.31 | 0.61 |
| elbow bend (deg) | 6 | 61 |

`stomp_score` combines knee lift, hip flexion and clearance: 0 = typical Neutral stride, 1 = typical March stride.
On this score, single strides of the two styles do not overlap at the 0.5 threshold.

## How it was made

- **Source.** 100STYLE `Neutral_FW` and `March_FW`, trimmed with the official `Frame_Cuts.csv` and resampled from 60 to 30 Hz.
- **Retargeting** (`code/retarget_h1.py`, no SMPL body model):
  - The human skeleton is scaled by H1 leg length / human leg length (0.920).
  - Frame-by-frame damped-least-squares IK on the LocoMuJoCo H1 MJCF matches segment directions (thigh, shank, upper arm, forearm), pelvis orientation (trunk lean becomes pelvis pitch, because H1 has no spine), torso heading and ankle angle.
  - A contact pass pins the stance foot, keeps the sole on the floor and level, and enforces swing clearance.
  - A light zero-phase smoothing follows.
  - Joint ranges are respected. The IK also keeps the arms at least 6° abducted, so they do not pass through the thighs, and does not hyper-extend the elbows.
- **Validation against LocoMuJoCo's own LAFAN1-H1 retargets** (`code/validate_lafan1.py`; same source motion; 3 segments, including a stooped walk and a fast walk):
  - Joint angles: hip flexion, knee and ankle r = 0.92–1.00 (mean offsets within ±5.5°); arms r = 0.90–0.98.
  - Pelvis pitch: r = 1.00.
  - Stance-foot slide median is 1.7–6.8 cm/s, against 2.6–7.0 cm/s for the reference.
- **Quality of the delivered clips:**
  - No floor penetration and no joint outside the MJCF ranges.
  - Stance-foot slide median 3.3–3.6 cm/s.
  - At least 1 cm mid-swing clearance in 97–100% of swings.
  - Arm–body contact in 0.6–0.7% of frames.
  - Root acceleration p99: 7.5–7.7 m/s² horizontal, 3.2–4.1 m/s² vertical.
  - qvel matches finite differences of qpos, using the MuJoCo convention.

## Caveats

- **One actor, about 2 minutes per style.** Left/right mirroring could double the data if needed (not done).
- **Mostly curved paths.** The capture area is small and the actor walks in loops: only 29 of 84 Neutral and 42 of 96 March strides turn less than 30°. Both styles share this.
  - Do not mix these clips with LocoMuJoCo's default `walk` clip (a straight, constant 1.5 m/s walk). Speed and turning would then dominate the style signal.
  - Root-rotation termination is effectively off for these clips (heading spread 359°); termination comes from root height only.
- **What "March" means.** 100STYLE defines it as "high knees, swing arms at elbows". On H1, sole touch-down speed is also about 2× Neutral's, and in these clips every March stride is above the fastest Neutral stride. Still, a kinematic reference does not carry impact forces, so knee lift and arm swing are the most reliable cues.
- **Slightly slower than the human.** Foot pinning slows the robot by up to about 6% relative to the leg-scaled human speed. The effect is the same for both styles.
- **Existing config issue.** `validation.joints_to_ignore` in `conf.yaml` lists `pelvis_*` joints that do not exist in H1.
- **Installing the fork on Windows** needed two workarounds:
  - `GIT_LFS_SKIP_SMUDGE=1` when cloning. The fork's LFS images are missing on the server, so this affects every platform.
  - `orbax-checkpoint==0.11.32`, because of the Windows path-length limit.

  The final video step of `experiment.py` also needs `ffmpeg`.

## License and attribution

Derived from **100STYLE** by Ian Mason, Sebastian Starke and Taku Komura (2022)
(https://www.ianxmason.com/100style/, Zenodo 8127870), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes made: only the `Neutral_FW` and `March_FW` clips are used;
they were trimmed with `Frame_Cuts.csv`, resampled (60 to 30 Hz, then 100 Hz), retargeted to the Unitree H1 robot
model and kept within its joint ranges (see *How it was made*).
Cite: Mason, Starke, Komura. *Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations and
Local Motion Phases.* Proc. ACM Comput. Graph. Interact. Tech. 5(1), 2022.

## Reproducing

The scripts take a root folder containing:
- `h1m/unitree_h1/h1.xml` with its `assets/`, and `h1m/common/` (all from https://github.com/robfiras/loco-mujoco-models);
- `data/style100_fw/<Style>_FW.bvh` and `Frame_Cuts.csv` (from 100STYLE.zip);
- `analysis/gait2.py` (a copy is in `code/`).

The retargeter only needs `mujoco`, `numpy` and `pandas`; `imageio` is needed for the video. Steps, run in `code/`:

```
python run_style100_h1.py <root> <out_dir> Neutral March          # retarget to H1 (30 Hz npz)
python eval_quality.py <root> <out_dir>/100style_*_FW_h1.npz       # physical checks
python make_labels.py <root> <out_dir> <neutral.npz>:neutral <march.npz>:stomp
python render_compare.py <root> ../preview/neutral_vs_march.mp4 8 <neutral.npz> <march.npz>   # also writes the .gif
```

The trajectory is made from the 30 Hz files in `data/raw_30hz/`. Run this in `data/`, in an environment with the team
fork installed:

```
python ../code/make_locomujoco_traj.py raw_30hz/100style_Neutral_FW_h1.npz raw_30hz/100style_March_FW_h1.npz -o h1_neutral_march_100hz.npz --joint-range clip --report h1_neutral_march_report.json
```

It rewrites the two shipped files in `data/`. With JAX 0.10.2 and MuJoCo 4.1.0 the `.npz` comes out byte-identical,
and the report differs only in `seconds`.

`validate_lafan1.py <root> <take> <start_s> <dur_s>` (the LAFAN1 check) also needs `data/lafan1_walk_bvh/<take>.bvh`
(LAFAN1) and `data/lafan1_h1/<take>.npz` (LocoMuJoCo's H1 version of the take) in the root folder. It writes
`val_<take>_<start_s>.npz` into `<root>/retarget/`, which must exist.

Other BVH sources work the same way: `retarget_h1.SKELETONS` has joint maps for LAFAN1, 100STYLE and the SMPL-X
skeleton used by MotionPersona.
