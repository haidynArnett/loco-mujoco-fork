# H1 style evaluation: does the robot walk in the commanded style?

Evaluation of H1 walking policies trained on `h1_style_data` (**Neutral** = normal walking, **March** = high knees,
bent-arm swing). Policies are rolled out in the simulator and their states are saved in one file format. One set of
scripts then scores every method and the expert data in the same way: falls, style accuracy, distance to the expert
gait, single gait attributes, speed and turning confounds, language generalisation, interpolation and switching.
All metrics come from joint positions (qpos). The policy's own posterior Q(c|s) and the discriminator are never used
as metrics.

## Contents

| Path | What it is |
|---|---|
| `code/rollout_eval.py` | Records evaluation rollouts of a saved GAIL, InfoGAIL or condition-vector agent. Runs in the fork environment. |
| `code/check_rollout_file.py` | Checks a rollout file against the format below. |
| `code/map_codes.py` | Maps InfoGAIL codes to styles from a separate calibration run. |
| `code/evaluate.py` | Metrics M1–M8 for one or more rollout files: CSV tables, `report.md`, figures. |
| `code/render_rollout.py` | Labelled side-by-side videos, filmstrip PNGs and unlabelled user-study clips. Also reads the older prototype rollout files. |
| `code/gait_metrics.py`, `style_metrics.py`, `rollout_io.py`, `figures.py` | Strides and gait features from qpos, statistics, file I/O (with the helpers that keep local paths out of written files), plots. |
| `code/make_expert_reference.py`, `make_expert_rollouts.py` | Rebuild `reference/` from `h1_style_data`. |
| `code/make_test_rollouts.py`, `run_tests.py` | Synthetic rollouts and evaluator tests; the log goes to `examples/test_log.txt`. |
| `reference/expert_reference.json` | Stomp anchors, the fixed 9-feature scaler, per-style feature medians and quartiles, Fréchet noise floors, speed+turn classifier, pelvis tilt and height, the training text templates. |
| `reference/expert_strides_100hz.csv` | One row per expert stride (79 Neutral, 94 March): the comparison set for M3. |
| `reference/expert_rollouts_20s.npz` | The expert clips as rollouts (5 windows of 20 s per style), so the expert is scored like a policy. |
| `prompts/text_eval.json` | Frozen M6 prompts (version 1.1): the 4 training templates and 4 held-out paraphrases per style, one rationale per paraphrase. |
| `examples/` | `RESULTS_SANITY.md` (what every test produced, next to the expected values), a `--cond_file` example, short rollout files of the tiny test agents (they fall within 0.5 s), the evaluator test outputs and an expert render (`render_expert_*`). |
| `fork_patches/gail_custom_traj.patch` | Patch for the team fork (commit 2cc1c05): the GAIL example trains on our trajectory file, as the InfoGAIL patch does (see Protocol). |

`runs/` (rollout files) and `results/` (scores) are created by the commands below.

Two Python environments:
- the **fork environment** (JAX and the team fork) for `rollout_eval.py`. It also has numpy and pandas, so
  `map_codes.py` and `check_rollout_file.py` run there too;
- a **metrics environment** with numpy, pandas, matplotlib, mujoco, imageio (with imageio-ffmpeg) and pillow for
  `evaluate.py` and `render_rollout.py`. scipy and scikit-learn are not needed.

On Windows run Python with `-X utf8`. All commands below are for bash (Git Bash on Windows) and are run from this
folder (`h1_style_eval/`).

## Quick start: when a checkpoint arrives

Set the three variables (and `GAIL_AGENT` below), then run the lines in order.

```bash
AGENT=/path/to/InfoGAILJax_saved.pkl     # the checkpoint as received
NAME=infogail_t0                         # method and training seed: names the files
TS=0                                     # training seed of this checkpoint

# 1. record (fork environment)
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
python -X utf8 code/check_rollout_file.py runs/*.npz --traj ../h1_style_data/data/h1_neutral_march_100hz.npz

# 2. score (metrics environment): the expert row, GAIL and every InfoGAIL file in one table
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/gail_t*.npz runs/infogail_t*.npz --out results

# 3. look (metrics environment)
python -X utf8 code/render_rollout.py runs/$NAME.npz --list --stomp
python -X utf8 code/render_rollout.py runs/gail_t0.npz runs/$NAME.npz@$A,$B --out results/gail_vs_${NAME}_ep0.mp4
```

- Read `results/report.md` first; the numbers are in `results/methods.csv` (headline per method and training seed;
  column `seed` = training seed, `rollout_seed` in `episodes.csv`), `by_target.csv`, `summary.csv` (per condition),
  `summary_pooled.csv`, `interpolation*.csv`, `switching.csv`, `episodes.csv` and `strides.csv`; figures `fig_*.png`.
- `map_codes.py` prints the median stomp of each code, the mapping, the margin and its bootstrap stability. A margin
  below 0.3 is a warning: the codes barely differ in style. The report repeats them for a file recorded with
  `--code-map`. A partial map (one code has no strides) maps only the code that walks; M2 is n/a for the other one,
  and its margin is 2 × |median − 0.5| of the mapped code, not a difference between codes. The conditions keep their
  names `code0` / `code1` (hence `A=code0; B=code1`); the map only sets their target styles. With more than two
  codes, set A and B to a Neutral and a March code: `--alpha-grid` and `--switch` refuse two ends of the same style.
- Several training seeds: repeat with `NAME=infogail_t1; TS=1` and so on; `evaluate.py` reports each training seed,
  the pooled value and mean ± SD over seeds (the report says "k of N seeds" when a value exists for only some).
  A checkpoint that holds several seeds (`n_seeds` > 1 in its config) needs `--train_seed_index i` on every
  `rollout_eval.py` line, the calibration run included; without it `rollout_eval.py` stops. Set `TS=i` as well:
  the lines pass `--train-seed $TS`, which labels the file (the label defaults to `i` only without it), and
  `evaluate.py` pools files with the same label as one seed.
- The renderer needs the H1 model. The `export H1_XML=...` line takes it from the fork environment's
  `loco_mujoco_models`; it stays set when the same shell switches to the metrics environment. Elsewhere, give the
  path with `export H1_XML='...'` (single quotes keep Windows backslashes) or `--xml`.
- Time on the test laptop (CPU, E = 32 envs × 20 s): recording takes about 20 s and 12.2 MB per condition, plus
  20–25 s per call (start-up, env build, JIT): about 1 min for the two codes, 4 min and 134 MB for the 11 alphas,
  so about 6 min and 195 MB for the 16 texts of a language policy. The whole quick start took 8.9 min,
  `evaluate.py` 8 s of it (522 episodes).
- If the pkl does not load on this machine (other JAX / flax versions), run `rollout_eval.py` on the training machine
  and copy the `.npz` files.

## Rollout files

One `.npz` per method, training seed and rollout seed; it loads with `allow_pickle=False`. K conditions, T frames,
E envs.

| Field | Shape | Meaning |
|---|---|---|
| `qpos`, `qvel` | float32 (K,T,E,26), (K,T,E,25) | Root xyz, root quaternion wxyz, 19 joints (LocoMuJoCo H1 order). Frame 0 = reset state; frame t is at t / fps. |
| `absorbing` | bool (K,T,E) | Env terminal flag (pelvis height outside the data range ± 0.3 m). |
| `alive` | bool (K,T,E) | True until the first fall frame, never True again. |
| `cond` | float32 (K,T,d) | Condition vector given to the policy at frame t; d = 0 for an unconditioned policy. |
| `cond_names`, `target_style`, `text` | str (K,) | `target_style` is `neutral`, `stomp`, `unknown` (e.g. unmapped codes), or `neutral>stomp` / `stomp>neutral` for a switch. |
| `switch_step`, `alpha` | int, float (K,) | Frame of a command switch (−1 = none); interpolation weight (NaN = none). |
| `start_clip`, `start_frame` | int (E,) | Expert clip (0 = Neutral, 1 = March) and frame of env e's reset state; the same for all conditions. |
| `seed` | int | Rollout seed (`rollout_eval.py --seed`): it sets the start states. |
| `fps`, `method` | scalars | |
| `agent_path`, `traj_path` | str | File names of the agent pkl and the trajectory, without a folder (older files may hold absolute paths; readers accept both). |
| `agent_sha1`, `traj_sha1` | str, extra | sha1 of the pkl and of the trajectory file (`''` = unknown, as in older files): the agent's identity for code maps. Not in the expert file of `make_expert_rollouts.py` (no agent; left out so that `reference/expert_rollouts_20s.npz` is rebuilt byte for byte). |
| `train_seed` | int, extra | Training seed of the policy (`--train-seed`, default `--train_seed_index`). Statistics over seeds group by it; a file without it uses `seed`. |
| optional | | `env_done` (information only); `actions`; `q_logits` (diagnostics, never a metric); `cond_group`, `interp_group`; `meta_json` (recording details: a policy whose `goal_type` is not `NoGoal` gets a warning in the report, and a code map applied at recording is named there, with a warning when its `code_map.agent_match` says it is of another agent or cannot tell); `start_clip_k` / `start_frame_k` (K,E) when starts differ by condition, as in the expert windows (`start_clip` / `start_frame` are then −1). |

**Fall** = absorbing OR pelvis tilt > 30° OR a non-finite state OR a root quaternion whose norm is outside 1 ± 0.1
(e.g. all zeros), where pelvis tilt = arccos(1 − 2(qx² + qy²)), the angle between the pelvis axis and the vertical.
The episode ends at the first fall frame; the time to fall is that frame's time (frame / fps). There is no
auto-reset: every episode runs for T frames, past the env's 10 s training horizon.
`check_rollout_file.py FILE.npz --traj ../h1_style_data/data/h1_neutral_march_100hz.npz` checks all of this
(a unit quaternion while alive included) and that frame 0 equals the stated expert frame.

**No local paths.** The scripts write file names and sha1 hashes, never a folder of the machine (it shows the user
name and folder layout): in a rollout file `agent_path`, `traj_path` and every path in `meta_json` (the command
line, notes, the `--code-map` and `--cond_file` arguments, and the agent's training data as
`env.agent_traj_path` with `env.agent_traj_sha1`); likewise the `map_codes.py` JSON and the `evaluate.py` tables,
report, figures and printed notes. `key.csv` of `render_rollout.py` names a file as given when that is a relative
path without `..`, a home folder, `AppData` or the user name, else by its file name (plus `#` and 12 hex digits of
its sha1 when two files would get the same name). Names and texts (method, condition names, `text`) are written as
given. A path inside a text (a note, an exception text, repr, JSON) becomes its last part (`rollout_io.scrub_text`):
1. a URL-encoded path (`%5C`, `%2F` or `%3A` in it) is decoded first;
2. a quoted text (`'...'`, `"..."`, also with escapes such as `\\` or `\u00eb`) that starts with a path root
   (`C:\`, `C:/`, `\\server`, `/folder/`, `~/`, `~NAME/`, `../`, also after `file:`) or a known folder becomes its
   last part as a whole, whatever its folder names hold;
3. outside quotes, a path from a known folder (the working, home and temp folders and the paths the script was
   given, also escaped, without the drive or as `/c/...`) or from a drive, a server, `~` or `~NAME`, a home folder
   (`/home/NAME`, `/Users/NAME`, also after `C:` or `/c/`) or `../` runs on to the last `\` or `/` before the end of
   the line, a tab or one of `: " < > | ? *`; text between it and that separator goes with it; the file name after
   it ends at a space or one of `' " < > | ? * , ; ) ] }`;
4. any other absolute path (`/opt/x`, `\folder\x`, `cfg:/data/x`): a folder name ends at `:`, an unpaired `(` or
   one of `' " < > | ? * , ; ) ] }`, the file name also at a space;
5. this machine's user name next to a separator (`Users/NAME/x`, `D:\NAME`) takes the path around it with it;
   `~NAME`, a quoted `'NAME'` and a home folder itself become `~`.

Not removed: the last part of a path (a file name, or a folder's own name when the path ends at a folder), relative
paths without `..` (`runs/x.npz`), a folder name written without its separators, and, in step 4 only, the folder
names after such a stop character.
`check_rollout_file.py` warns when a string field (`meta_json` parsed) holds what its own detector (not the clean-up
above) finds: a drive (`C:\`, `C:/`, `C%3A%5C`), a server (`\\server\`, `//server/`), a `/` or `\` with two parts
after it (`/home/x`, `\data\x`), a home folder (`Users/NAME`, `home/NAME`, also after `C:` or `/c/`), `~/` or
`~NAME/`, `../`, a URL-encoded separator, a relative path of three parts or more (`a/b/c`), with separators also
doubled or `\u`-escaped; this machine's home or temp folder, its user name next to a separator, as `~NAME` or
quoted, and `AppData`. Files recorded before this rule hold such paths: re-record them before sharing. When the
only finding is a relative path of three parts, check that its folders are ones you chose (`--out runs/E4/x.npz`).

## Metrics

- **Strides.** `gait_metrics.py` finds strides from qpos alone, on all frames before the fall. It uses foot forward
  kinematics and stance detection by hysteresis on sole height and speed. A stride is two successive left
  touch-downs 0.5–2.2 s apart with one right touch-down in between.
- **Analysis window.** A stride counts if it starts at 2 s or later and ends before the end of the episode; in an
  episode with a fall, it must end more than 0.5 s before the fall. The first 2 s are the transition from the reset
  pose; the last 0.5 s before a fall is the stumble.
- **stomp_score** of a stride = mean over knee max, hip-flexion max and swing clearance of
  (x − Neutral median) / (March median − Neutral median). The anchors are fixed, from
  `h1_style_data/labels/style_summary.csv`. 0 = typical Neutral stride, 1 = typical March stride; > 0.5 counts as
  March. The arms are not in the score.
- **Walking success** = no fall and at least 5 strides in the window.
- **Headline conditions** (M1–M5): no switch and no interior alpha. An alpha 0 / 1 sweep end counts only when its
  method and training seed have no other headline conditions: recorded with the same rollout seed, the sweep ends
  repeat those episodes exactly and would be counted twice.
- **Statistics.** The unit is the episode. 95% CIs come from a percentile cluster bootstrap over episode slots
  (B = 1000), stratified by training seed. A slot is one env index of one file and is shared by all its conditions,
  so the paired design is kept. Each metric is given per training seed, pooled over seeds, and as mean ± SD of the
  per-seed values. Pooled CIs are stratified by training seed, so they show the variation between episodes; the
  mean ± SD shows the variation between seeds. A CI is n/a when fewer than 5 episode slots carry the value (e.g.
  strides from only a few surviving episodes) or when more than 5% of the bootstrap replicates leave it undefined;
  with E = 4 or 5 episodes per condition, as in the test files, most CIs are therefore n/a.

| | Metric | Definition | Expert |
|---|---|---|---|
| M1 | Stability | Fall rate; median time to fall = the time by which half of the episodes have fallen (Kaplan–Meier median: an episode without a fall is censored at its own horizon; shown as ≥ horizon when fewer than half fall); distance = path length of the smoothed pelvis track before the fall; walking success; in-place rate (walking success with median speed < 0.25 m/s). | 0 of 10 windows fall. Distance per 20 s: 12.3–14.0 m (Neutral), 9.7–14.0 m (March). Walking success 1.00. Pelvis tilt max 9.3° / 7.7° (limit 30°); height 1.02–1.07 m (limits 0.72–1.37 m). |
| M2 | Style accuracy | Stride accuracy = share of strides on the commanded side of 0.5. Balanced stride accuracy = mean of the Neutral and March accuracies (chance 0.5). Commanded-style success = walking success and episode median stomp on the commanded side. | Stride accuracy and success 1.00. Stride scores −0.20 to 0.15 (Neutral), 0.52 to 1.35 (March); episode medians −0.05 to 0.01 and 0.94 to 1.10. |
| M3 | Distance to the expert gait | Fréchet distance on 9 standardized stride features (cadence, stride length, knee max, hip flexion max, clearance, touch-down speed, elbow bend, shoulder swing, pelvis pitch). It compares 30 random rollout strides with 30 random expert strides of the commanded style; the value is the median of 100 draws. CI: each bootstrap replicate repeats the estimate (median of 25 draws of 30 distinct strides of the resampled episodes); n/a when more than 5% of the replicates have fewer than 30 distinct strides. The CI is conservative (wider than the spread of the point value over repeated rollouts), so compare the point value with the floor. | Noise floor in `reference/expert_reference.json` (two disjoint expert sets of 30, 1000 draws), used by `evaluate.py`: Neutral 0.41 (p95 0.91), March 0.68 (p95 1.08). Neutral vs. March: about 26. |
| M4 | Attributes | Per-stride medians of knee max, hip flexion max, swing clearance, elbow bend, cadence and touch-down speed. | Table below. |
| M5 | Confounds | Speed, turn rate and signed turn rate (+ = left) per commanded style. Balanced accuracy of a logistic regression that predicts the commanded style from these three (5-fold CV, folds by episode). | 0.71 / 0.70 m/s; 31 / 33 deg/s; signed +1.2 / −1.7 deg/s; classifier 0.50 (0.5 = no confound). |
| M6 | Language | M2 over the training templates and, separately, over the held-out paraphrases of `prompts/text_eval.json`, each balanced over the two styles. Other texts count in M1–M2 but not in M6. | No expert value; chance 0.50. |
| M7 | Interpolation | Conditions that mix the two style vectors with alpha = 0, 0.1, …, 1. Reports the Spearman ρ of median stomp vs. alpha, the span, the largest jump between neighbouring alphas divided by the span, and the fall rate per alpha. An alpha without strides (all its episodes fall early) makes the span n/a if it is an end and the jump ratio n/a anywhere; ρ then uses the alphas with strides. The CIs of ρ and of the jump ratio are n/a when an alpha has strides from fewer than 5 episodes. | No expert value. An even ramp gives ρ = 1 and jump/span = 0.1; a single step gives 1.0. |
| M8 | Switching | The command changes at `switch_step`. Stride accuracy before and after. Switched = two consecutive gait cycles (left touch-down to left touch-down) after the switch are strides on the new side of 0.5; a cycle the stride rules reject (an irregular transition step) counts as not new-style, and the report gives how many were rejected. Latency = time from the switch to the first of those two cycles, and the number of cycles before it. Rates are over all episodes (a fall before the switch counts as not switched). Switch success = switched and no fall within 5 s of the switch. A policy that returns to the old style after those two cycles still counts as switched; the accuracy after the switch shows it. | No expert value. |

Expert per-stride medians (whole clips, 100 Hz). `evaluate.py` reports the same columns for every method.

| | Neutral | March |
|---|---|---|
| strides | 79 | 94 |
| knee max (deg) | 62.7 | 90.7 |
| hip flexion max (deg) | 27.9 | 52.0 |
| swing clearance (cm) | 4.1 | 13.4 |
| elbow bend (deg) | 5.8 | 62.2 |
| cadence (steps/min) | 87.0 | 114.8 |
| touch-down speed (m/s) | 0.30 | 0.67 |
| speed (m/s) | 0.71 | 0.70 |
| turn rate (deg/s) | 31.2 | 33.4 |
| signed turn rate (deg/s, + = left) | +1.2 | −1.7 |
| stomp_score | −0.03 | 0.99 |

These values come from the evaluation's stride code on the 100 Hz trajectory, so they differ a little from the 30 Hz
labels in `h1_style_data/README.md`. `evaluate.py` on `reference/expert_rollouts_20s.npz` (57 + 77 strides) gives
values within 0.6 deg, cm or steps/min and 0.03 m/s of these, except the turn rates (Neutral 25.6 deg/s; signed
+2.9 / −0.6 deg/s). Its
Fréchet distances (0.25 / 0.48) are below the noise floor because those strides are also in the reference set;
with 5 windows per style their CIs are n/a.

## Protocol

**Methods and conditions.** There is one rollout file per method and training seed, plus extra files for M7 and M8.
- **GAIL:** one condition, d = 0. It is scored as if commanded with each style, so its balanced stride accuracy is
  0.5 by construction; it is the baseline for M1, M3 and M4. Retrain it with `goal_type: NoGoal`, as in the InfoGAIL
  config. The fork's example GAIL config uses `GoalTrajMimic`, whose observation includes the reference motion;
  `rollout_eval.py` prints a note when it finds such a policy, and `evaluate.py` puts a warning in the report.
- **InfoGAIL:** one condition per code, mapped to styles on a calibration run (see below).
- **Language-conditioned policy:** one condition per text of `prompts/text_eval.json` (8 training templates, 8
  held-out paraphrases), given with `--cond_file` (`examples/cond_file_example.json` shows the format). Each
  condition's `vector` is the method's text embedding. Open: how texts become vectors (the interface is not final).
- **M7:** 11 alphas between the two style conditions. **M8:** switches Neutral→March and March→Neutral at 10 s.

**GAIL training.** In this repository (the team fork) `fork_patches/gail_custom_traj.patch` is already applied, with
the InfoGAIL patch of `h1_style_data/`: `jax_gail/experiment.py` and `eval.py` read our trajectory. In
`examples/training_examples/jax_gail/`, train with
`experiment.custom_traj_path=../../../h1_style_data/data/h1_neutral_march_100hz.npz experiment.env_params.goal_type=NoGoal`
and every other value as in the InfoGAIL run (budget, envs, network, learning rates), `anneal_lr: false` (true
crashes both methods) and `n_seeds: 3` in one job (separate `n_seeds: 1` jobs get the same seed and give identical
runs). Give the trajectory relative to the folder you start in, as here (with `h1_style_data/` at the root of the
fork), not as an absolute path: Hydra writes it as typed into `outputs/<run>/.hydra/config.yaml` and
`overrides.yaml`, and wandb into the run's config. Keep the fork's discriminator gradient clip (global norm = lr) and
call the baseline "LocoMuJoCo GAIL". The built-in differences stay and belong in the paper: GAIL has a BCE
discriminator, InfoGAIL a WGAN critic with weight clipping and RMSprop. The expert cache
`expert_traj_custom_<first 12 hex digits of the sha1>.npz` (`expert_traj_custom_175417e51841.npz` for our file, about
60 MB) is named by the trajectory content only: delete it before changing `goal_type`. This cache and
`experiment_crash.log` (written after a crash, with local paths in its traceback) land in the launch folder and are
git-ignored (in `jax_gail/` by this patch's `.gitignore`, in every folder by the InfoGAIL patch): never force-add
them. As with the InfoGAIL patch, the agent keeps no local folders: its config holds the trajectory's path relative
to the repository root (only the file name for a file outside it) and the file's sha1 (`custom_traj_sha1`). The
fork's `eval.py` looks for the file there (agents saved by the earlier patch: at their absolute path), takes
`--traj FILE` for a file elsewhere, and stops on a sha1 mismatch unless `--traj` is given. For another copy of the
fork at commit 2cc1c05, put this folder at its root as `h1_style_eval/` and run, in the root of the fork,
`git apply --check h1_style_eval/fork_patches/gail_custom_traj.patch`, then
`git apply h1_style_eval/fork_patches/gail_custom_traj.patch` (alone, or before or after the InfoGAIL patch);
`git status` then lists the three `jax_gail` files as modified and the new `jax_gail/.gitignore` as untracked. If that
copy has an earlier version of the patch applied, first restore the files from 2cc1c05:
`git checkout 2cc1c05 -- examples/training_examples/jax_gail`.

**Seeds and episodes.** Open: the number of training seeds per method (3 proposed). Record each training seed with
its own `--train-seed`. Test rollouts use rollout seed 0, E = 32 envs and 20 s (2000 frames) per condition.
InfoGAIL calibration rollouts use rollout seed 1000. Every method must use the same E: the first envs get the same
starts for any E, but rounding depends on the batch size, so the trajectories differ (E = 4 vs. E = 32 with the tiny
test agents: from frame 1–4 on, by up to 0.003 before the fall). Same agent, seed and E on one machine give
identical arrays. `evaluate.py` warns when the training seeds of one method were recorded with different E.

**Starts.** Each env starts from a frame of the expert trajectory. Env e's start depends only on the rollout seed and
e. So all conditions, and all methods recorded with the same seed, start from the same E states (paired design).
`render_rollout.py --list` shows the starts.

**InfoGAIL codes.**
1. Record a calibration run with rollout seed 1000.
2. Run `map_codes.py` on it. The code with the higher median stomp becomes `stomp`; the margin and bootstrap
   stability are printed.
3. Record the test run (seed 0) with `--code-map` and the JSON. The target styles are then in the file, and the
   report names the map file, its calibration seed, margin and stability. (Or record without it and give the JSON
   to `evaluate.py --code-map`; then give the styles to `render_rollout.py` too, as `--target code0=... code1=...`:
   otherwise `--pick gain` stops and `study/key.csv` marks the codes `unknown`, so the recognition test leaves
   them out.)

Never choose the permutation on the test run. A JSON map is meant only for its agent and training seed. A map names
its agent by `agent_sha1`, the sha1 of the pkl (a moved or renamed pkl still matches; two pkls saved under one name
in different folders do not), and a map written before `agent_sha1` existed by its absolute agent path, as before; a
file name alone never identifies the agent. A file or map without `agent_sha1` whose absolute agent path points to a
pkl on this machine counts by the sha1 of that pkl: `map_codes.py` writes it into a map made from such an older
calibration file, `evaluate.py` and `rollout_eval.py` match maps with it, and `evaluate.py` groups files by agent
with it (the warning about several agents in one training seed, text maps), so older and new recordings of one pkl
are one agent. Without that pkl, record the older file again before mixing it with new ones. `rollout_eval.py`
refuses a map of another training seed, and warns but still uses a map of another agent (the file records
`code_map.agent_match` false, or null when it cannot tell, and the report then warns); `evaluate.py` uses neither and
says so in the notes. When the files cannot tell (a hash on one side only, or on neither side and not both with an
absolute agent path), `evaluate.py` matches the map by method and training seed, as a map without an agent, and puts
a warning in the notes. Of maps that fit a file equally well, it uses the first given whose mapping is not empty.
When another one labels the file's conditions differently, two calibrations of one agent give the first one and a
warning, while maps that fit by method and training seed only and are not known to be of one agent stop the run
rather than pick one (a file whose conditions all have styles is not affected). `rollout_eval.py` and
`evaluate.py` refuse a map (JSON or text) whose calibration run has the test run's rollout seed, and `evaluate.py`
warns when the calibration starts equal the test starts. `map_codes.py` also prints a text form,
`METHOD@SEED:code0=...,code1=...`, where SEED is the calibration run's rollout seed; both scripts read it the same way.
`evaluate.py` refuses a text map that would apply to several agents or training seeds; use the JSON files then.

**Equal footing.**
1. Every method uses the same trajectory file, env (`MjxUnitreeH1`, 100 Hz, termination by pelvis height) and
   observation (`NoGoal`, plus the method's condition vector).
2. Every method has the same training budget (env steps), network sizes and number of training seeds. Open: the
   numbers.
3. Actions are deterministic: the mean of the Gaussian policy, the `rollout_eval.py` default. Do not use the fork's
   `deterministic=True`, which sets the saved `log_std` to −inf in place.
4. Observation normalisation is frozen at the saved statistics.
5. Every method uses the same rollout seed (so the same starts), the same E and the same 20 s horizon, with no
   auto-reset.
6. One code path (`evaluate.py`, with one analysis window and one set of thresholds) scores every method and the
   expert.
7. Q(c|s), discriminator outputs and the fork's lockstep validation measures are never reported as style metrics.
8. `prompts/text_eval.json` is frozen (version 1.1, before any evaluation run: four paraphrases that reused words
   of their own style's templates were reworded); its sha256 is in the file. Changing it needs a new version and a
   re-run of every method.

## For the method owner: checkpoints

- **Language checkpoint.** Save it with the fork's `save_agent`, as InfoGAIL does (config, network, parameters,
  `run_stats`). The policy input must be the 49-dim NoGoal observation followed directly by the d-dim text vector;
  `rollout_eval.py` reads d from the saved input width. With `--cond_file` it records the pkl as a condition-vector
  policy even when the pkl keeps InfoGAIL's posterior and `n_codes` (it prints a note). With the fork's
  `ActorCritic` the pkl loads without your code; another network class needs `--algo module:Class` and your code.
- **Normalisation.** Append the raw vector, as in training: the policy's input normalisation covers it, and
  `rollout_eval.py` applies the saved statistics. If you transform the embedding before appending it (projection,
  scaling), send the transformed vectors.
- **The 16 texts.** Copy `prompts/text_eval.json`, keep its 16 `conditions` unchanged (name, text, target_style,
  group), add `"vector": [d numbers]` to each, and save them as `{"conditions": [...]}` (format of
  `examples/cond_file_example.json`).
- **GAIL and seeds.** Train GAIL as in Protocol ("GAIL training"); use `n_seeds: 3` in one job for both methods.
- **No local paths.** With the current patches (applied in this repository) the pkl stores the trajectory as a path
  relative to the repository root (or only its file name) plus its sha1, never a local folder; if your own training
  code stores the trajectory, store it the same way. A pkl saved with an earlier version of the patches (no
  `custom_traj_sha1` in its config) holds the trajectory's absolute path, with your user name and folders: do not send
  or commit it; retrain, or send the `.npz` rollouts (see Fallback), which name the trajectory by file name and sha1
  only. Hydra and wandb record local paths on their own (`outputs/<run>/.hydra/`, `wandb/`, your wandb account); the
  fork's `experiment.py` also sends wandb the absolute path of the saved agent (`agent_save_path`, with your user name
  and folders). Send only the `*_saved.pkl` (or the `.npz` rollouts), not the run folder. `outputs/` and `wandb/` are
  git-ignored in the fork; never force-add them.
- **Fallback.** If a pkl does not load on the evaluation laptop, run `rollout_eval.py` on the training machine
  (quick start, plus `--cond_file` for language) and send the `.npz` files.

## More commands

Run from this folder, in the environment named in each comment, in the shell of the quick start (same variables
and file names, `H1_XML` set).

```bash
# language-conditioned policy (fork environment): one condition per row of a condition file (vectors from the method)
LANG_AGENT=/path/to/the_language_checkpoint.pkl
# runs/lang_conds.json: the 16 conditions of prompts/text_eval.json, each with its "vector" (format: examples/cond_file_example.json)
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --out runs/lang_t0.npz
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --alpha-grid neutral_t1,stomp_t1,11 --out runs/lang_t0_alpha.npz
python -X utf8 code/rollout_eval.py --agent $LANG_AGENT --train-seed 0 --seed 0 --cond_file runs/lang_conds.json --method LANG --switch neutral_t1,stomp_t1,10 --switch stomp_t1,neutral_t1,10 --out runs/lang_t0_switch.npz
# score it with the other methods (metrics environment)
python -X utf8 code/evaluate.py reference/expert_rollouts_20s.npz runs/gail_t*.npz runs/infogail_t*.npz runs/lang_t*.npz --out results

# load check of a new pkl: both loaders, 10 steps, writes nothing (fork environment)
python -X utf8 code/rollout_eval.py --agent $AGENT --probe

# videos and stills (metrics environment)
python -X utf8 code/render_rollout.py runs/$NAME.npz --cond $A $B --pick typical --survivors --out results/${NAME}_typical.mp4
python -X utf8 code/render_rollout.py runs/gail_t0.npz runs/$NAME.npz@$B --pick gain --out results/gail_vs_${NAME}_gain.mp4
python -X utf8 code/render_rollout.py runs/$NAME.npz --cond $A $B --filmstrip 7 --start 4 --seconds 1.2 --out results/${NAME}_strip.png

# rebuild reference/ from h1_style_data, and the evaluator tests (metrics environment)
python -X utf8 code/make_expert_reference.py
python -X utf8 code/make_expert_rollouts.py
python -X utf8 code/run_tests.py
```

`--pick typical` shows the episode whose stomp is closest to the median, `--pick gain` the episode where the second
file improves most on the first (both need strides, so a policy that falls early has none); `--survivors` hides
falls. The renderer prints how each episode was chosen; say it in the caption. Its stomp labels are the episode
medians of `evaluate.py`. Its fall times come from `alive` alone; they equal those of `evaluate.py` on every file that
passes `check_rollout_file.py` (unit root quaternion while alive). `run_tests.py` also checks the leg kinematics
against MuJoCo when `H1_XML` is set.

## Reading the results

- **Start with M1.** Style metrics use only strides before a fall, so a method that falls often is scored on its few
  good episodes (survivor bias). Read M2–M5 next to the fall rate, walking success and `n_strides`. Commanded-style
  success counts a fall as a failure. If GAIL does not walk yet, its M2–M5 rest on few strides or are n/a, and the
  comparison is about stability, not style.
- **Codes may encode turning.** Q gets the policy's observation, which includes the pelvis orientation and
  velocities, so codes can be told apart by heading, turning or speed with no change of gait. The expert styles do
  not differ in these: speed 0.71 / 0.70 m/s, 52% / 48% of strides turning left, median signed turn rate +1.2 /
  −1.7 deg/s. Check M5 and the signed turn rate per condition. The M5 classifier uses the signed turn rate too, so
  it also catches a code that turns left and one that turns right at the same rate (test: the same Neutral windows
  turned +30 / −30 deg/s give 0.71 with it, 0.32 without). On the expert it gives 0.50 (whole clips) and 0.48
  (`reference/expert_rollouts_20s.npz`).
- **Arm-only shortcut.** stomp_score uses the legs only. A policy can swing bent arms with Neutral legs: its stomp is
  about 0, but people may see marching. It can also lift its knees with straight arms. Report elbow bend (M4: 5.8°
  vs. 62.2° for the expert) next to M2.
- **Starts come from expert frames.** A reset state is a frame of the Neutral or the March clip, so the first steps
  carry that clip's style. The 2 s warm-up removes most of it. Still, compare episodes whose start clip matches the
  command (congruent) with the others. A style effect that appears only for congruent starts comes from the start,
  not from the command (Python, after `evaluate.py`):
  ```python
  import pandas as pd
  E = pd.read_csv('results/episodes.csv'); E = E[E['base'] & E['target'].isin(['neutral', 'stomp'])]
  E['congruent'] = (E['start_clip'] == 1) == (E['target'] == 'stomp')
  E['ok'] = E['style_success'].astype(float)
  print(E.groupby(['method', 'target', 'congruent'])['ok'].agg(['mean', 'size']))
  ```
- **Curved data.** The actor walks in loops: only 29 of 79 Neutral and 42 of 94 March strides turn less than 30°.
  Policies turn too. Filter rollout strides by turning only if the expert reference is filtered the same way.
- **Physics gaits.** The stride detector was also checked on physics replays of the expert windows (PD tracking with
  a pelvis assist in the training env's model; touch-downs from foot contact forces). On March it found the contact
  touch-downs with recall 0.82–0.98 and precision 0.83–0.95, median 0–40 ms early, and window stride counts
  within 3 of the contact-based ones. On the low-clearance Neutral replays the loaded feet slide, so stance splits or
  merges (precision 0.31–0.66): cadence, stride length and FD then depend on the segmentation, while stomp_score
  (within 0.06 of the contact-based value) and style accuracy do not; trained policies were not checked.
- **Longer than training.** Training episodes end after 10 s, but evaluation runs 20 s. A fall shortly after 10 s
  points to the horizon, not to the style. `env_done` shows where training would have reset.
- **Videos.** `--survivors` hides falls. On headless Linux, set `MUJOCO_GL=egl`. Rendering time on the test laptop:
  a 6 s clip at 30 fps takes about 19 s with 2 panels and 27 s with 3, a user-study clip about 8 s, a filmstrip 3 s.

## User-study kit

The study asks two questions: do people see the commanded style, and does stomp_score agree with what they see?

**Clips.** One condition per clip, 6 s (episode time 2–8 s), side view, no labels, no clock. Episodes are drawn at
random among those in which no clip falls (`--survivors`). Expert clips come from 8 s expert windows rendered in the
same call, so all clips share one shuffled numbering. Add the language file the same way
(`runs/lang_t0.npz@<two condition names>`).
```bash
# metrics environment (render_rollout.py needs pillow and imageio, which the fork environment lacks)
python -X utf8 code/make_expert_rollouts.py --window-s 8 --out runs/expert_8s.npz
python -X utf8 code/render_rollout.py runs/expert_8s.npz runs/gail_t0.npz runs/infogail_t0.npz@code0,code1 --match index --pick random --n 4 --seed 1 --survivors --start 2 --seconds 6 --clips-dir study --no-labels --no-time
```
`make_expert_rollouts.py --window-s 8` gives 13 windows per style. `study/key.csv` gives each clip's file, method,
condition, target, episode and start, and `clip_stomp`, the median stomp of the strides inside the shown 6 s. Keep
the key away from the raters, and show the clips in a new random order to each rater.

**Form**, per clip:
1. Which style is this? *normal walking* (`neutral`) / *marching with high knees* (`stomp`).
2. How strongly does the robot march (high knees, bent-arm swing)? 1 = not at all … 7 = very strongly.
3. Optional: how natural does the walking look? 1 … 7.

**Analysis.**
- **Recognition.** Per method, the share of answers that match the commanded style, with an exact one-sided
  binomial test against 50%. The answers of one rater are not independent, and neither are the answers about one
  clip. The main test is therefore on clips, using a majority vote per clip: with 8 clips, 7 correct gives
  p = 0.035. Clips without a commanded style (GAIL) are left out of this test. The expert clips give the ceiling.
- **Agreement with stomp_score.** Spearman ρ between the mean Likert rating per clip and `clip_stomp`, with a
  permutation p-value.

Both need only numpy and pandas (tested on synthetic answers):
```python
import math
import numpy as np
import pandas as pd

key = pd.read_csv('study/key.csv')                       # written by render_rollout.py --clips-dir
ans = pd.read_csv('answers.csv')                         # rater, clip_id, choice (neutral|stomp), likert (1-7)
A = ans.merge(key, on='clip_id')

def p_binom(k, n):                                       # exact one-sided P(X >= k), X ~ Binomial(n, 0.5)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n

C = A[A['target_style'].isin(['neutral', 'stomp'])].assign(hit=lambda d: d['choice'] == d['target_style'])
for m, g in C.groupby('method'):
    clip = g.groupby('clip_id')['hit'].mean() > 0.5     # majority vote per clip (a tie counts as a miss)
    print(f'{m}: answers {g["hit"].mean():.2f} (p = {p_binom(int(g["hit"].sum()), len(g)):.2g}), '
          f'clips {int(clip.sum())}/{len(clip)} (p = {p_binom(int(clip.sum()), len(clip)):.2g})')

c = A.groupby('clip_id').agg(likert=('likert', 'mean'), stomp=('clip_stomp', 'first')).dropna()
x, y = c['likert'].rank().to_numpy(), c['stomp'].rank().to_numpy()   # average ranks for ties
rho = np.corrcoef(x, y)[0, 1]
rng = np.random.default_rng(0)
null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(10000)])
print(f'Spearman rho {rho:.2f} over {len(c)} clips, permutation p = {np.mean(np.abs(null) >= abs(rho)):.3g}')
```

## Tested

`examples/RESULTS_SANITY.md` lists what the tests produced next to the expected value, on the dates it names;
`examples/test_log.txt` holds every check of the latest `run_tests.py` run. In short:
- The commands of this README were run on 2026-12-03 and 2026-12-04: the quick start with the tiny test agents
  (InfoGAIL and GAIL, which fall after about 0.34 s), also once on a fresh copy of this folder, and the commands that
  need walking episodes on stand-in files cut from the expert clips. The last changes of 2026-12-05 (local paths in
  notes, code-map matching, `key.csv` names) were tested with `run_tests.py`, not with every command again.
- `run_tests.py`: 64 checks, 0 failed, in about 2 min (log in `examples/test_log.txt`). Without the H1 model (or
  mujoco) the leg kinematics check, the `key.csv` check and the render part of the privacy canary are skipped: 62
  checks, and the log's last line counts the 3 SKIP lines. Tests 5 and 6 (11 checks) are regression tests: the
  survival-curve median time to fall (also over files with different horizons), a zero root quaternion, no CI from
  fewer than 5 episodes (also for ρ), the `goal_type` warning, an alpha sweep with an end that has no strides, the
  Fréchet CI with `--boot 100`, the warnings for seeds with different E and for two seeds with one label, the signed
  turn rate in M5, and the JSON map notes. Test 7 (11 checks) covers agent identity and local paths: code maps
  matched by `agent_sha1` in `evaluate.py` and `rollout_eval.py` (two pkls saved under one name in different
  folders; `code_map.agent_match` recorded), older files with absolute agent paths (matched as before), files that
  cannot tell the agent (method and training seed, with a warning), an older and a new recording of one pkl (one
  agent, not two), maps of two agents that disagree for a file that cannot tell its agent (refused), a file recorded
  with another agent's map (a warning), an empty map before a full one, a file that needs no map, two calibrations
  of one agent that disagree (the first is used, with a warning), a map made from an older calibration file whose
  pkl is on this machine (it carries the pkl's sha1), the `key.csv` names, and a privacy canary: from a temp folder
  whose name holds a marker, spaces, quotes, brackets, punctuation and a non-ASCII letter, no file written by
  `make_test_rollouts.py`, `rollout_io.save_rollout` (fed an older recording with local paths in every field, also
  as exception texts, repr and JSON), `map_codes.py`, `evaluate.py` or `render_rollout.py`, no note `evaluate.py`
  prints, and no file of the published test outputs or line of the log holds the marker, the user name, the home
  folder or a local path. 18 texts with local paths (exception texts, repr, `ascii()`, JSON with and without ASCII
  escapes, an unquoted path, UNC, `../`, and the user-name forms of step 5 above) are all cleaned by
  `rollout_io.scrub_text` and all found by `check_rollout_file.py`. The test inputs are removed at the end, also
  after an error; test 7 builds its own in a temp folder.
- No local paths, on 2026-12-05: `rollout_eval.py` (a tiny InfoGAIL pkl with 2 training seeds whose config holds an
  absolute training-data path), `map_codes.py`, `evaluate.py`, `check_rollout_file.py` and `render_rollout.py`, run
  from a folder named after a marker, wrote 23 files that name the pkl and the trajectory by file name and sha1 only
  and hold no marker, user name or local path; a failed native load is noted with the module's file name only.
  `evaluate.py` gives the same tables, report and figures as before on the example and reference rollouts, and with
  the code maps of older calibration files whose pkls are on this machine the same results as before agent_sha1.
- `rollout_eval.py` on condition-vector pkls saved by InfoGAIL code (posterior with and without `n_codes`, 16
  texts): recorded, and native and portable loading give identical rollouts.
- The GAIL training command of Protocol as written (2026-12-05), with tiny settings (4 envs, 112 timesteps), on a
  clean copy of the fork at 2cc1c05 with both folders at its root and both patches applied with the READMEs'
  commands: exit code 0. The agent's config holds `custom_traj_path = h1_style_data/data/h1_neutral_march_100hz.npz` and
  the file's sha1, the cache is `expert_traj_custom_175417e51841.npz`, and `rollout_eval.py` recorded the agent with
  the 49-dim NoGoal observation. Each patch also applies alone, and both apply in either order; with only the GAIL
  patch, `experiment_crash.log` (after a crash) and the cache are git-ignored too.
- `evaluate.py` on `reference/expert_rollouts_20s.npz` reproduces the expert reference (values above).
- Not tested: a trained policy that walks (so M2–M8 on real policy strides and the `map_codes.py` mapping of real
  codes), the language-method interface, headless EGL rendering, a pkl from the training machine.

## License and attribution

The expert motion in this folder (`reference/`, and the files in `examples/` built from it) comes from
`h1_style_data/`, which is adapted from **100STYLE** by Ian Mason, Sebastian Starke and Taku Komura (2022)
(https://www.ianxmason.com/100style/), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
The changes are listed in `h1_style_data/README.md`, under *License and attribution*.

## Open

- Number of training seeds, training budget and network sizes (to agree in the team).
- Language method: how texts become `vector` in the `--cond_file`; and which number is its headline M2 (now all
  texts pooled, as the report notes; M6 gives the training templates and the held-out paraphrases separately).
