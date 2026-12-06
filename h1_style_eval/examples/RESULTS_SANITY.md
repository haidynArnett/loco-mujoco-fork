# Sanity results

What each test produced, next to the value expected. Everything was measured on the test laptop (Windows 11, CPU
only) with the code in `code/` as delivered: first on 2026-12-03, then again on 2026-12-04 after the review fixes,
and once more on 2026-12-04 after a second review. The tables give the latest values; a row marked (12-03) was not
repeated after the fixes. Sections 5 and 6 show what the two rounds of fixes changed. Items that were not tested are
listed at the end. Only section 1 was run again on 2026-12-05, after the changes that keep local paths out of written
files and printed notes, match code maps of older files by the sha1 of their pkl, and keep relative paths in
`key.csv`: tests 1–6 gave the same values, and test 7 is new. Sections 2 to 4 are of 2026-12-04 (12-03 where marked).

No checkpoint that walks was available. The policies are tiny test checkpoints that were not trained to walk (an
InfoGAIL, a GAIL, and a test policy that takes a 2-value condition vector); all of them fall after about 0.34 s.
So everything that needs strides from a policy was tested on the expert data, on synthetic files
(`make_test_rollouts.py`) and on stand-in files cut from the expert clips.

## 1. Evaluator tests (`run_tests.py`)

64 checks, 0 failed, about 2 min (2026-12-05, with `H1_XML` set; without the H1 model the leg kinematics check, the
`key.csv` check and the render part of the privacy canary are skipped: 62 checks and 3 SKIP lines, counted in the
log's last line). Full log: `test_log.txt`; outputs: `test1_expert/` … `test4_edge/`. Tests 5 to 7 (the last
twenty-two rows) are regression tests for earlier bugs, agent identity and local paths, and keep only their log
lines. Their inputs go to `examples/inputs/` (test 7: a temporary folder) and are deleted at the end, also after an
error.

| Test | Expected | Measured |
|---|---|---|
| Leg kinematics vs. `mujoco.mj_kinematics` | equal | max difference 8.9e-16 m (position), 1.0e-15 (rotation) |
| Expert stride accuracy, Neutral / March | 1.00 (oracle) | 1.000 / 1.000 |
| Expert episode median stomp | about −0.06..0.02 / 0.92..1.11 | −0.052..0.005 / 0.936..1.095 |
| Strides per 20 s window | 10–12 / 12–17 | [11, 12, 12, 12, 10] / [16, 16, 16, 17, 12] |
| Expert falls, walking success, commanded-style success | 0, 1.00, 1.00 | 0, 1.00, 1.00 |
| Speed+turn classifier on the expert (speed, turn rate, signed turn rate) | about 0.5 | 0.48 |
| Fréchet distance, expert windows vs. reference (n = 30) | below the noise floor (the strides are part of the reference set) | Neutral 0.25 (floor 0.41, p95 0.91); March 0.48 (floor 0.68, p95 1.08) |
| Two files with `train_seed` 0 and 1 | rows 0, 1, pooled; 2 seeds | rows 0, 1, pooled; n_seeds 2; balanced accuracy 1.00 ± 0.00 over seeds |
| Neutral legs + March arms | stomp ignores the arms; elbow shows in M4 | stomp −0.028, accuracy vs. the March command 0.00; elbow 62.7° (expert March 62.2°), knee 62.5° (expert Neutral 62.7°); FD to Neutral 5.3 |
| Neutral played at 0.8× / 1.2× | style kept, cadence × 0.8 / × 1.2 | accuracy 1.00 / 1.00; stomp −0.025 / −0.034 (clean −0.028); cadence × 0.807 / × 1.200; FD 1.89 / 1.73 |
| March played at 0.8× / 1.2× | same | accuracy 1.00 / 1.00; stomp 0.996 / 0.964 (clean 0.974); cadence × 0.794 / × 1.195; FD 3.21 / 3.42 |
| Neutral + 1 / 2 / 3° joint noise | style kept, FD grows | accuracy 1.00; strides 47 / 47 / 48 (clean 47); stomp −0.027 / 0.003 / 0.022; FD 0.26 / 0.48 / 1.08 (floor p95 0.91) |
| March + 1 / 2 / 3° joint noise | same | accuracy 1.00; strides 65 (clean 65); stomp 0.981 / 1.007 / 0.999; FD 0.46 / 0.49 / 0.77 (floor p95 1.08) |
| Smooth alpha sweep | ρ = 1, largest jump / span about 0.1 | ρ 1.00, jump / span 0.124, span 0.83; fall rate 0.25 only at the alpha with the injected fall |
| Step sweep | largest jump / span = 1 | 1.00, between alpha 0.4 and 0.5; ρ 0.87 |
| Switch at 10 s, motion switches at the next left touch-down | switched; 0 cycles when the first cycle after the switch is a clean stride, 1 cycle when the stride rules reject it | Neutral→March / March→Neutral: switched 1.00 / 1.00; latency 0 cycles (0.96 s) / 1 cycle (1.97 s); rejected cycles after the switch 0 of 32 / 3 of 25 (the first cycle, in 3 of the 4 March→Neutral episodes); accuracy before / after 1.00 / 1.00 |
| Switch with the motion 2 s late | later | latency 1 cycle, 2.33 s |
| Every episode falls within 1 s | fall rate 1, no strides | fall rate 1.00, median time to fall 0.65 s, 0 strides, success 0.00 |
| Unconditioned policy (K = 1, d = 0) | balanced accuracy 0.50 by construction | 0.50, commanded-style success 0.50 |
| Non-finite frames injected at 15, 8, 5 s | the episode ends there, as a failure | ends at 15.0, 8.0, 5.0 s; NaN after a real fall ignored |
| M6: training templates vs. held-out texts | templates 1.00; held-out 0.50 (the March paraphrase is walked Neutral) | 1.00 (2 texts); 0.50 (2 texts); a text in neither list is left out of M6 |
| InfoGAIL-like codes without a map | no M2 | balanced accuracy n/a |
| `map_codes.py` on a calibration file | code0 → stomp, code1 → neutral | same; margin 1.03, bootstrap stability 1.00 |
| Codes with that map | accuracy 1.00; alpha 0 / 1 ends of the sweep file not counted again | 1.00, 6 base episodes |
| Text map in `evaluate.py` | `@1000` (calibration seed) used, `@0` (test seed) refused | 1.00; refused |
| Code sweep oriented by the mapped ends | ends stomp>neutral, ρ = 1 | stomp>neutral, ρ 1.00, span 1.00 |
| Code switches labelled by their vectors | the wrong producer label is corrected, with a warning | stomp>neutral (warning) and neutral>stomp; switched 1.00 / 1.00; latency 1 / 0 cycles |
| 5 of 10 episodes fall, at 1, 2, 3, 6 and 8 s | survival-curve median 8.0 s, not censored (the plain median of the 10 times would be 14.0 s) | 8.0 s, not censored |
| Root quaternion set to zero from 1 s | the episode ends there as a failure, cause `bad_quaternion` | `bad_quaternion` at 1.00 s |
| Neutral strides from only 2 of 5 episodes | stride accuracy without CI; the fall rate (all 5 episodes) keeps its CI | 5 strides, stride accuracy 1.00, CI n/a; fall rate 1.00 [1.00, 1.00]; March (strides in 5 of 5 episodes) CI [1.00, 1.00] |
| `goal_type` GoalTrajMimic in `meta_json` | warning in the report | warning given |
| Alpha sweep whose alpha 1 end has no strides (all its episodes fall at 1 s) | span and jump / span n/a; ρ over the alphas with strides | 10 of 11 alphas with strides; span n/a, jump / span n/a; ρ 1.00 |
| Alpha sweep (E = 8) whose alpha 0.5 keeps strides in 3 episodes (5 fall at 1 s) | CIs of ρ and jump / span n/a | ρ 0.86, CI n/a; jump / span 0.55, CI n/a |
| One method in two files: 4 episodes end at a 3 s horizon without a fall, 4 fall at 10 s | Kaplan–Meier median 10 s | 10.0 s, not censored |
| Training seeds recorded with E = 5 and E = 3; two seeds of one pkl, both labelled training seed 0 | one warning each | one warning each |
| The same 5 Neutral windows turned +30 deg/s (labelled neutral) and −30 deg/s (labelled stomp) | M5 classifier well above 0.5 | 0.71 (0.32 with speed and unsigned turn rate only); median signed turn rate +31.9 / −27.7 deg/s |
| `--boot 100` on the two expert seed files | finite Fréchet CIs | Neutral 0.31 [0.25, 0.51], March 0.53 [0.39, 0.71] |
| JSON map of another agent (same pkl name, another `agent_sha1`); then the fitting map | warning "not used"; the report names the margin and stability | warning given; "(calibration rollout seed 1000, margin 1.03, bootstrap stability 1.00)" |
| Two agents saved under one file name in different folders: `map_codes.py`, then `evaluate.py` | the map names the agent by file name and `agent_sha1`; only agent a gets it | agent `InfoGAILJax_saved.pkl` with its sha1; targets of agent a neutral, stomp; of agent b unknown (map not used); 1 warning about files from different agents |
| `rollout_eval.py --code-map` with those two pkls | agent a: map used; agent b: warning | a: no warning, `code_map.agent_match` True recorded; b: warning, `agent_match` False recorded |
| Older files with an absolute `agent_path` | matched as before | `evaluate.py`: the map of the same path is used (balanced accuracy 1.00), the map of another path is not (n/a, 1 warning); `rollout_eval.py`: no warning for the pkl at the map's path, a warning for agent b |
| Files that cannot tell their agent (pkl name only; older absolute path) | map matched by method and training seed, with a warning | balanced accuracy 1.00 / 1.00; warning given |
| One pkl recorded before and after `agent_sha1`; maps of two agents with opposite mappings; a file recorded with another agent's map | one agent; refused; warning | 0 warnings about different agents; refused; 1 warning |
| An empty map listed before a full one; a JSON whose only fitting map is empty; a file whose conditions all have targets, with disagreeing maps of two agents; two calibrations of one agent that disagree, for a file with the pkl name only and one with `agent_sha1` | the full map is used; the note says why the map was not used; no stop; the first map is used, with a warning | targets code0 stomp, code1 neutral, no note on unused maps; "a map in it fits test_a.npz (its mapping is empty)"; evaluated with its own targets; first map used, 1 warning in each case |
| Older calibration file (absolute `agent_path`, no `agent_sha1`) whose pkl is on this machine; `map_codes.py --out` into a folder that does not exist yet | the map carries the pkl's sha1; an older and a new test file of the pkl match it | written; `agent_sha1` is the pkl's; both test files get its targets, 0 warnings; `rollout_eval.py`: no warning, `agent_match` True |
| `render_rollout.py --clips-dir` with two files named `x.npz` in the folders `runs` and `more` | `key.csv` keeps the relative paths; given as absolute paths, the file name plus a sha1 | `runs/x.npz`, `more/x.npz`; `x.npz#` and 12 different hex digits each |
| Privacy canary: files written from a temporary folder whose name holds a marker, spaces, quotes, brackets, `, ; & # % @ =` and a non-ASCII letter (`make_test_rollouts`, `save_rollout` of an older recording with local paths in every field, `map_codes`, `evaluate`, `render_rollout`), and the notes `evaluate.py` prints | no marker, user name, home folder or local path in any file or note | 31 files and 9 printed notes, none |
| Local paths in 18 texts: a failed native load naming a module file, `FileNotFoundError`, repr, `ascii()`, a list, JSON with and without ASCII escapes, an unquoted path, a UNC path, a path that climbs to a parent folder, a POSIX home path after a colon, and the user name after `~`, in a file URI, URL-encoded, in an MSYS path, as the last part after a drive, after a drive letter without a separator, in a relative `Users` path | `scrub_text` removes them; `check_rollout_file.py` (its own detector) finds them | 0 left by `scrub_text`, 0 missed by `check_rollout_file.py`; it warns on a file with these texts (drive letters cut off) and passes the copy saved by `save_rollout` |
| Published test outputs and this log | no user name, home folder or local path | 80 files and 64 log lines: none |

## 2. The expert scored as a policy, vs. the expert reference

`evaluate.py` on `reference/expert_rollouts_20s.npz` (5 windows of 20 s per style) against
`reference/expert_reference.json` (every stride of the whole clips). Expected: the same values up to the sampling
of the windows (they cover 100 of the 119 s of the Neutral clip and 100 of the 104 s of the March clip, and the first
2 s of each window are dropped).

| | Neutral: measured | Neutral: reference | March: measured | March: reference |
|---|---|---|---|---|
| strides | 57 | 79 (whole clip) | 77 | 94 (whole clip) |
| stomp_score (median) | −0.029 | −0.025 | 0.974 | 0.990 |
| knee max (deg) | 62.55 | 62.71 | 90.70 | 90.70 |
| hip flexion max (deg) | 27.89 | 27.95 | 51.93 | 51.95 |
| swing clearance (cm) | 4.08 | 4.13 | 13.37 | 13.37 |
| elbow bend (deg) | 5.70 | 5.81 | 61.93 | 62.17 |
| cadence (steps/min) | 86.96 | 86.96 | 114.29 | 114.84 |
| touch-down speed (m/s) | 0.299 | 0.296 | 0.671 | 0.672 |
| speed (m/s) | 0.742 | 0.713 | 0.706 | 0.704 |
| turn rate (deg/s) | 25.6 | 31.2 | 33.1 | 33.4 |
| signed turn rate (deg/s, + = left) | +2.9 | +1.2 | −0.6 | −1.7 |
| stride accuracy | 1.00 | 1.00 | 1.00 | 1.00 |
| walking success, fall rate | 1.00, 0.00 | | 1.00, 0.00 | |
| Fréchet distance to the commanded style | 0.25 (CI n/a) | floor 0.41 (p95 0.91) | 0.48 (CI n/a) | floor 0.68 (p95 1.08) |

- All differences are within 0.6 deg, cm or steps/min, 0.03 m/s and 0.02 in stomp, except the Neutral turn rate
  (25.6 vs. 31.2 deg/s; 95% CI 16.3–31.5) and the signed turn rates (+2.9 vs. +1.2 deg/s, CI −23.5–16.3; −0.6 vs.
  −1.7 deg/s, CI −11.1–11.9).
- The Fréchet CIs are n/a: with 5 windows, more than 5% of the bootstrap replicates hold fewer than 30 distinct
  strides. The floors are read from `expert_reference.json` (the same numbers as in the README).
- Distance per 20 s window: 12.3–14.0 m (Neutral), 9.7–14.0 m (March). Max pelvis tilt per window 7.1–9.3° and
  5.9–7.7° (limit 30°).
- Stride stomp range: −0.131..0.124 (Neutral) and 0.52..1.35 (March); whole clips −0.198..0.152 and 0.519..1.349.
- Speed+turn classifier (speed, turn rate, signed turn rate): 0.48 (whole clips 0.495). Before the signed turn
  rate was added: 0.49 (whole clips 0.4995).
- `make_expert_reference.py` and `make_expert_rollouts.py`, run as in the README, rebuild `reference/` exactly. With
  the signed turn rate (second review), `expert_strides_100hz.csv` gains the column `turn_rate_signed_deg_s` (the
  other 23 columns are identical) and `expert_reference.json` gains its medians (+1.19 / −1.74 deg/s) and quartiles,
  the third classifier feature and the classifier value 0.495 (was 0.4995); every other value is unchanged.
  `expert_rollouts_20s.npz` is byte-identical. Against the 12-03 files, only the three source paths in the JSON and
  `traj_path` in the npz changed: they now hold file names instead of local paths.
- Renderer labels (12-03): the episode medians that `render_rollout.py` prints equal `episodes.csv` of `evaluate.py`
  (expert windows: −0.038, −0.023, 0.005, −0.027, −0.052 and 0.982, 0.936, 1.022, 0.949, 1.095).
- `render_expert_*` re-rendered (12-04) with the current renderer: `render_rollout.py reference/expert_rollouts_20s.npz
  --cond neutral stomp --episode 0 --start 2 --seconds 6` (20 s) and the same with `--filmstrip 7 --start 4 --seconds
  1.2` (2.7 s). Both files are byte-identical to the earlier ones; labels stomp −0.04 / 0.98.

## 3. Recorder, code maps and refusals with the tiny agents

Run with E = 4 or 8 (scratch) and with E = 32 (the README quick start, section 4).

| Step | Expected | Measured |
|---|---|---|
| Calibration run, rollout seed 1000 | recorded; the tiny agent falls | 2 codes × 32 episodes, all fall, median 0.35 s; 24.3 MB |
| `map_codes.py` on it | no strides, so no map | a warning for each code, then `no map (no code has strides): record the test run without --code-map (M2 is then n/a for these codes)`; JSON with an empty mapping |
| `rollout_eval.py --code-map` with that empty map | refused | refused (exit 2): "the map is empty (no code could be mapped; see the map_codes.py warnings)"; no file written |
| Map of training seed 0 with `--train-seed 1` | refused | refused (exit 2) |
| Map used with its own calibration seed (`--seed 1000`) | refused | refused (exit 2) |
| Test run, alpha grid (11), switches, without a map | recorded; M2 / M8 n/a | recorded; `evaluate.py` notes that the codes have no target style |
| Alpha 0 / 1 ends of the sweep file | not counted as headline conditions when the test file has them | InfoGAIL headline: 64 episodes = 2 codes × 32 |
| Map with one code without strides (partial map), `--code-map` at recording | code0 mapped, code1 left unknown; the report names the map | target styles `stomp`, `unknown`; the report says "targets set at recording from --code-map map_partial.json (calibration rollout seed 1000, margin 0.95, bootstrap stability 1.00)" and repeats the `map_codes.py` warning; M2 n/a for code1 |
| Quick-start alpha and switch lines with that map (`A=code0; B=code1`) | recorded | exit 0; `check_rollout_file.py` PASS, 0 warnings (base, alpha, switch files) |
| JSON map from another agent, `rollout_eval.py --code-map` | warning | warning printed; recorded |
| JSON map calibrated with the test run's rollout seed, `evaluate.py --code-map` | refused | refused (exit 1) with the reason |
| Text map `InfoGAIL@0:...` in `evaluate.py` on seed-0 files | refused | refused (exit 1) (12-03; and in `run_tests.py`) |
| Hand-made JSON map (test only), switches | switch conditions labelled neutral>stomp / stomp>neutral | yes (E = 8) (12-03) |
| Multi-seed pkl without `--train_seed_index` | refused | refused (exit 2): "holds 2 training seeds: give --train_seed_index (0..1) on every rollout_eval.py line" |
| Multi-seed pkl, `--train_seed_index 5` | refused | refused (exit 2) |
| Multi-seed pkl, `--train_seed_index 0` / `1` | `train_seed` 0 / 1; `evaluate.py` reports 2 seeds | yes; fall rate 1.00 per seed, SD 0 (12-03); index 1 again on 12-04: qpos identical to the 12-03 file |
| Single-seed pkl without the index | recorded, `train_seed` 0 | yes |
| GAIL test agent (trained with `GoalTrajMimic`) | recorded; note printed; warning in the report | yes: "WARNING goal_type GoalTrajMimic: the policy observes the reference motion, so it is not comparable with NoGoal methods" |
| Condition-vector test policy, `--cond_file` | one condition per row | 3 conditions (`neutral_t1`, `stomp_t1`, `stomp_h1`) |
| Its switch file (`--switch neutral_t1,stomp_t1,10` and back) | every episode falls before the switch | fell before the switch 1.00; 0 of 0 cycles; latency n/a |
| `--probe` (also on the multi-seed pkl without an index) | both loaders agree, 10 steps | native and portable loader, max action difference 0; 10 steps finite |
| `check_rollout_file.py` on every recorded file | PASS | PASS, 0 warnings; with `--traj`, frame 0 equals the stated expert frame |
| Condition-vector pkl saved by InfoGAIL code (posterior, `n_codes` 2, 3-value input), `--cond_file` with 16 texts (second review; E = 4, 3 s) | recorded as a condition-vector policy | recorded with a note, 16 conditions, check PASS (before the fix: RuntimeError, exit 1) |
| The same pkl without `--cond_file` | refused | refused (exit 2): "pass --cond_file" |
| The same policy with a posterior but no `n_codes`, `--loader native` | loads as InfoGAILJax | loads (before: guessed GAILJax, native load failed, exit 2); qpos identical to the portable load of the same weights (max difference 0) |
| `--alpha-grid neutral_t1,neutral_t2,3` (both ends Neutral) | refused, as for `--switch` | refused (exit 2) |
| Re-recording the 7 example files (12-03) | identical trajectories | all arrays identical; only `meta_json` (timings), the new `train_seed` field and, for `tiny_condvec_E4_3s.npz`, the condition names and texts of the updated `cond_file_example.json` differ |
| The 7 example files with local paths replaced by file names (12-04) | arrays and scores unchanged | arrays identical; `check_rollout_file.py` PASS; `evaluate.py` outputs identical before and after |

Recorder speed (CPU, 20 s per condition): E = 32: 20.4–22.7 s per condition, 26.6–31.5 s for the first condition
of a call (JIT), plus about 9 s to build the env; E = 8 (12-03): about 6 s per condition, 12 s for the first. Files:
12.2 MB per condition at E = 32 (24.3 MB for 2 codes, 133.9 MB for the 11-alpha sweep).

## 4. README commands run verbatim

Run from `h1_style_eval/` in Git Bash. Only the variable lines (`AGENT=`, `GAIL_AGENT=`, `LANG_AGENT=`) were given
test paths, and the environment was switched (`PATH`) where a comment names it.

**Quick start with the tiny agents (E = 32).** Exit 0, 8.9 min in all. `map_codes.py` printed "no map", so the
line `MAP=""` was run after `MAP=...; A=code0; B=code1`.

| Command | Result | Time |
|---|---|---|
| `export H1_XML=$(python -c ...)` | path of the installed H1 model | 0.2 s |
| calibration run, rollout seed 1000 | 2 codes × 32 episodes, all fall (median 0.35 s); 24.3 MB | 63 s |
| `map_codes.py` | a warning per code, "no map (no code has strides)", JSON with an empty mapping | 1.4 s |
| test run, rollout seed 0 | 24.3 MB | 63 s |
| `--alpha-grid code0,code1,11` | 133.9 MB | 250 s |
| `--switch` × 2 | 24.3 MB | 66 s |
| GAIL run | 12.2 MB; note that this test agent was trained with `GoalTrajMimic` | 44 s |
| `check_rollout_file.py runs/*.npz --traj ...` | 5 files, PASS, 0 warnings; frame 0 equals the stated expert frame (max difference 0) | 2.5 s |
| `evaluate.py` (5 files, 522 episodes) | report written; InfoGAIL headline 64 episodes, M2 n/a (codes not mapped), sweep ends unknown>unknown with 0 of 11 alphas with strides; the `goal_type GoalTrajMimic` warning for GAIL in the notes | 8 s |
| `render_rollout.py --list --stomp` | starts and fall times of the 32 episodes | 1.5 s |
| side-by-side video, 3 panels | 180 frames, 1440 × 464 | 31 s |

**Quick start again after the second review (12-04),** verbatim on a fresh copy of this folder next to a copy of
`h1_style_data`: every line exit 0, 8.9 min in all (calibration 64 s, test run 60 s, alpha grid 262 s, switches 60 s,
GAIL 43 s, check 2.3 s, `evaluate.py` 7.7 s, list 1.4 s, video 31 s); `map_codes.py` printed "no map" again. The five
rollout files have the same arrays as the morning run of these lines (only `meta_json` and the local `traj_path`
differ), and `check_rollout_file.py` passes all five. Against that run, the result CSVs keep every value except the
speed+turn classifier (expert 0.49 → 0.48) and gain the signed-turn-rate columns; `report.md` changes only in the
intended lines (Kaplan–Meier wording, Fréchet values and floors with two decimals, the M7 CI rule, the notes on
unmapped switches and on "as if commanded"). On the same copy, `make_expert_reference.py`,
`make_expert_rollouts.py` and `run_tests.py` (then 53 checks, 0 failed, 60 s), run verbatim, rebuilt `reference/` and
`test1_expert/` … `test4_edge/` byte-identical to the shipped files.

**Commands that need walking episodes, on stand-ins.** `runs/gail_t0.npz` (5 Neutral windows, no condition) and
`runs/infogail_t0.npz` (code0 = March windows with target stomp, code1 = Neutral windows with target neutral) were cut
from the expert clips; they are not real policy files (the March condition does not start from its stated start
frame). Quick start steps 2–3 (with `NAME=infogail_t0; A=code0; B=code1`), "More commands" (the language lines with
the condition-vector test policy, E = 32), the user-study kit and both Python snippets then ran with exit 0:

| Command | Result | Time |
|---|---|---|
| `evaluate.py` (expert + stand-ins, 25 episodes) | expert and InfoGAIL stand-in: balanced accuracy 1.00; GAIL as if commanded: 0.50, success 0.50, FD to Neutral 0.2, to March 25.3 | 7 s |
| `render_rollout.py runs/$NAME.npz --list --stomp` | median stomp code0 0.98, code1 −0.03 | 1 s |
| side-by-side, 3 panels, 6 s at 30 fps | 1440 × 464 video | 28 s |
| language run (`--cond_file`, 3 conditions) | 36.5 MB; every episode falls (median 0.34 s) | 83 s |
| language `--alpha-grid neutral_t1,stomp_t1,11` | 133.9 MB | 266 s |
| language `--switch` × 2 | 24.3 MB | 62 s |
| language run with the 16 conditions of `text_eval.json` (tiny agents, 12-04) | 194.8 MB; 512 episodes, all fall (median 0.34 s); `evaluate.py` with it (8 files, 1450 episodes): M6 8 template / 8 held-out texts | 557 s; 14 s |
| `evaluate.py` with `runs/lang_t*.npz` (6 files, 537 episodes) | LANG headline 96 episodes (3 × 32), the sweep ends not counted again (noted); M6: 2 template texts, 1 held-out text; M7: 0 of 11 alphas with strides; M8: fell before the switch 1.00, 0 of 0 cycles | 11 s |
| `--probe` | native and portable loader, max action difference 0; 10 steps finite | 32 s |
| `--pick typical --survivors`, 2 panels | episode 0 (stomp 0.98 / −0.04) | 19 s |
| `--pick gain` (GAIL vs. code1), 2 panels | gain 0 in every episode (both files hold the same Neutral windows); episode 0 | 19 s |
| `--filmstrip 7` | 2 × 7 frames, 1946 × 836 | 3 s |
| `make_expert_reference.py`, `make_expert_rollouts.py` | `reference/` rebuilt identically (section 2) | 2 s, 1 s |
| `run_tests.py` (12-04) | 53 checks, 0 failed (47 before the second review; 64 on 2026-12-05, section 1) | 60 s |
| `make_expert_rollouts.py --window-s 8` | 13 windows of 8 s per style | 1 s |
| study clips (`--clips-dir study`, `infogail_t0.npz@code0,code1`) | 20 clips (4 episodes × 5 panels) and `study/key.csv`; the same 20 clips as with the 12-03 form `@neutral,stomp`, numbered differently | 174 s (8.7 s per clip) |
| congruence snippet | expert and InfoGAIL stand-in: success 1.00 in every (target, congruent) cell; LANG 0.00 (it falls) | |
| study analysis snippet, 120 synthetic answers (6 raters, generated 85% correct) | InfoGAIL answers 0.85 (p = 3.1e-07), clips 8/8 (p = 0.0039); expert 0.88, 8/8; Spearman ρ 0.76 over 20 clips, permutation p = 0.0002 (12-03: 0.78; the synthetic answers follow the clip numbers) | |

## 5. What the review fixes changed

The review's edge-case files, scored before (2026-12-03) and after (2026-12-04) the fixes:

| File | Before | After |
|---|---|---|
| 2 of 4 episodes fall, at 1 and 2 s | median time to fall 11.0 s [1.0, 20.0] (plain median, falls and survivors mixed) | 2.0 s, the survival-curve median; CI n/a (4 episodes) |
| Non-finite qpos from 0, 5 and 3 s; one episode walks | median time to fall 4.0 s [0.0, 20.0] | 3.0 s; CI n/a |
| Training seed 0 walks, training seed 1 falls at 1 s in every episode | median time to fall 10.5 s; balanced accuracy 1.00 [1.00, 1.00] with no sign that seed 1 has no value | 1.0 s; balanced accuracy 1.00 [CI n/a] (1 of 2 seeds) |
| Alpha sweep whose alphas 0.9 and 1.0 fall at 1 s | span 1.005 and jump / span 1.00, computed over alphas 0–0.8 only; the report said 11 alphas | 9 of 11 alphas with strides; span n/a, jump / span n/a; ρ 0.87 |
| Root quaternion zero in one frame at 7 s of a walking episode | no fall, 0 strides | fall at 7.0 s, cause `bad_quaternion`; the 2 strides before it are kept |
| March condition: 9 of 10 episodes fall at 2.6 s | balanced stride accuracy 1.00 [1.00, 1.00], its March half from the one survivor; FD to Neutral 0.3 [0.2, 0.9] | 1.00 [CI n/a]; the fall rate keeps its CI, 0.45 [0.35, 0.50]; FD to Neutral 0.3 [0.2, 0.5] |
| One episode per condition | every CI equal to the value, e.g. 0.00 [0.00, 0.00] | CI n/a |
| Synthetic switches (as in section 1) | latency 0 strides both ways (0.96 s / 1.97 s), over accepted strides only: the rejected transition cycle was skipped | Neutral→March 0 cycles (0.96 s), March→Neutral 1 cycle (1.97 s); rejected cycles 0 of 32 / 3 of 25 |

## 6. What the second review changed

The test-6 inputs of `run_tests.py`, scored with the code before (12-04 morning) and after the second review's fixes:

| Input | Before | After |
|---|---|---|
| Alpha sweep, alpha 0.5 with strides from 3 of 8 episodes | ρ 0.86 with CI [1.00, 1.00], which excludes ρ | ρ 0.86, CI n/a |
| Two files of one method with 3 s and 20 s horizons | median time to fall 3.0 s | 10.0 s (Kaplan–Meier) |
| Training seeds with E = 5 and E = 3 | no warning | warning |
| Two seeds of one pkl, both labelled training seed 0 | pooled as one seed, no warning | warning |
| Neutral windows turned +30 / −30 deg/s, labelled neutral / stomp | M5 classifier 0.32 | 0.71 |
| `--boot 100` | Fréchet CIs n/a | Neutral [0.25, 0.51], March [0.39, 0.71] |
| JSON map of another agent path | silently unused | warning "not used" |
| Fitting JSON map given to `evaluate.py` | report names the map file only | also its calibration seed, margin and stability |

The other report changes of this round (Fréchet values and floors with two decimals, the note on unmapped switch
codes, "(n/a when it has no strides)" for GAIL) show in the regenerated `test1_expert/` … `test4_edge/` reports.

**Stride thresholds for physics gaits (proposed, not applied).** The second review replayed the expert windows in
physics (PD tracking with a pelvis assist; 7 variants) and proposed h_on 0.02 m, h_off 0.035 m and a 0.15 s
touch-down window (now 0.04 m, 0.055 m, 0.10 s). Measured with its contact-force ground truth (touch-downs within
50 ms) and with the dataset's stride labels (`h1_style_data/labels/stride_labels.csv`, strides within 0.1 s):

| | Current | Proposed |
|---|---|---|
| Physics, March: touch-down recall / precision per variant | 0.82–0.98 / 0.83–0.95 | 0.96–0.995 / 0.925–1.00 |
| Physics, March: median touch-down offset | 0–40 ms early | 0–10 ms early |
| Physics, Neutral: recall / precision | 0.33–0.75 / 0.31–0.66 | 0.37–0.90 / 0.31–0.75 |
| Physics: window strides, median stomp per variant | (baseline) | within 2 strides and 0.01 of the current values (0.04 in the variant that falls) |
| Expert clips vs. stride labels: F1 (Neutral / March), strides | 0.969 (0.945 / 0.989), 79 / 94 | 0.881 (0.805 / 0.947), 80 / 94 |
| Same, mean and worst F1 over 11 corruptions (joint noise, height offset, sliding; 3 seeds) | 0.926, 0.661 | 0.834, 0.505 |

Not applied: it improves touch-down timing on physics March but changes none of the reported metrics there, and it
lowers the agreement with the labelled expert strides. The README describes the physics check and its limits.

## 7. Not tested

- A policy that walks: M2–M8 on real policy strides, `map_codes.py` on real codes, and the Fréchet distance, M5,
  M7 and M8 on policy data (they were tested on expert, synthetic and stand-in files only).
- The language method's interface (only test policies with 2- and 3-value vectors).
- The stride detector on physics gaits of trained policies (only physics replays of the expert, section 6), and the
  GAIL patch beyond tiny training runs.
- A pkl saved on the training machine (GPU); other JAX / flax versions.
- Headless rendering with `MUJOCO_GL=egl` (rendering was tested on Windows only).
- `render_rollout.py` takes the fall frame from `alive` only; it does not apply the quaternion rule of `evaluate.py`,
  so on a file with a non-unit root quaternion while alive (which fails `check_rollout_file.py`) its fall labels can
  differ. No such file was rendered.
