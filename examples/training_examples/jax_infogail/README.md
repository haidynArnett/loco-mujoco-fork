## InfoGAIL Imitation Learning Example

This example demonstrates training an InfoGAIL ([Li et al., 2017](https://arxiv.org/abs/1703.08840)) agent on the 
Unitree H1 robot to mimic a dataset of human running. InfoGAIL extends GAIL with a categorical latent code `c` that is 
sampled per episode and fed to the policy. A posterior network `Q(c|s)` is trained to recover the code from the 
visited states, and `log Q(c|s)` is added to the reward, so different codes are encouraged to produce distinguishable 
behaviors. It serves as a minimal showcase of the algorithm and is **not** intended to produce state-of-the-art results.

Following the original implementation, the discriminator is a WGAN critic (weight clipping, RMSprop). The reward is

```
p_env * r_env + (1 - p_env) * (disc_reward_scale * D(s) + reward_bias) + info_coef * log Q(c|s)
```

This example uses `NoGoal`, i.e., no trajectory goal in the observation. With a goal such as `GoalTrajMimic`, 
the policy would only track the reference trajectory and the latent code would have nothing left to control. 
The defined reward function in the configuration `MimicReward` will be only used for evaluation since the 
`proportion_env_reward` is set to 0.0.

> ⚠️ **Note:** The InfoGAIL hyperparameters in `conf.yaml` (`info_coef`, `disc_reward_scale`, `reward_bias`, 
> `wgan_clip`) follow the original implementation and have not been tuned for this setup.

---

### 🚀 Training

To train the agent, run:

```bash
python experiment.py
```

This command will:

- Train the InfoGAIL agent on the Unitree H1 robot for 75 million steps.
- Save the trained agent (as `InfoGAILJax_saved.pkl` in the `outputs` folder).
- Perform a final rendering of the trained policy, where the rendered environments cycle through the latent codes.
- Save a video of the rendering to the `LocoMuJoCo_recordings/` directory.
- Upload the video to Weights & Biases (WandB) for further analysis (check the command line logs for details).

In addition to the metrics logged by the GAIL example, the posterior loss and accuracy (`Posterior/*`) are logged. 
The accuracy should rise above chance level (`1 / n_codes`) if the latent code influences the behavior.

#### Validation Loop During Training

Throughout training, the agent will be evaluated using various trajectory-based metrics, including 
Euclidean distance, Dynamic Time Warping (DTW), and discrete Fréchet distance. These metrics will be 
computed on different entities such as joint positions, joint velocities, and site positions and orientations. 
The validation environments cycle through the latent codes. All results will be logged to Weights & Biases (WandB).

---

### K setting (H1 Neutral / March data)

`conf_K.yaml` is `conf.yaml` plus the setting that worked best for us with two codes on the H1 style data
(`h1_style_data/`, Neutral and March walking). Every value is commented in the file.

```bash
python experiment.py --config-name conf_K                            # seed s8 (seed_offset 80)
python experiment.py --config-name conf_K experiment.seed_offset=10  # another seed (our seed sN uses seed_offset 10*N)
```

The default seed s8 is the best of our 24 K seeds: it passed all four checks, with the fewest falls and the smallest
gait distance to the expert summed over the two styles. We trained those seeds in deterministic mode. The trained
agent, its scores, a video and all 24 seeds are in `h1_style_eval/results/K_s8/`.
Normal GPU training with the same seed gives a different run, and only 10 of the 24 seeds passed all four checks.

Options (all off by default):

| Option (`experiment.`) | What it does | `conf_K.yaml` |
|---|---|---|
| `info_ramp_start`, `info_ramp_updates` | Info reward weight 0 before update `info_ramp_start`, then a linear ramp to `info_coef` | 1300, 700 |
| `wgan_gp_space`, `wgan_gp_norm_ind` | With `wgan_gp > 0`: penalty on the critic gradient in normalised units for the listed observation dims | pelvis height and leg joints |
| `disc_reward_center` | The reward uses the critic score minus its mean over the rollout batch | on |
| `speed_reward_coef` (+ `speed_reward_target`, `_sigma`, `_tau`, ...) | Reward for walking at the expert's mean forward speed (both styles pooled, no labels) | 5.0 |
| `post_obs_ind`, `post_window`, `post_window_stride`, `post_window_center`, `post_mirror_perm` | Q sees only the listed observation dims over a window of frames, mean-centred, with left/right mirrored copies in its batch | hip flexion, knee and ankle angles; 15 frames 10 steps apart |
| `seed_offset` | Training seed key = `seed_offset + 1` | 80 (seed s8) |
| `env_params.arm_self_collision` | Collision shapes between the arms and the body | off |
| `wcrit_coef` (+ `wcrit_ramp_start`, `wcrit_ramp_updates`) | A second critic on Q's window; its centred score is added to the reward | off |
| `sym_coef` (+ `sym_obs_perm`, `sym_obs_sign`, `sym_act_perm`, `sym_act_sign`) | Left/right mirror-symmetry loss on the policy | off |
| `post_input_noise` | Gaussian noise on Q's input while Q is trained | off |
| `post_window_amp` (+ `_legmin`, `_clip`) | Q sees only each joint's RMS and range over the window | off |
| `disc_window`, `disc_window_stride` | The critic scores a window of frames instead of one | off |
| `foot_lift_reward_coef` (+ `foot_lift_*`) | Reward for lifting both feet | off |
| `env_params.ctrlrange_scale` | Scales motor torque limits; a diagnostic, not the real H1 | off |

- Run from this folder: the data path in `conf_K.yaml` is relative to it.
- Put `--config-name conf_K` before all `key=value` overrides. With overrides on both sides of it, Hydra stops with
  "unrecognized arguments".
- With `conf.yaml`, an option that is not in the file needs a leading `+` (`+experiment.speed_reward_coef=5.0`).
  With `conf_K.yaml`, the K options are in the file and take no `+` (a `+` on them stops Hydra); the options it does
  not set still need one. `++key=value` works in both cases.
- GPU training is not bit-for-bit repeatable: two runs with the same seed drift apart, so each run is one random
  draw. Exporting `XLA_FLAGS` does not change this (`experiment.py` sets it itself).
- `traj.py` (root-pose termination) has an always-on fix that matters for the pinstraight file: train on that file
  only with this repository's code (see `h1_style_data/README.md`).

---

### 📈 Evaluation

To evaluate the trained agent, run:

```bash
python eval.py --path path/to/agent_file
```

To condition the policy on a specific latent code, use:

```bash
python eval.py --path path/to/agent_file --code 1
```

If you'd like to evaluate the agent using MuJoCo (instead of Mjx), run:

```bash
python eval.py --path path/to/agent_file --use_mujoco
```

> ⚠️ **Note:** Evaluating with MuJoCo may not yield results as robust as with Mjx due to simulator differences. For reliable policy transfer between the two, consider applying domain randomization techniques.
