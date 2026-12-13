# LInfoGAIL: language- and attribute-conditioned locomotion

LInfoGAIL extends the repository's JAX InfoGAIL path with continuous gait-attribute conditions and language commands. The included H1 experiment uses the Neutral and March clips in `h1_style_data/data/h1_neutral_march_100hz_straight.npz` and the paired stride descriptions and measurements in `h1_style_data/labels/stride_labels.csv`.

The text tower of OpenAI CLIP ViT-B/32 is frozen. During setup, the training script encodes the stride descriptions and trains small text and attribute projections with symmetric multi-positive InfoNCE, plus an attribute decoder trained with mean-squared error. The decoder maps the normalized text code into standardized measured attributes; these are the continuous conditions supplied to the policy. The saved checkpoint contains the text projection and decoder, so `eval.py --text ...` can map a new command into that attribute space.

The policy is `pi(a|s,z)`. The critic compares expert and policy states **conditioned on the same attribute vector** and uses WGAN-GP. A temporal Gaussian posterior `Q(z|tau)` predicts the condition from a fixed-size window of policy observations; its mean also predicts the requested attributes. Conditions are sampled from labeled expert strides per episode. The policy is optimized with PPO.

For paired text and attributes, the projection loss is symmetric multi-positive InfoNCE. With normalized projected text vectors `z_t`, normalized attribute vectors `z_a`, temperature `tau`, similarity matrix `S_ij=(z_t[i] dot z_a[j])/tau`, and a mask `P_ij` marking paired descriptions (including repeated identical prompts), the objective is:

\[
L_{align}=\frac12\left[\operatorname{MPNCE}(S,P)+\operatorname{MPNCE}(S^T,P^T)\right],
\]

where each row's multi-positive NCE is `-log(sum_{j:P_ij} exp(S_ij) / sum_j exp(S_ij))`. A decoder `h(z_t)` is trained with `L_decode=mean(||h(z_t)-a_tilde||^2)`. The mapper minimizes `L_align + decode_coef * L_decode`; the CLIP feature extractor remains frozen.

The conditional critic loss is

\[
\mathcal L_D = \mathbb E[D(s_\pi,z)] - \mathbb E[D(s_E,z)] + \lambda_{GP}\mathbb E[(\|\nabla_{s}D(\hat s,z)\|_2-1)^2],
\]

with the condition held fixed for the gradient penalty. `lambda_GP` defaults to 10. The posterior predicts a diagonal Gaussian and is trained with

\[
\mathcal L_Q = -\mathbb E[\log Q(z\mid \tau)],\qquad r_{info}=\beta\log Q(z\mid \tau).
\]

The policy reward combines the conditional critic score, posterior log likelihood, attribute error `-eta ||mu_Q(tau)-z||^2`, and the configured environment reward, then uses the existing clipped PPO loss. Posterior windows are reset at episode boundaries. For equations and design context, see [`LINFOGAIL.md`](../../../LINFOGAIL.md).

The config also exposes optional InfoGAIL training controls adapted for continuous language conditions: `info_ramp_start` and `info_ramp_updates` ramp the posterior reward; `disc_reward_center` centers critic rewards; `wgan_gp_space: normalized` applies WGAN-GP in running-standard-deviation units (optionally only for `wgan_gp_norm_ind`); and `post_obs_ind`, `post_window_stride`, `post_window_center`, and `post_mirror_perm` select and augment posterior windows. `speed_reward_coef` enables an optional forward-speed reward whose default target is the mean expert speed. These controls are off or neutral by default, so the existing run settings retain their behavior. `seed_offset` offsets the PRNG seeds, and per-update metrics are saved as `training_metrics.npz` with the run.

## Install CLIP

Install the optional dependencies from the repository root:

```bash
pip install -e '.[linfogail]'
```

The first CLIP load downloads ViT-B/32 weights if they are not cached. Text encoding and the small projection/decoder fit run on CPU by default; this avoids PyTorch CUDA architecture mismatches on older GPUs and leaves the accelerator available for JAX training. On an offline machine, populate the OpenAI CLIP cache beforehand or adapt `style_conditions.encode_texts` to load a local model checkpoint.

## Train

From this directory:

```bash
python experiment.py
```

To use the H1 setting adapted from InfoGAIL's `conf_K.yaml` (normalized critic penalty, centered critic reward, speed
reward, and selected mirrored posterior windows), run:

```bash
python experiment.py --config-name conf_K
```

This is an LInfoGAIL configuration, not the two-code InfoGAIL seed-8 run: it keeps LInfoGAIL's continuous-condition
reward scale and uses the default seed offset.

The default config selects the straight Neutral/March trajectory. To override it:

```bash
python experiment.py experiment.custom_traj_path=../../../h1_style_data/data/h1_neutral_march_100hz_straight.npz
```

The checkpoint is written under `outputs/<date>/<time>/LInfoGAILJax_saved.pkl`. Training also logs critic scores, posterior condition error, reward, validation metrics, and a video to Weights & Biases.

## Evaluate walking and marching

By default, evaluation renders two videos using the saved language-to-attribute mapper: `walking.mp4` for “walk normally” and `marching.mp4` for “march with high knees”. Both are saved under `LocoMuJoCo_recordings/`.

```bash
python eval.py --path outputs/<date>/<time>/LInfoGAILJax_saved.pkl
```

You can still render one custom command, explicit condition, or interpolation instead:

Use a text command (frozen CLIP plus the saved contrastive text projection and attribute decoder):

```bash
python eval.py --path outputs/<date>/<time>/LInfoGAILJax_saved.pkl --text "march with high knees"
```

Or pass an explicit 11-dimensional **standardized** attribute condition:

```bash
python eval.py --path outputs/<date>/<time>/LInfoGAILJax_saved.pkl --condition 0 0 0 0 0 0 0 0 0 0 0
```

Interpolate directly between two text commands with:

```bash
python eval.py --path outputs/<date>/<time>/LInfoGAILJax_saved.pkl \
  --mix-text "walk normally" "march with high knees" --alpha 0.5
```

`--alpha 0` selects the first command and `--alpha 1` the second. The evaluator interpolates their decoded standardized attribute vectors. For a multi-seed checkpoint, choose a trained policy with `--train-state-seed 0` (or another valid seed index). The interpolation is an experiment, not a guarantee of a physically meaningful gait; evaluate its generated stride attributes and stability.

## Limitations

The first implementation uses measured stride labels as conditions and a learned CLIP-to-attribute projection trained with InfoNCE and attribute reconstruction. With only Neutral and March demonstrations, it cannot establish broad language understanding or reliable interpolation across many styles. CLIP is not gait-specific; held-out command behavior and attribute predictions need to be evaluated against demonstrations.
