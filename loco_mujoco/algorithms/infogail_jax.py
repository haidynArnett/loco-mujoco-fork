import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import jax
import jax.numpy as jnp
from flax import struct
import flax
import optax

from loco_mujoco.algorithms import ActorCritic, FullyConnectedNet, Transition, TrainState, TrainStateBuffer, \
    MetricHandlerTransition
from loco_mujoco.algorithms.gail_jax import GAILJax, GAILAgentConf, GAILAgentState, GailSummaryMetrics
from loco_mujoco.core.wrappers import LogEnvState
from loco_mujoco.utils import MetricsHandler, ValidationSummary
from dataclasses import replace
from omegaconf import OmegaConf


@struct.dataclass
class InfoGailSummaryMetrics(GailSummaryMetrics):
    posterior_loss: float = 0.0
    posterior_accuracy: float = 0.0
    mean_log_posterior: float = 0.0
    mean_speed_reward: float = 0.0
    mean_smoothed_speed: float = 0.0
    mean_lift_reward: float = 0.0
    mean_lift_level: float = 0.0


@dataclass(frozen=True)
class InfoGAILAgentConf(GAILAgentConf):
    posterior: FullyConnectedNet = None
    post_tx: Any = None

    def serialize(self):
        _all = super().serialize()
        _all["posterior"] = flax.serialization.to_state_dict(self.posterior)
        return _all

    @classmethod
    def from_dict(cls, d):
        config = OmegaConf.create(d["config"])
        tx, disc_tx = InfoGAILJax._get_optimizer(config)
        post_tx = InfoGAILJax._get_posterior_optimizer(config)
        return cls(config=config,
                   network=flax.serialization.from_state_dict(ActorCritic, d["network"]),
                   discriminator=flax.serialization.from_state_dict(FullyConnectedNet, d["discriminator"]),
                   tx=tx, disc_tx=disc_tx,
                   expert_dataset=None,
                   posterior=flax.serialization.from_state_dict(FullyConnectedNet, d["posterior"]),
                   post_tx=post_tx)


@struct.dataclass
class InfoGAILAgentState(GAILAgentState):
    post_train_state: TrainState

    def serialize(self):
        d = super().serialize()
        d["posterior"] = flax.serialization.to_state_dict(self.post_train_state)
        return d

    @classmethod
    def from_dict(cls, d, agent_conf):
        base = GAILAgentState.from_dict(d, agent_conf)
        post_train_state = TrainState.create(
            apply_fn=agent_conf.posterior.apply,
            tx=agent_conf.post_tx,
            params=d["posterior"]["params"],
            run_stats=d["posterior"]["run_stats"],
        )
        post_opt_state = flax.serialization.from_state_dict(
            post_train_state.opt_state, d["posterior"]["opt_state"]
        )
        post_train_state = post_train_state.replace(opt_state=post_opt_state)
        return cls(base.train_state, base.disc_train_state, post_train_state)


class InfoGAILJax(GAILJax):
    """
    InfoGAIL (Li et al., 2017): GAIL with a latent code c that is sampled per episode, fed to the policy, and
    made recoverable from the visited states via a learned posterior Q(c|s). Uses a WGAN critic
    (weight clipping, RMSprop) as the discriminator, as in the original implementation.

    Reward: (1 - p_env) * (disc_reward_scale * D(s) + reward_bias) + p_env * r_env + info_coef * log Q(c|s)

    """

    _agent_conf = InfoGAILAgentConf
    _agent_state = InfoGAILAgentState

    @classmethod
    def init_agent_conf(cls, env, config):

        if hasattr(config.experiment, "len_obs_history"):
            assert config.experiment.len_obs_history == 1, "InfoGAIL does not support len_obs_history > 1."

        agent_conf = super().init_agent_conf(env, config)

        # append the one-hot latent code (with style_latent: the number z) to the actor and critic inputs
        obs_dim = env.info.observation_space.shape[0]
        n_codes = config.experiment.n_codes
        style_on = cls._style_latent(config.experiment) is not None
        code_ind = obs_dim + jnp.arange(1 if style_on else n_codes)
        network = agent_conf.network.clone(
            actor_obs_ind=jnp.concatenate([agent_conf.network.actor_obs_ind, code_ind]),
            critic_obs_ind=jnp.concatenate([agent_conf.network.critic_obs_ind, code_ind]))

        posterior = FullyConnectedNet(activation=config.experiment.activation,
                                      hidden_layer_dims=agent_conf.network.hidden_layer_dims,
                                      output_dim=n_codes, output_activation=None,
                                      use_running_mean_stand=True,
                                      squeeze_output=False)

        discriminator = agent_conf.discriminator
        if style_on:
            discriminator = discriminator.clone(output_dim=n_codes, squeeze_output=False)   # one critic head per style

        return replace(agent_conf, network=network, discriminator=discriminator, posterior=posterior,
                       post_tx=cls._get_posterior_optimizer(config))

    @classmethod
    def _get_optimizer(cls, config):
        tx, _ = super()._get_optimizer(config)
        # WGAN critics are trained with RMSprop (momentum-based optimizers are unstable with weight clipping)
        disc_tx = optax.rmsprop(config.experiment.disc_lr)
        return tx, disc_tx

    @classmethod
    def _get_posterior_optimizer(cls, config):
        return optax.chain(
            optax.clip_by_global_norm(config.experiment.max_grad_norm),
            optax.adam(config.experiment.posterior_lr, eps=1e-5),
        )

    @staticmethod
    def _style_latent(config):
        # the value of z for each of the two styles (conf_lang.yaml), or None: the one-hot code of InfoGAIL
        latent = getattr(config, "style_latent", None)
        if latent is None:
            return None
        latent = np.asarray([float(z) for z in latent], dtype=np.float32)
        assert config.n_codes == len(latent) == 2 and latent[0] < latent[1], \
            f"style_latent needs n_codes = 2 and two increasing values, got {latent.tolist()}"
        return latent

    @staticmethod
    def _augment_obs(obs, codes, n_codes, style_latent=None):
        # policy input: the observation, then the one-hot code; with style_latent the number z (codes = z itself, or the
        # index of a style)
        if style_latent is None:
            return jnp.concatenate([obs, jax.nn.one_hot(codes, n_codes)], axis=-1)
        if not jnp.issubdtype(jnp.asarray(codes).dtype, jnp.floating):
            codes = jnp.asarray(style_latent)[codes]
        return jnp.concatenate([obs, codes[..., None]], axis=-1)

    @classmethod
    def _critic_scores(cls, obs, discriminator, disc_train_state):
        scores, _ = discriminator.apply({'params': disc_train_state.params,
                                         'run_stats': disc_train_state.run_stats},
                                        obs, mutable=["run_stats"])
        return scores

    @classmethod
    def _log_posterior(cls, obs, codes, posterior, post_train_state):
        logits, _ = posterior.apply({'params': post_train_state.params,
                                     'run_stats': post_train_state.run_stats},
                                    obs, mutable=["run_stats"])
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        return jnp.take_along_axis(log_probs, codes[:, None], axis=-1)[:, 0]

    @classmethod
    def _train_fn(cls, rng, env,
                  agent_conf: InfoGAILAgentConf,
                  agent_state: InfoGAILAgentState = None,
                  mh: MetricsHandler = None):

        config, network, discriminator, posterior, tx, disc_tx, post_tx, expert_dataset = \
            (agent_conf.config.experiment, agent_conf.network, agent_conf.discriminator, agent_conf.posterior,
             agent_conf.tx, agent_conf.disc_tx, agent_conf.post_tx, agent_conf.expert_dataset)

        obs_dim = env.info.observation_space.shape[0]
        n_codes = config.n_codes

        # optional warm-up of the info reward: weight 0 before update info_ramp_start, then a linear ramp to
        # info_coef over info_ramp_updates updates (default: info_coef from the start)
        ramp_start = getattr(config, "info_ramp_start", None)
        ramp_len = float(getattr(config, "info_ramp_updates", 1) or 1)
        if ramp_start is not None:
            print("info reward: weight 0 before update", ramp_start, "then a ramp over", ramp_len, "updates")

        def _info_weight(step):
            if ramp_start is None:
                return config.info_coef
            update = step // (config.num_minibatches * config.update_epochs)
            return config.info_coef * jnp.clip((update - ramp_start) / ramp_len, 0.0, 1.0)

        # optional subset of the observation for the posterior Q(c|s) (default: all of it)
        post_ind = getattr(config, "post_obs_ind", None)
        post_ind = None if post_ind is None else np.asarray(list(post_ind), dtype=np.int32)
        if post_ind is not None:
            assert post_ind.min() >= 0 and post_ind.max() < obs_dim, "post_obs_ind outside the observation"
            print("posterior input: observation dims", post_ind.tolist())
        post_dim = obs_dim if post_ind is None else len(post_ind)

        def _post_in(x):
            return x if post_ind is None else x[..., post_ind]

        # optional window for the posterior: N frames, S steps apart, of the selected features (Q(c|tau) on a short
        # stretch of trajectory); with post_window_center the mean of each feature over the window is subtracted
        win_n = int(getattr(config, "post_window", 1) or 1)
        win_s = int(getattr(config, "post_window_stride", 1) or 1)
        win_center = bool(getattr(config, "post_window_center", False))
        win_len = (win_n - 1) * win_s + 1
        feat_dim = post_dim
        if win_n > 1:
            post_dim = win_n * feat_dim
            print("posterior window:", win_n, "frames,", win_s, "steps apart, centred:", win_center)
        # optional left/right mirror of the selected features, used to augment the posterior batch
        mirror_perm = getattr(config, "post_mirror_perm", None)
        mirror_perm = None if mirror_perm is None else np.asarray(list(mirror_perm), dtype=np.int32)
        if mirror_perm is not None:
            assert sorted(mirror_perm.tolist()) == list(range(feat_dim)), "post_mirror_perm is not a permutation"
            print("posterior mirror permutation:", mirror_perm.tolist())
        # optional amplitude-only posterior input, default off (post_window_amp = false): with a posterior window, the
        # posterior network sees only each selected feature's RMS and range (max - min) over the window, not the
        # window itself. The window is still cut (centred, noised, mirrored) as above; only the network input changes,
        # so Q can separate codes by how far each joint moves, not by timing or waveform shape. No labels are used.
        win_amp = bool(getattr(config, "post_window_amp", False))
        q_net_dim = post_dim
        if win_amp:
            assert win_n > 1, "post_window_amp needs a posterior window (post_window > 1)"
            q_net_dim = 2 * feat_dim
            print("posterior input: amplitude only, RMS and range of each feature over the window ->", q_net_dim,
                  "inputs")
        # optional weaker-side amplitude, default off (post_window_amp_legmin = false): each amplitude is replaced by the
        # minimum over the feature and its mirror partner, so the posterior sees only the weaker leg's swing
        amp_legmin = bool(getattr(config, "post_window_amp_legmin", False))
        if amp_legmin:
            assert win_amp and mirror_perm is not None, \
                "post_window_amp_legmin needs post_window_amp and post_mirror_perm"
            print("posterior input: weaker side only, each amplitude is the minimum over the feature and its mirror "
                  "partner", mirror_perm.tolist())
        # optional clip of the amplitude input to the expert's typical range, default off (post_window_amp_clip = 0):
        # each amplitude the posterior network sees is clipped to the [q, 1 - q] quantiles of the same amplitude over
        # all expert windows (cut like the policy's windows inside one clip, mirrored copies added when
        # post_mirror_perm is set, weaker side taken when post_window_amp_legmin is on; both styles pooled, no labels).
        # A code then cannot look more like the small-swing code to Q by moving less than the expert's lower quantile,
        # nor more like the big-swing code by moving more than the upper quantile.
        amp_clip = float(getattr(config, "post_window_amp_clip", 0.0) or 0.0)
        if amp_clip > 0:
            assert win_amp and 0.0 < amp_clip < 0.5, "post_window_amp_clip needs post_window_amp and 0 < q < 0.5"
            ce_obs = np.asarray(expert_dataset.observations, dtype=np.float64).reshape((-1, obs_dim))
            ce_next = np.asarray(expert_dataset.next_observations, dtype=np.float64).reshape((-1, obs_dim))
            ce_ends = np.flatnonzero(np.r_[np.any(ce_next[:-1] != ce_obs[1:], axis=-1), True])
            ce_wins, ce_start = [], 0
            for ce_end in ce_ends:
                # the clip's states: its observations plus the next observation of its last transition
                ce_clip = _post_in(np.concatenate([ce_obs[ce_start:ce_end + 1], ce_next[ce_end:ce_end + 1]], axis=0))
                n_win = ce_clip.shape[0] - win_len + 1
                if n_win > 0:
                    w = ce_clip[np.arange(n_win)[:, None] + win_s * np.arange(win_n)[None, :]]   # (n_win, win_n, feat)
                    if win_center:
                        w = w - np.mean(w, axis=1, keepdims=True)
                    ce_wins.append(w)
                ce_start = ce_end + 1
            assert ce_wins, "post_window_amp_clip: no expert clip is long enough for one posterior window"
            ce_wins = np.concatenate(ce_wins, axis=0)
            if mirror_perm is not None:
                ce_wins = np.concatenate([ce_wins, ce_wins[..., mirror_perm]], axis=0)
            ce_rms = np.sqrt(np.mean(np.square(ce_wins), axis=1))
            ce_rng = np.max(ce_wins, axis=1) - np.min(ce_wins, axis=1)
            if amp_legmin:
                ce_rms = np.minimum(ce_rms, ce_rms[:, mirror_perm])
                ce_rng = np.minimum(ce_rng, ce_rng[:, mirror_perm])
            ce_amp = np.concatenate([ce_rms, ce_rng], axis=1)
            # numpy constants: this setup code already runs under jit, so jnp.asarray would make them tracers
            amp_lo = np.quantile(ce_amp, amp_clip, axis=0).astype(np.float32)
            amp_hi = np.quantile(ce_amp, 1.0 - amp_clip, axis=0).astype(np.float32)
            print("posterior input: amplitudes clipped to the expert's", amp_clip, "and", 1.0 - amp_clip,
                  "quantiles |", ce_amp.shape[0], "expert windows | low", np.round(amp_lo, 4).tolist(), "| high",
                  np.round(amp_hi, 4).tolist())

        def _q_net_in(x):
            # (..., post_dim) window vector -> the posterior network's input; unchanged unless post_window_amp
            if not win_amp:
                return x
            w = x.reshape(x.shape[:-1] + (win_n, feat_dim))
            rms = jnp.sqrt(jnp.mean(jnp.square(w), axis=-2))
            rng_w = jnp.max(w, axis=-2) - jnp.min(w, axis=-2)
            if amp_legmin:
                rms = jnp.minimum(rms, rms[..., mirror_perm])
                rng_w = jnp.minimum(rng_w, rng_w[..., mirror_perm])
            amp = jnp.concatenate([rms, rng_w], axis=-1)
            if amp_clip > 0:
                amp = jnp.clip(amp, amp_lo, amp_hi)
            return amp
        # optional Gaussian noise on the posterior input in the posterior update, default off (post_input_noise = 0):
        # each selected feature gets noise of sd = post_input_noise x that feature's sd over all expert observations
        # (both styles pooled, no labels). Q then cannot separate codes whose states differ by much less than the
        # noise, so the info reward keeps paying for clearer differences instead of saturating. The info reward
        # itself still evaluates Q on the clean features.
        # With a posterior window (post_window > 1) every window element (frame j, feature f) gets its own sd: the sd
        # of that element over all expert windows, cut like the policy's windows (win_n frames win_s control steps
        # apart, centred when post_window_center is on) inside one clip. As for the windowed critic, a clip ends where
        # a transition's next observation is not the next transition's observation; windows that would cross a clip
        # end are skipped. Clip ends only cut the windows; both styles are pooled and no labels are used.
        post_noise = float(getattr(config, "post_input_noise", 0.0) or 0.0)
        if post_noise > 0 and win_n == 1:
            e_feat = _post_in(np.asarray(expert_dataset.observations, dtype=np.float64).reshape((-1, obs_dim)))
            # a numpy constant: this setup code already runs under jit, so jnp.asarray would make it a tracer
            post_noise_sd = (post_noise * e_feat.std(axis=0)).astype(np.float32)
            print("posterior input noise:", post_noise, "x expert sd -> noise sd per feature",
                  np.round(post_noise_sd, 4).tolist())
        elif post_noise > 0:
            pe_obs = np.asarray(expert_dataset.observations, dtype=np.float64).reshape((-1, obs_dim))
            pe_next = np.asarray(expert_dataset.next_observations, dtype=np.float64).reshape((-1, obs_dim))
            pe_ends = np.flatnonzero(np.r_[np.any(pe_next[:-1] != pe_obs[1:], axis=-1), True])
            pe_wins, pe_start = [], 0
            for pe_end in pe_ends:
                # the clip's states: its observations plus the next observation of its last transition
                clip = _post_in(np.concatenate([pe_obs[pe_start:pe_end + 1], pe_next[pe_end:pe_end + 1]], axis=0))
                n_win = clip.shape[0] - win_len + 1
                if n_win > 0:
                    w = clip[np.arange(n_win)[:, None] + win_s * np.arange(win_n)[None, :]]   # (n_win, win_n, feat)
                    if win_center:
                        w = w - np.mean(w, axis=1, keepdims=True)
                    pe_wins.append(w.reshape((n_win, win_n * feat_dim)))
                pe_start = pe_end + 1
            assert pe_wins, "post_input_noise: no expert clip is long enough for one posterior window"
            pe_wins = np.concatenate(pe_wins, axis=0)
            # a numpy constant (see above); shape (win_n * feat_dim,), the layout of _q_window's output
            post_noise_sd = (post_noise * pe_wins.std(axis=0)).astype(np.float32)
            print("posterior input noise:", post_noise, "x expert window sd |", len(pe_ends), "expert clips,",
                  pe_wins.shape[0], "expert windows | noise sd per window element (frame x feature)",
                  np.round(post_noise_sd.reshape((win_n, feat_dim)), 4).tolist())

        # optional second WGAN critic on the posterior window, default off (wcrit_coef = 0). It scores the window Q
        # sees (post_window frames of the post_obs_ind features, post_window_stride control steps apart, centred when
        # post_window_center is on; never the amplitude transform) against expert windows cut the same way inside each
        # clip (both styles pooled, no labels); with post_mirror_perm every training batch is also mirrored left/right.
        # Frame by frame, a March-timed cycle with too little lift, a one-legged march or short quick steps can look
        # expert-like; over a window they do not. Its score, centred over the batch's real windows, is added to the
        # reward with weight wcrit_coef (ramped like the info reward when wcrit_ramp_start is set). It has its own
        # parameters and optimiser state (disc_tx settings) and is not saved with the agent.
        wc_coef = float(getattr(config, "wcrit_coef", 0.0) or 0.0)
        wc_on = wc_coef > 0
        if wc_on:
            assert win_n > 1, "wcrit_coef needs a posterior window (post_window > 1)"
            wc_gp = float(getattr(config, "wgan_gp", 0.0) or 0.0)
            assert wc_gp > 0, "wcrit_coef needs the gradient penalty (wgan_gp > 0)"
            wc_ramp_start = getattr(config, "wcrit_ramp_start", None)
            wc_ramp_len = float(getattr(config, "wcrit_ramp_updates", 1) or 1)
            we_obs = np.asarray(expert_dataset.observations, dtype=np.float32).reshape((-1, obs_dim))
            we_next = np.asarray(expert_dataset.next_observations, dtype=np.float32).reshape((-1, obs_dim))
            we_ends = np.flatnonzero(np.r_[np.any(we_next[:-1] != we_obs[1:], axis=-1), True])
            we_wins, we_start = [], 0
            for we_end in we_ends:
                # the clip's states: its observations plus the next observation of its last transition
                clip = _post_in(np.concatenate([we_obs[we_start:we_end + 1], we_next[we_end:we_end + 1]], axis=0))
                n_win = clip.shape[0] - win_len + 1
                if n_win > 0:
                    w = clip[np.arange(n_win)[:, None] + win_s * np.arange(win_n)[None, :]]   # (n_win, win_n, feat)
                    if win_center:
                        w = w - np.mean(w, axis=1, keepdims=True)
                    we_wins.append(w.reshape((n_win, win_n * feat_dim)))
                we_start = we_end + 1
            assert we_wins, "wcrit_coef: no expert clip is long enough for one posterior window"
            we_wins = np.concatenate(we_wins, axis=0).astype(np.float32)
            print("== window critic: weight", wc_coef, "| ramp", "none" if wc_ramp_start is None else
                  f"from update {wc_ramp_start} over {wc_ramp_len} updates", "|", len(we_ends), "expert clips,",
                  we_wins.shape[0], "expert windows of", we_wins.shape[1], "dims | mirrored:", mirror_perm is not None)
            wc_exp_win = jnp.asarray(we_wins)

            def _wc_weight(step):
                if wc_ramp_start is None:
                    return wc_coef
                update = step // (config.num_minibatches * config.update_epochs)
                return wc_coef * jnp.clip((update - wc_ramp_start) / wc_ramp_len, 0.0, 1.0)

            def _wc_mirror(x):
                return x.reshape((-1, win_n, feat_dim))[..., mirror_perm].reshape(x.shape)

            def _wc_log(u, w, p, e, sd, real):
                u = int(np.asarray(u).ravel()[0])
                if u < 3 or u % 50 == 0:
                    print(f"== window critic: update {u} | weight {float(np.mean(w)):.3f} | score policy "
                          f"{float(np.mean(p)):.3f} expert {float(np.mean(e)):.3f} | reward sd {float(np.mean(sd)):.3f}"
                          f" | real windows {float(np.mean(real)):.3f}", flush=True)

        # optional left/right mirror-symmetry loss on the policy (Yu, Turk & Liu 2018), default off (sym_coef = 0).
        # The PPO loss gets sym_coef * mean over batch and action dims of (mu(s) - M_a(mu(M_o(s))))^2: mu = the mean of
        # the action distribution, M_o / M_a = signed permutations mirroring the env observation (sym_obs_perm /
        # sym_obs_sign over the obs dims before the latent code is appended; the code dims stay as they are) and the
        # action (sym_act_perm / sym_act_sign), mirrored[i] = sign[i] * x[perm[i]]. The gradient flows through both
        # policy passes, as in Yu et al. No random numbers and no new state, so nothing saved with the agent changes.
        # Normalisation: the network's RunningMeanStd layer merges every batch it sees into the stored statistics
        # BEFORE normalising, so the PPO loss normalises each minibatch with (stored stats + that minibatch); the
        # merged statistics come back in the pass's run_stats updates, which the PPO loss discards (only rollouts store
        # them). A plain second pass on the mirrored minibatch would be normalised with other statistics (merged with
        # the mirrored batch). Instead the mirrored pass runs the same network with its RunningMeanStd call intercepted
        # (flax intercept_methods) and replaced by (x - mean) / sqrt(var + 1e-8) with exactly the mean and var the
        # original pass used. That pass gets run_stats immutable: flax would raise if the interception ever missed,
        # and the stored statistics are never written.
        sym_coef = float(getattr(config, "sym_coef", 0.0) or 0.0)
        assert sym_coef >= 0.0, f"sym_coef must be >= 0, got {sym_coef}"
        sym_on = sym_coef > 0
        if sym_on:
            from flax.linen import intercept_methods as _flax_intercept_methods
            from loco_mujoco.algorithms.common.networks import RunningMeanStd
            sym_act_dim = int(env.info.action_space.shape[0])
            assert sym_act_dim == int(network.action_dim), "symmetry loss: env and policy action dims differ"
            sym_log_every = int(getattr(config, "sym_log_every", 50) or 50)
            assert sym_log_every >= 1, "sym_log_every must be >= 1"

            def _sym_map(what, n):
                # config lists -> (perm, sign) with mirrored[i] = sign[i] * x[perm[i]], checked
                perm, sign = getattr(config, f"sym_{what}_perm", None), getattr(config, f"sym_{what}_sign", None)
                assert perm is not None and sign is not None, f"sym_coef > 0 needs sym_{what}_perm and sym_{what}_sign"
                perm, sign = np.asarray(list(perm)), np.asarray(list(sign), dtype=np.float64)
                assert perm.shape == (n,) and sign.shape == (n,), \
                    f"sym_{what}_perm / sym_{what}_sign have {perm.size} / {sign.size} entries, the {what} has {n} dims"
                assert np.issubdtype(perm.dtype, np.integer) and sorted(perm.tolist()) == list(range(n)), \
                    f"sym_{what}_perm is not a permutation of 0..{n - 1}"
                assert np.all(np.abs(sign) == 1.0), f"sym_{what}_sign must hold only +1 and -1"
                bad = np.flatnonzero((perm[perm] != np.arange(n)) | (sign * sign[perm] != 1.0))
                assert bad.size == 0, f"the sym_{what} map applied twice is not the identity at dims {bad.tolist()}"
                x = np.random.default_rng(0).normal(size=n)
                assert np.array_equal(sign * (sign * x[perm])[perm], x), f"the sym_{what} map applied twice != identity"
                return perm.astype(np.int32), sign.astype(np.float32)

            sym_obs_perm, sym_obs_sign = _sym_map("obs", obs_dim)
            sym_act_perm, sym_act_sign = _sym_map("act", sym_act_dim)

            sym_pairs = [[[i, int(j)] for i, j in enumerate(p) if i < j] for p in (sym_obs_perm, sym_act_perm)]
            sym_neg = [np.flatnonzero(s < 0).tolist() for s in (sym_obs_sign, sym_act_sign)]
            print(f"== symmetry loss: coef {sym_coef}, env obs dims {obs_dim}, action dims {sym_act_dim}, swapped "
                  f"pairs obs {len(sym_pairs[0])} action {len(sym_pairs[1])}, negated dims obs {len(sym_neg[0])} "
                  f"action {len(sym_neg[1])} | obs pairs {sym_pairs[0]} negated {sym_neg[0]} | action pairs "
                  f"{sym_pairs[1]} negated {sym_neg[1]} | log every {sym_log_every} updates", flush=True)

            def _sym_loss(params, obs_aug, pi, run_upd):
                # obs_aug: the minibatch's policy inputs (env obs + one-hot code); pi: the policy on them; run_upd: the
                # run_stats updates of that pass = the statistics it normalised with
                obs_m = jnp.concatenate([sym_obs_sign * obs_aug[..., sym_obs_perm], obs_aug[..., obs_dim:]], axis=-1)
                assert list(run_upd["run_stats"].keys()) == ["RunningMeanStd_0"], list(run_upd["run_stats"].keys())
                norm = run_upd["run_stats"]["RunningMeanStd_0"]
                hits = []

                def _fixed_norm(next_fun, args, kwargs, context):
                    if isinstance(context.module, RunningMeanStd) and context.method_name == "__call__":
                        hits.append(context.module.name)
                        x = jnp.atleast_2d(args[0])   # as RunningMeanStd.__call__, minus the statistics update
                        return jnp.squeeze((x - norm["mean"]) / jnp.sqrt(norm["var"] + 1e-8))
                    return next_fun(*args, **kwargs)

                with _flax_intercept_methods(_fixed_norm):
                    pi_m, _ = network.apply({'params': params, 'run_stats': run_upd["run_stats"]}, obs_m)
                assert len(hits) == 1, f"symmetry loss: expected one RunningMeanStd call in the policy, got {hits}"
                mu_back = sym_act_sign * pi_m.mean()[..., sym_act_perm]   # mirrored state's mean action, mirrored back
                return jnp.mean(jnp.square(pi.mean() - mu_back))

            def _sym_log(u, sym_l, act_l, val_l, ent):
                u = int(np.asarray(u).ravel()[0])
                if u < 3 or u % sym_log_every == 0:
                    print(f"== symmetry: update {u} | coef {sym_coef} | sym loss {float(np.mean(sym_l)):.6g} | actor "
                          f"loss {float(np.mean(act_l)):.6g} | value loss {float(np.mean(val_l)):.6g} | entropy "
                          f"{float(np.mean(ent)):.6g}", flush=True)

        # optional centring of the critic score in the reward, default off: the reward then uses D(s) minus its mean
        # over the current rollout batch, so the per-step survival bonus is reward_bias alone instead of reward_bias
        # plus the critic's arbitrary WGAN level. Differences between states, and the critic itself, are unchanged.
        disc_center = bool(getattr(config, "disc_reward_center", False))
        if disc_center:
            print("critic reward centring: on (batch mean of the critic score subtracted in the reward)")

        # optional windowed critic, default off (disc_window = 1): the critic scores disc_window frames spaced
        # disc_window_stride control steps apart, the last one being the state after the step. Expert windows are cut
        # inside one clip; a clip ends where a transition's next observation is not the next transition's observation.
        dwin_n = int(getattr(config, "disc_window", 1) or 1)
        dwin_s = int(getattr(config, "disc_window_stride", 1) or 1)
        dwin_on = dwin_n > 1
        dwin_len = (dwin_n - 1) * dwin_s + 1   # control steps spanned by one window, both ends included
        disc_dim = dwin_n * obs_dim
        if dwin_on:
            e_obs = np.asarray(expert_dataset.observations, dtype=np.float32).reshape((-1, obs_dim))
            e_next = np.asarray(expert_dataset.next_observations, dtype=np.float32).reshape((-1, obs_dim))
            ends = np.flatnonzero(np.r_[np.any(e_next[:-1] != e_obs[1:], axis=-1), True])
            wins, start = [], 0
            for end in ends:
                frames = np.concatenate([e_obs[start:end + 1], e_next[end:end + 1]], axis=0)
                n_win = frames.shape[0] - dwin_len + 1
                if n_win > 0:
                    idx = np.arange(n_win)[:, None] + dwin_s * np.arange(dwin_n)[None, :]
                    wins.append(frames[idx].reshape((n_win, disc_dim)))
                start = end + 1
            exp_win = jnp.asarray(np.concatenate(wins, axis=0))
            print("critic window:", dwin_n, "frames,", dwin_s, "control steps apart |", len(ends), "expert clips,",
                  exp_win.shape[0], "expert windows of", disc_dim, "dims")

        # optional style latent for language, default off (style_latent = null), see conf_lang.yaml. Unlike the options
        # above it uses the style label of each expert clip (clip_styles).
        # The policy gets one number z instead of the one-hot code: style_latent[0] asks for style 0, style_latent[1] for
        # style 1, a value between them for a mix with the weights w = (1 - a, a), a = the share of style 1. With
        # probability style_mix_prob an episode draws z uniformly between the two values, else it gets one of them.
        # style_open = [first update, number of updates]: before the first update every episode asks for style 1; then the
        # lower end of z moves linearly from style 1 to style 0. Without it the walks near style 0 start late: single frames
        # of a quiet walk look like standing.
        # - Critic: one output (head) per style. Each policy row is assigned to a style drawn from its w and paired with an
        #   expert row of that style. The reward is the weighted sum of the heads' scores minus their batch means. The heads
        #   are rescaled so that both change by the same amount between the two clips. The weights are
        #   1/2 + sign(w - 1/2) |2 w - 1|^style_critic_power / 2. With a power above 1 the two heads count almost the same
        #   between the styles: a score falls about linearly with the distance to its clip, so a sum with unequal weights is
        #   always best at one of the two clips.
        # - Posterior: trained on the policy's own windows with the commanded w as the target; it never sees the clips or
        #   their labels. The info reward is -KL(w || Q), which is log Q(c|s) at the two styles.
        # - Legs (style_degree_coef): each joint of style_degree_legs (observation dims, one list per leg) has a swing
        #   (standard deviation) and a mean angle over the posterior's window, rescaled so that their averages over the
        #   windows of the two styles' clips are 0 and 1 (one scale for both legs). With e = the mean squared distance of the
        #   two numbers to style_degree_gain * a + style_degree_offset (one pair per joint of a leg), the reward is
        #   coef * mean over the joints and over the widths style_degree_sigma of exp(-e / sigma^2).
        # - Arms (style_arm_coef): the joints style_arm_ind are free inside the range they have in the clips (5th to 95th
        #   percentile, interpolated with a). With d = the distance to that range in rad, the reward is coef * mean over the
        #   joints and over the widths style_arm_sigma of exp(-d^2 / sigma^2).
        # - Trunk (style_trunk_coef, style_trunk_sigma): the same for the forward lean of the pelvis.
        # The leg, arm and trunk rewards enter minus their batch means, as the critic score does: both are positive and would
        # otherwise also pay for merely staying upright.
        style_latent = cls._style_latent(config)
        style_on = style_latent is not None
        if style_on:
            assert disc_center and win_n > 1 and win_center and post_ind is not None and config.wgan_gp > 0 and \
                not dwin_on and not wc_on, "style_latent needs the critic and posterior settings of conf_K"
            clip_styles = np.array([int(c) for c in config.clip_styles])
            clip_rows = np.diff(np.asarray(env.th.traj.data.split_points)) - 1   # a clip of L frames gives L - 1 rows
            assert len(clip_styles) == len(clip_rows) and set(clip_styles) == {0, 1}, \
                f"clip_styles needs one style (0 or 1) for each of the {len(clip_rows)} expert clips, got {clip_styles}"
            assert 0 <= config.style_mix_prob <= 1, "style_mix_prob must be between 0 and 1"
            s_obs = np.asarray(expert_dataset.observations, dtype=np.float64).reshape((-1, obs_dim))
            s_next = np.asarray(expert_dataset.next_observations, dtype=np.float64).reshape((-1, obs_dim))
            assert len(s_obs) == clip_rows.sum(), "clip_styles: the expert rows do not match the clips"
            exp_style = np.repeat(clip_styles, clip_rows)
            exp_rows = np.argsort(exp_style, kind="stable")   # the rows of style 0, then those of style 1
            exp_count = np.bincount(exp_style)
            exp_first = np.cumsum(exp_count) - exp_count

            def _expert_rows(key, styles):
                # index of a random expert row of each given style
                k = jax.random.randint(key, styles.shape, 0, jnp.asarray(exp_count)[styles])
                return jnp.asarray(exp_rows)[jnp.asarray(exp_first)[styles] + k]

            def _style_weights(z):
                a = (z - style_latent[0]) / (style_latent[1] - style_latent[0])
                return jnp.stack([1.0 - a, a], axis=-1)

            critic_power = float(getattr(config, "style_critic_power", 1.0))

            def _critic_weights(w):
                d = 2.0 * w - 1.0
                return w if critic_power == 1.0 else 0.5 + 0.5 * jnp.sign(d) * jnp.abs(d) ** critic_power

            def _head_scale(critic_state):
                # (2,): mean gap / gap of each head, gap = its mean score on its own clips minus that on the other clips
                e = cls._critic_scores(jnp.asarray(s_obs, dtype=jnp.float32), discriminator, critic_state)
                own = jnp.asarray(exp_style)[:, None] == jnp.arange(2)[None]
                gap = jnp.sum(e * own, axis=0) / exp_count - jnp.sum(e * ~own, axis=0) / exp_count[::-1]
                gap = jnp.maximum(gap, 1e-3)
                return jnp.clip(jnp.mean(gap) / gap, 0.5, 2.0)

            def _kernel(sq_dist, sigmas):
                return sum(jnp.exp(-sq_dist / sigma ** 2) for sigma in sigmas) / len(sigmas)

            # legs: scale of the features, from the expert's windows (cut inside each clip like the policy's)
            leg_coef = float(getattr(config, "style_degree_coef", 0.0) or 0.0)
            leg_gain = float(config.style_degree_gain)
            leg_offset = np.array([[float(x) for x in pair] for pair in config.style_degree_offset], dtype=np.float32)
            leg_sigma = [float(x) for x in config.style_degree_sigma]
            assert all(int(i) in post_ind for leg in config.style_degree_legs for i in leg), \
                "style_degree_legs must be a subset of post_obs_ind"
            leg_pos = np.array([[post_ind.tolist().index(int(i)) for i in leg] for leg in config.style_degree_legs])
            leg_win = [[], []]
            for end, rows, style in zip(np.cumsum(clip_rows), clip_rows, clip_styles):
                clip = _post_in(np.concatenate([s_obs[end - rows:end], s_next[end - 1:end]], axis=0))
                w = clip[np.arange(len(clip) - win_len + 1)[:, None] + win_s * np.arange(win_n)[None, :]]
                leg_win[style].append(np.stack([w.std(axis=1)[:, leg_pos], w.mean(axis=1)[:, leg_pos]], axis=-1))
            # (1, joints, 2): the mean over the windows of a style, then over the legs
            leg_ref = [np.concatenate(x, axis=0).mean(axis=0).mean(axis=0, keepdims=True) for x in leg_win]
            leg_0, leg_span = leg_ref[0].astype(np.float32), (leg_ref[1] - leg_ref[0]).astype(np.float32)

            def _leg_features(win, last):
                # centred windows (..., win_n * feat_dim) and their last frame before centring (..., feat_dim) ->
                # (..., legs, joints, 2): swing and mean angle, rescaled
                w = win.reshape(win.shape[:-1] + (win_n, feat_dim))
                swing = jnp.sqrt(jnp.mean(jnp.square(w), axis=-2))[..., leg_pos]
                angle = (last - w[..., -1, :])[..., leg_pos]
                return (jnp.stack([swing, angle], axis=-1) - leg_0) / leg_span

            # arms: their range in the clips of each style, (2, joints)
            arm_coef = float(getattr(config, "style_arm_coef", 0.0) or 0.0)
            arm_ind = np.array([int(i) for i in config.style_arm_ind])
            arm_sigma = [float(x) for x in config.style_arm_sigma]
            arm_lo, arm_hi = (np.stack([np.percentile(s_obs[exp_style == c][:, arm_ind], p, axis=0)
                                        for c in (0, 1)]).astype(np.float32) for p in (5, 95))

            # trunk: range of the forward lean in the clips of each style, (2,)
            trunk_coef = float(getattr(config, "style_trunk_coef", 0.0) or 0.0)
            trunk_sigma = [float(x) for x in config.style_trunk_sigma]

            def _lean(obs, xp=jnp):
                # rad, from the pelvis quaternion (w, x, y, z) in the observation
                qw, qx, qy, qz = (obs[..., int(i)] for i in getattr(config, "speed_reward_quat_ind", [1, 2, 3, 4]))
                return xp.arcsin(xp.clip(2 * (qw * qy - qz * qx), -1.0, 1.0))

            lean_lo, lean_hi = (np.array([np.percentile(_lean(s_obs[exp_style == c], np), p) for c in (0, 1)],
                                         dtype=np.float32) for p in (5, 95))
            print("style latent: z =", style_latent.tolist(), "| mixed episodes", config.style_mix_prob,
                  "| expert rows per style", exp_count.tolist(), "\n  legs: swing and mean angle (rad) of style 0",
                  leg_ref[0][0].round(3).tolist(), "style 1", leg_ref[1][0].round(3).tolist(),
                  "\n  arms: range (degrees) of style 0", np.degrees([arm_lo[0], arm_hi[0]]).round().tolist(),
                  "style 1", np.degrees([arm_lo[1], arm_hi[1]]).round().tolist(),
                  "\n  trunk: forward lean (degrees) of style 0", np.degrees([lean_lo[0], lean_hi[0]]).round(1).tolist(),
                  "style 1", np.degrees([lean_lo[1], lean_hi[1]]).round(1).tolist())

            def _style_log(u, a, q1, legs, ok, arms):
                # what the policy does for each range of a: the two leg numbers should be near their target
                u = int(np.asarray(u).ravel()[0])
                if u >= 3 and u % 50:
                    return
                a, q1, legs, ok, arms = (np.asarray(x) for x in (a, q1, legs, ok, arms))
                bins = [("0", a == 0), ("0-1/3", (a > 0) & (a < 1 / 3)), ("1/3-2/3", (a >= 1 / 3) & (a < 2 / 3)),
                        ("2/3-1", (a >= 2 / 3) & (a < 1)), ("1", a == 1)]
                print(f"== style: update {u} | a: Q(style 1), leg swing, leg angle, arm distance (degrees) | " + " | ".join(
                    f"{name}: {q1[m].mean():.2f} {legs[m & ok][..., 0].mean():.2f} {legs[m & ok][..., 1].mean():.2f} "
                    f"{np.degrees(arms[m].mean()):.0f}" for name, m in bins if (m & ok).any()), flush=True)

        def _draw_codes(key, step=0):
            # the command of every env: a random code, or with style_latent a value of z (step: optimizer steps of the policy)
            if not style_on:
                return jax.random.randint(key, (config.num_envs,), 0, n_codes)
            k_mix, k_end, k_z = jax.random.split(key, 3)
            ends = jnp.asarray(style_latent)[jax.random.randint(k_end, (config.num_envs,), 0, n_codes)]
            between = jax.random.uniform(k_z, (config.num_envs,), minval=style_latent[0], maxval=style_latent[1])
            z = jnp.where(jax.random.uniform(k_mix, (config.num_envs,)) < config.style_mix_prob, between, ends)
            z_open = getattr(config, "style_open", None)
            if z_open is None:
                return z
            update = step / (config.num_minibatches * config.update_epochs)
            opened = jnp.clip((update - float(z_open[0])) / float(z_open[1]), 0.0, 1.0)
            return style_latent[1] - (style_latent[1] - z) * opened

        # optional surrogate speed reward (reward augmentation, InfoGAIL Sec. 3.2), default off:
        # speed_reward_coef * exp(-((v_bar - target) / sigma)^2), v_bar = pelvis velocity along the pelvis heading,
        # smoothed per episode (exponential moving average, time constant speed_reward_tau seconds). The target
        # defaults to the mean forward speed of all expert observations (both styles together, no labels).
        speed_coef = float(getattr(config, "speed_reward_coef", 0.0) or 0.0)
        speed_on = speed_coef > 0
        # speed_reward_start: weight of the speed reward before the ramp of the info reward; it moves to speed_reward_coef
        # with that ramp (a high weight from the start favours quick small steps). Default: speed_reward_coef all the time.
        speed_start = getattr(config, "speed_reward_start", None)
        assert speed_start is None or ramp_start is not None, "speed_reward_start needs info_ramp_start"

        def _speed_weight(step):
            if speed_start is None:
                return speed_coef
            update = step // (config.num_minibatches * config.update_epochs)
            return float(speed_start) + (speed_coef - float(speed_start)) * jnp.clip((update - ramp_start) / ramp_len, 0.0, 1.0)

        if speed_on:
            sp_quat = [int(i) for i in getattr(config, "speed_reward_quat_ind", [1, 2, 3, 4])]
            sp_vel = [int(i) for i in getattr(config, "speed_reward_vel_ind", [24, 25])]
            assert len(sp_quat) == 4 and len(sp_vel) == 2 and max(sp_quat + sp_vel) < obs_dim, \
                "speed_reward_quat_ind / speed_reward_vel_ind do not fit the observation"

        def _yaw(obs, xp=jnp):
            qw, qx, qy, qz = (obs[..., i] for i in sp_quat)
            return xp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))

        def _fwd_speed(obs, xp=jnp):
            yaw = _yaw(obs, xp)
            return obs[..., sp_vel[0]] * xp.cos(yaw) + obs[..., sp_vel[1]] * xp.sin(yaw)

        if speed_on:
            exp_obs = np.asarray(expert_dataset.observations, dtype=np.float64).reshape((-1, obs_dim))
            exp_v = _fwd_speed(exp_obs, np)
            exp_yaw = _yaw(exp_obs, np)
            exp_side = -exp_obs[:, sp_vel[0]] * np.sin(exp_yaw) + exp_obs[:, sp_vel[1]] * np.cos(exp_yaw)
            sp_target = getattr(config, "speed_reward_target", None)
            sp_target = float(np.mean(exp_v)) if sp_target is None else float(sp_target)
            sp_sigma = float(getattr(config, "speed_reward_sigma", 0.2))
            sp_tau = float(getattr(config, "speed_reward_tau", 1.0))
            try:
                ctrl_dt = float(env.dt)
            except Exception:
                ctrl_dt = float(env.info.dt)
            sp_alpha = 1.0 - float(np.exp(-ctrl_dt / sp_tau))
            print("speed reward: coef", speed_coef, "| target", round(sp_target, 4), "m/s | sigma", sp_sigma,
                  "| tau", sp_tau, "s, control dt", ctrl_dt, "-> alpha", round(sp_alpha, 5),
                  "| quaternion obs", sp_quat, "velocity obs", sp_vel)
            print("speed reward check on", exp_obs.shape[0], "expert observations: forward speed mean",
                  round(float(np.mean(exp_v)), 4), "sd", round(float(np.std(exp_v)), 4), "| sideways mean",
                  round(float(np.mean(exp_side)), 4))

        # optional foot-lift reward (reward augmentation, InfoGAIL Sec. 3.2), default off:
        # foot_lift_reward_coef * clip(level / foot_lift_floor, 0, 1), level = the lower of the two feet's highest
        # lift over the last foot_lift_window seconds; a foot's lift = lowest point of its contact capsules above the
        # floor. foot_lift_floor (m) is read off the pooled expert data (both styles together, no labels). A new
        # episode starts with a grace window filled with the floor value.
        lift_coef = float(getattr(config, "foot_lift_reward_coef", 0.0) or 0.0)
        lift_on = lift_coef > 0
        n_spd = 1 if speed_on else 0
        lift_caps = []
        if lift_on:
            import mujoco
            lift_floor = float(getattr(config, "foot_lift_floor", 0.0) or 0.0)
            assert lift_floor > 0, "foot_lift_floor (m) must be set when foot_lift_reward_coef > 0"
            try:
                lift_dt = float(env.dt)
            except Exception:
                lift_dt = float(env.info.dt)
            lift_w = max(2, int(round(float(getattr(config, "foot_lift_window", 1.5)) / lift_dt)))
            lift_geoms = getattr(config, "foot_lift_geoms", None) or [["left_foot1", "left_foot2"],
                                                                      ["right_foot1", "right_foot2"]]
            for names in lift_geoms:
                caps = []
                for name in names:
                    gid = int(mujoco.mj_name2id(env._model, mujoco.mjtObj.mjOBJ_GEOM, str(name)))
                    assert gid >= 0 and int(env._model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE), \
                        f"foot_lift_geoms: {name} is not a capsule geom of the model"
                    caps.append((gid, float(env._model.geom_size[gid, 0]), float(env._model.geom_size[gid, 1])))
                lift_caps.append(caps)
            print("foot-lift reward: coef", lift_coef, "| floor", lift_floor, "m | window", lift_w, "steps x",
                  lift_dt, "s | per foot (geom id, radius, half length):", lift_caps)

        def _foot_heights(data):
            # (..., n_feet): per foot, min over its capsules of centre z - |capsule axis z| * half length - radius
            feet = []
            for caps in lift_caps:
                lows = [data.geom_xpos[..., g, 2] - jnp.abs(data.geom_xmat[..., g, 2, 2]) * hl - r
                        for g, r, hl in caps]
                feet.append(jnp.min(jnp.stack(lows, axis=-1), axis=-1))
            return jnp.stack(feet, axis=-1)

        def _q_window(hist):
            # hist (..., win_len, feat_dim), oldest frame first -> (..., win_n * feat_dim)
            frames = hist[..., ::win_s, :]
            if win_center:
                frames = frames - jnp.mean(frames, axis=-2, keepdims=True)
            return frames.reshape(frames.shape[:-2] + (win_n * feat_dim,))

        if agent_state is not None:
            train_state, disc_train_state, post_train_state = \
                agent_state.train_state, agent_state.disc_train_state, agent_state.post_train_state
        else:
            train_state, disc_train_state, post_train_state = None, None, None

        if train_state is None:
            rng, _rng1, _rng2, _rng3 = jax.random.split(rng, 4)
            network_params = network.init(_rng1, jnp.zeros(obs_dim + (1 if style_on else n_codes)))
            discrim_params = discriminator.init(_rng2, jnp.zeros(disc_dim))
            post_params = posterior.init(_rng3, jnp.zeros(q_net_dim))

        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params["params"] if train_state is None else train_state.params,
            run_stats=network_params["run_stats"] if train_state is None else train_state.run_stats,
            tx=tx,
        )
        disc_train_state = TrainState.create(
            apply_fn=discriminator.apply,
            params=discrim_params["params"] if disc_train_state is None else disc_train_state.params,
            run_stats=discrim_params["run_stats"] if disc_train_state is None else disc_train_state.run_stats,
            tx=disc_tx,
        )
        post_train_state = TrainState.create(
            apply_fn=posterior.apply,
            params=post_params["params"] if post_train_state is None else post_train_state.params,
            run_stats=post_params["run_stats"] if post_train_state is None else post_train_state.run_stats,
            tx=post_tx,
        )
        wc_carry = ()
        if wc_on:
            wc_params = discriminator.init(jax.random.fold_in(rng, 7919), jnp.zeros(win_n * feat_dim))
            wc_carry = (TrainState.create(apply_fn=discriminator.apply, params=wc_params["params"],
                                          run_stats=wc_params["run_stats"], tx=disc_tx),)

        env = cls._wrap_env(env, config)

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config.num_envs)
        obsv, env_state = env.reset(reset_rng)
        if win_n > 1:
            hist = jnp.repeat(_post_in(obsv)[:, None, :], win_len, axis=1)
        else:
            hist = jnp.zeros((config.num_envs, 1, 1))
        # smoothed forward speed per env for the speed reward (carried only when the option is on)
        spd_carry = (_fwd_speed(obsv),) if speed_on else ()
        # foot-lift window per env (carried only when that option is on): lift of each foot over the last lift_w
        # steps; it starts as a grace window filled with the floor value
        lift_carry = (jnp.full((config.num_envs, lift_w, len(lift_caps)), lift_floor),) if lift_on else ()
        n_lift = 1 if lift_on else 0
        # windowed critic only: the last dwin_len - 1 observations of each env (oldest first) and how many of them,
        # counted back from the newest, belong to the current episode
        crit_carry = ((jnp.repeat(obsv[:, None, :], dwin_len - 1, axis=1), jnp.ones((config.num_envs,), jnp.int32))
                      if dwin_on else ())

        # latent codes are sampled uniformly per env; a new code is drawn one step after an episode ends, so that
        # the (final observation, old code) pair used for value bootstrapping stays consistent
        rng, _rng = jax.random.split(rng)
        codes = _draw_codes(_rng)
        pending_reset = jnp.zeros(config.num_envs, dtype=bool)

        train_state_buffer = TrainStateBuffer.create(train_state, config.validation.num)

        def _update_step(runner_state, unused):
            if wc_on:
                wc_train_state = runner_state[-1]
                runner_state = runner_state[:-1]

            def _env_step(runner_state, unused):
                (train_state, disc_train_state, post_train_state, env_state, last_obs, codes, pending_reset,
                 train_state_buffer, rng, hist, *spd_carry) = runner_state
                crit_carry = spd_carry[n_spd + n_lift:]   # windowed critic only: [frame history, frame count]
                lift_carry = spd_carry[n_spd:n_spd + n_lift]   # extra carries: [smoothed speed] + [foot-lift window], each only when on
                spd_carry = spd_carry[:n_spd]

                rng, _rng = jax.random.split(rng)
                obs_aug = cls._augment_obs(last_obs, codes, n_codes, style_latent)
                y, updates = network.apply({'params': train_state.params,
                                            'run_stats': train_state.run_stats},
                                           obs_aug, mutable=["run_stats"])
                pi, value = y
                train_state = train_state.replace(run_stats=updates['run_stats'])
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                obsv, reward, absorbing, done, info, env_state = env.step(env_state, action)

                logged_metrics = env_state.find(LogEnvState).metrics

                transition = Transition(
                    done, absorbing, action, value, reward, log_prob, obs_aug, info,
                    env_state.additional_carry.traj_state, logged_metrics
                )

                rng, _rng = jax.random.split(rng)
                new_codes = _draw_codes(_rng, train_state.step)
                codes = jnp.where(pending_reset, new_codes, codes)
                hist_restart = pending_reset   # the code switches after this step: a new history starts with obsv
                pending_reset = done.astype(bool)

                # posterior window of the state this transition starts from (last_obs); then the history moves on to
                # obsv. At done the wrapper returns the old episode's last observation, so the step after done still
                # belongs to the old episode (and the old code); the new history starts with the next observation
                if win_n > 1:
                    q_feat = _q_window(hist)
                    f_new = _post_in(obsv)
                    shifted = jnp.concatenate([hist[:, 1:], f_new[:, None, :]], axis=1)
                    fresh = jnp.repeat(f_new[:, None, :], win_len, axis=1)
                    hist = jnp.where(hist_restart[:, None, None], fresh, shifted)
                else:
                    q_feat = jnp.zeros((config.num_envs, 0))

                # smoothed forward speed of the state this transition starts from (it already includes last_obs);
                # then it moves on to obsv and restarts where the posterior history restarts (first obs of a new episode)
                spd_out = ()
                if speed_on:
                    spd_t = spd_carry[0]
                    v_new = _fwd_speed(obsv)
                    spd_carry = [jnp.where(hist_restart, v_new, (1.0 - sp_alpha) * spd_t + sp_alpha * v_new)]
                    spd_out = (spd_t,)

                # foot-lift level of the state this transition starts from (window up to last_obs); then the window moves
                # on to the state after this step and restarts (grace window) where the posterior history restarts
                lift_out = ()
                if lift_on:
                    lift_buf = lift_carry[0]
                    lift_out = (jnp.min(jnp.max(lift_buf, axis=1), axis=-1),)
                    h_new = _foot_heights(env_state.data).astype(lift_buf.dtype)
                    shifted = jnp.concatenate([lift_buf[:, 1:], h_new[:, None, :]], axis=1)
                    fresh = jnp.concatenate([jnp.full_like(lift_buf[:, 1:], lift_floor), h_new[:, None, :]], axis=1)
                    lift_carry = [jnp.where(hist_restart[:, None, None], fresh, shifted)]

                # windowed critic: the window ending at the state after this step; then the history moves on to obsv
                # and restarts where the posterior history restarts (the step after an episode end is not a real window)
                crit_out = ()
                if dwin_on:
                    chist, ccnt = crit_carry
                    frames = jnp.concatenate([chist, obsv[:, None, :]], axis=1)[:, ::dwin_s, :]
                    win_ok = (ccnt >= dwin_len - 1) & jnp.logical_not(hist_restart)
                    crit_out = (frames.reshape((frames.shape[0], disc_dim)), win_ok)
                    shifted = jnp.concatenate([chist[:, 1:], obsv[:, None, :]], axis=1)
                    fresh = jnp.repeat(obsv[:, None, :], dwin_len - 1, axis=1)
                    chist = jnp.where(hist_restart[:, None, None], fresh, shifted)
                    ccnt = jnp.where(hist_restart, 1, jnp.minimum(ccnt + 1, dwin_len - 1)).astype(jnp.int32)
                    crit_carry = (chist, ccnt)

                runner_state = (train_state, disc_train_state, post_train_state, env_state, obsv, codes,
                                pending_reset, train_state_buffer, rng, hist) + tuple(spd_carry) + tuple(lift_carry) \
                    + tuple(crit_carry)
                return runner_state, (transition, q_feat) + spd_out + lift_out + crit_out

            runner_state, (traj_batch, q_batch, *spd_batch) = jax.lax.scan(
                _env_step, runner_state, None, config.num_steps
            )

            (train_state, disc_train_state, post_train_state, env_state, last_obs, codes, pending_reset,
             train_state_buffer, rng, hist, *spd_carry) = runner_state
            crit_batch = spd_batch[n_spd + n_lift:]   # windowed critic only: [critic window, window is real]
            lift_batch = spd_batch[n_spd:n_spd + n_lift]   # extra scan outputs: [smoothed speed] + [foot-lift level]
            spd_batch = spd_batch[:n_spd]
            y, _ = network.apply({'params': train_state.params,
                                  'run_stats': train_state.run_stats},
                                 cls._augment_obs(last_obs, codes, n_codes, style_latent), mutable=["run_stats"])
            pi, last_val = y

            # REWARDS: WGAN critic score + log posterior of the code that generated the visited state
            obs_raw = traj_batch.obs[..., :obs_dim]
            if style_on:
                traj_w = _style_weights(traj_batch.obs[..., obs_dim])   # (num_steps, num_envs, 2)
                flat_w = traj_w.reshape((-1, n_codes))
            else:
                traj_codes = jnp.argmax(traj_batch.obs[..., obs_dim:], axis=-1)
            flat_obs = obs_raw.reshape((-1, obs_dim))
            if dwin_on:
                flat_disc = crit_batch[0].reshape((-1, disc_dim))
                win_ok = crit_batch[1].reshape(-1)
            else:
                flat_disc = flat_obs
            scores = cls._critic_scores(flat_disc, discriminator, disc_train_state)
            if style_on:
                # every head minus its (weighted) batch mean, then the weighted sum of the heads
                crit_w = _critic_weights(flat_w)
                head_mean = jnp.sum(scores * crit_w, axis=0) / jnp.maximum(jnp.sum(crit_w, axis=0), 1e-6)
                scores = jnp.sum((scores - head_mean) * crit_w * _head_scale(disc_train_state), axis=-1)
            scores = scores.reshape(traj_batch.reward.shape)
            if dwin_on:
                # windows that are not real get the mean score of the real ones
                ok = win_ok.reshape(scores.shape)
                scores = jnp.where(ok, scores, jnp.sum(jnp.where(ok, scores, 0.0)) / jnp.maximum(jnp.sum(ok), 1))
            q_in = q_batch.reshape((-1, post_dim)) if win_n > 1 else _post_in(flat_obs)
            if style_on:
                q_logits, _ = posterior.apply({'params': post_train_state.params,
                                               'run_stats': post_train_state.run_stats},
                                              _q_net_in(q_in), mutable=["run_stats"])
                q_log = jax.nn.log_softmax(q_logits, axis=-1)
                log_q = jnp.sum(flat_w * q_log + jax.scipy.special.entr(flat_w),
                                axis=-1).reshape(traj_batch.reward.shape)   # -KL(w || Q)
            else:
                log_q = cls._log_posterior(_q_net_in(q_in), traj_codes.reshape(-1), posterior,
                                           post_train_state).reshape(traj_batch.reward.shape)
            if disc_center and not style_on:   # with style_latent the score is centred above
                disc_reward = config.disc_reward_scale * (scores - jnp.mean(scores)) + config.reward_bias
            else:
                disc_reward = config.disc_reward_scale * scores + config.reward_bias
            rewards = (config.proportion_env_reward * traj_batch.reward +
                       (1 - config.proportion_env_reward) * disc_reward +
                       _info_weight(train_state.step) * log_q)
            if speed_on:
                speed_rew = _speed_weight(train_state.step) * jnp.exp(-jnp.square((spd_batch[0] - sp_target) / sp_sigma))
                rewards = rewards + speed_rew
            if style_on:
                share = traj_w[..., 1]
                legs = _leg_features(q_batch, _post_in(obs_raw))   # (num_steps, num_envs, legs, joints, 2)
                leg_target = leg_gain * share[..., None, None, None] + leg_offset
                leg_err = jnp.mean(jnp.square(legs - leg_target), axis=-1)
                leg_rew = jnp.mean(_kernel(leg_err, leg_sigma), axis=(-2, -1))
                # windows that still hold the padding of an episode start get the mean reward of the real ones
                leg_ok = jnp.any(q_batch[..., :feat_dim] != q_batch[..., feat_dim:2 * feat_dim], axis=-1)
                leg_rew = jnp.where(leg_ok, leg_rew, jnp.sum(jnp.where(leg_ok, leg_rew, 0.0)) /
                                    jnp.maximum(jnp.sum(leg_ok), 1))
                q_arm = obs_raw[..., arm_ind]
                lo, hi = ((1 - share[..., None]) * x[0] + share[..., None] * x[1] for x in (arm_lo, arm_hi))
                arm_dist = jnp.maximum(jnp.maximum(lo - q_arm, q_arm - hi), 0.0)
                arm_rew = jnp.mean(_kernel(jnp.square(arm_dist), arm_sigma), axis=-1)
                lean = _lean(obs_raw)
                lo, hi = ((1 - share) * x[0] + share * x[1] for x in (lean_lo, lean_hi))
                lean_dist = jnp.maximum(jnp.maximum(lo - lean, lean - hi), 0.0)
                trunk_rew = trunk_coef * _kernel(jnp.square(lean_dist), trunk_sigma)
                rewards = rewards + leg_coef * (leg_rew - jnp.mean(leg_rew)) + arm_coef * (arm_rew - jnp.mean(arm_rew))
                rewards = rewards + trunk_rew - jnp.mean(trunk_rew)
                jax.debug.callback(_style_log, train_state.step // (config.num_minibatches * config.update_epochs),
                                   share, jnp.exp(q_log[:, 1]).reshape(share.shape), legs, leg_ok, arm_dist)
            if lift_on:
                lift_rew = lift_coef * jnp.clip(lift_batch[0] / lift_floor, 0.0, 1.0)
                rewards = rewards + lift_rew
            if wc_on:
                # windows that still hold the padding of an episode start repeat their first frame: not real
                wc_win = q_batch.reshape((-1, win_n * feat_dim))
                wc_ok = jnp.any(wc_win[:, :feat_dim] != wc_win[:, feat_dim:2 * feat_dim], axis=-1)
                wc_okf = wc_ok.astype(jnp.float32)
                wc_scores = cls._critic_scores(wc_win, discriminator, wc_train_state).reshape(-1)
                wc_mean = jnp.sum(wc_scores * wc_okf) / jnp.maximum(jnp.sum(wc_okf), 1.0)
                wc_w = _wc_weight(train_state.step)
                wc_rew = wc_w * jnp.where(wc_ok, wc_scores - wc_mean, 0.0)
                rewards = rewards + wc_rew.reshape(rewards.shape)

            def _calculate_gae(traj_batch, last_val, rewards):
                def _get_advantages(gae_and_next_value, x):
                    gae, next_value = gae_and_next_value
                    done, absorbing, value, reward = x
                    delta = reward + config.gamma * next_value * (1 - absorbing) - value
                    gae = delta + config.gamma * config.gae_lambda * (1 - done) * gae
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    (traj_batch.done, traj_batch.absorbing, traj_batch.value, rewards),
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val, rewards)

            # UPDATE ACTOR & CRITIC NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        y, sym_upd = network.apply({'params': params, 'run_stats': train_state.run_stats},
                                                   traj_batch.obs, mutable=["run_stats"])
                        pi, value = y
                        log_prob = pi.log_prob(traj_batch.action)

                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config.clip_eps, config.clip_eps)
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * gae
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
                        entropy = pi.entropy().mean()

                        total_loss = loss_actor + config.vf_coef * value_loss - config.ent_coef * entropy
                        if sym_on:
                            # mirror-symmetry loss, normalised with this pass's statistics (see the option's setup)
                            sym_loss = _sym_loss(params, traj_batch.obs, pi, sym_upd)
                            return total_loss + sym_coef * sym_loss, (value_loss, loss_actor, entropy, sym_loss)
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(train_state.params, traj_batch, advantages, targets)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config.minibatch_size * config.num_minibatches
                assert (
                    batch_size == config.num_steps * config.num_envs
                ), "batch size must be equal to number of steps * number of envs"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
                shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
                minibatches = jax.tree.map(
                    lambda x: jnp.reshape(x, [config.num_minibatches, -1] + list(x.shape[1:])),
                    shuffled_batch,
                )
                train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss

            if sym_on:
                # index of this update, counted from 0 as the info-reward ramp counts it (taken before the PPO update)
                sym_update = train_state.step // (config.num_minibatches * config.update_epochs)
            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config.update_epochs)
            train_state = update_state[0]
            rng = update_state[-1]
            if sym_on:
                # loss_info = (total, (value loss, actor loss, entropy, sym loss)), each (epochs, minibatches)
                _, (sym_v, sym_a, sym_e, sym_l) = loss_info
                jax.debug.callback(_sym_log, sym_update, jnp.mean(sym_l), jnp.mean(sym_a), jnp.mean(sym_v),
                                   jnp.mean(sym_e))

            def _get_one_batch(data, batch_size, rng):
                idx = jax.random.randint(rng, shape=(batch_size,), minval=0, maxval=data.shape[0])
                return data[idx]

            # > 0: gradient penalty (WGAN-GP) with this weight instead of weight clipping
            wgan_gp = float(getattr(config, "wgan_gp", 0.0) or 0.0)
            # opt-in, default raw: "normalized" takes the penalty on dD/dx_norm (critic RunningMeanStd space)
            gp_space = str(getattr(config, "wgan_gp_space", "raw") or "raw")
            assert gp_space in ("raw", "normalized"), f"wgan_gp_space must be raw or normalized, got {gp_space}"
            # opt-in, default unset: with "normalized", only these observation dims are measured in sd units
            gp_norm_ind = getattr(config, "wgan_gp_norm_ind", None)
            gp_norm_mask = None
            if gp_norm_ind is not None:
                assert gp_space == "normalized", "wgan_gp_norm_ind needs wgan_gp_space=normalized"
                gp_ind = np.asarray(list(gp_norm_ind), dtype=int)
                assert gp_ind.min() >= 0 and gp_ind.max() < obs_dim, "wgan_gp_norm_ind outside the observation"
                gp_mask = np.zeros(disc_dim, dtype=bool)
                for w in range(dwin_n):
                    gp_mask[w * obs_dim + gp_ind] = True
                gp_norm_mask = jnp.asarray(gp_mask)

            # UPDATE WGAN CRITIC
            def _update_discriminator(carry, unused):
                disc_train_state, rng = carry

                def _critic_loss(params, disc_train_state, inputs, gp_rng, styles=None):
                    scores, updates = discriminator.apply({'params': params,
                                                           'run_stats': disc_train_state.run_stats},
                                                          inputs, mutable=["run_stats"])
                    disc_train_state = disc_train_state.replace(run_stats=updates["run_stats"])
                    if style_on:
                        # inputs = policy rows, then their expert rows; each pair uses the head of its style
                        scores = jnp.take_along_axis(scores, jnp.concatenate([styles, styles])[:, None], axis=-1)[:, 0]
                    plcy_scores = scores[:config.disc_minibatch_size]
                    exp_scores = scores[config.disc_minibatch_size:]
                    loss = jnp.mean(plcy_scores) - jnp.mean(exp_scores)
                    if wgan_gp > 0:
                        # (|d D / d x| - 1)^2 at random mixes of a policy and an expert input
                        n = config.disc_minibatch_size
                        eps = jax.random.uniform(gp_rng, (n, 1))
                        mix = eps * inputs[n:] + (1.0 - eps) * inputs[:n]

                        def _score(x, style=None):
                            s, _ = discriminator.apply({'params': params, 'run_stats': updates["run_stats"]},
                                                       x[None], mutable=["run_stats"])
                            return jnp.sum(s) if style is None else s.reshape(-1)[style]
                        grad_x = (jax.vmap(jax.grad(_score))(mix, styles) if style_on
                                  else jax.vmap(jax.grad(_score))(mix))
                        if gp_space == "normalized":
                            # dD/dx_norm = dD/dx * sd, sd = the critic's running input scale
                            gp_sd = jnp.sqrt(updates["run_stats"]["RunningMeanStd_0"]["var"] + 1e-8)
                            if gp_norm_mask is not None:
                                # the other dims keep the raw-unit penalty
                                gp_sd = jnp.where(gp_norm_mask, gp_sd, 1.0)
                            grad_x = grad_x * jax.lax.stop_gradient(gp_sd)
                        loss = loss + wgan_gp * jnp.mean((jnp.linalg.norm(grad_x, axis=-1) - 1.0) ** 2)
                    return loss, (disc_train_state, plcy_scores, exp_scores)

                if wgan_gp > 0:
                    rng, _rng1, _rng2, gp_rng = jax.random.split(rng, 4)
                else:
                    rng, _rng1, _rng2 = jax.random.split(rng, 3)
                    gp_rng = None
                if dwin_on:
                    # policy windows drawn among the real ones only
                    p_ok = win_ok.astype(jnp.float32)
                    idx = jax.random.choice(_rng1, flat_disc.shape[0], shape=(config.disc_minibatch_size,),
                                            replace=True, p=p_ok / jnp.sum(p_ok))
                    plcy_input = flat_disc[idx]
                    demo_input = _get_one_batch(exp_win, config.disc_minibatch_size, _rng2)
                elif style_on:
                    # every policy row gets a style drawn from its weights and a random expert row of that style
                    idx = jax.random.randint(_rng1, (config.disc_minibatch_size,), 0, flat_obs.shape[0])
                    styles = (jax.random.uniform(jax.random.fold_in(_rng1, 1), idx.shape) < flat_w[idx, 1]
                              ).astype(jnp.int32)
                    plcy_input = flat_obs[idx]
                    demo_input = expert_dataset.observations[_expert_rows(_rng2, styles)]
                else:
                    plcy_input = _get_one_batch(flat_obs, config.disc_minibatch_size, _rng1)
                    demo_input = _get_one_batch(expert_dataset.observations, config.disc_minibatch_size, _rng2)
                inputs = jnp.concatenate([plcy_input, demo_input], axis=0)

                grad_fn = jax.value_and_grad(_critic_loss, has_aux=True)
                (_, (disc_train_state, plcy_scores, exp_scores)), grads = grad_fn(
                    disc_train_state.params, disc_train_state, inputs, gp_rng, styles if style_on else None)
                disc_train_state = disc_train_state.apply_gradients(grads=grads)

                if wgan_gp <= 0:
                    # Lipschitz constraint via weight clipping
                    clipped = jax.tree.map(lambda p: jnp.clip(p, -config.wgan_clip, config.wgan_clip),
                                           disc_train_state.params)
                    disc_train_state = disc_train_state.replace(params=clipped)

                return (disc_train_state, rng), (jnp.mean(plcy_scores), jnp.mean(exp_scores))

            (disc_train_state, rng), (plcy_scores, exp_scores) = jax.lax.scan(
                _update_discriminator, (disc_train_state, rng), xs=None, length=config.n_disc_epochs)

            # UPDATE THE WINDOW CRITIC (wcrit_coef > 0 only): real policy windows of this batch against expert windows
            if wc_on:
                def _update_wcrit(carry, unused):
                    wc_ts, key = carry
                    key, k_p, k_e, k_gp = jax.random.split(key, 4)
                    p_idx = jax.random.choice(k_p, wc_win.shape[0], shape=(config.disc_minibatch_size,), replace=True,
                                              p=wc_okf / jnp.maximum(jnp.sum(wc_okf), 1.0))
                    plcy = wc_win[p_idx]
                    demo = _get_one_batch(wc_exp_win, config.disc_minibatch_size, k_e)
                    if mirror_perm is not None:
                        plcy = jnp.concatenate([plcy, _wc_mirror(plcy)], axis=0)
                        demo = jnp.concatenate([demo, _wc_mirror(demo)], axis=0)
                    n = plcy.shape[0]
                    inputs = jnp.concatenate([plcy, demo], axis=0)

                    def _wc_loss(params):
                        scores, updates = discriminator.apply({'params': params, 'run_stats': wc_ts.run_stats},
                                                              inputs, mutable=["run_stats"])
                        loss = jnp.mean(scores[:n]) - jnp.mean(scores[n:])
                        eps = jax.random.uniform(k_gp, (n, 1))
                        mix = eps * inputs[n:] + (1.0 - eps) * inputs[:n]

                        def _score(x):
                            s, _ = discriminator.apply({'params': params, 'run_stats': updates["run_stats"]},
                                                       x[None], mutable=["run_stats"])
                            return jnp.sum(s)
                        grad_x = jax.vmap(jax.grad(_score))(mix)
                        # dD/dx_norm = dD/dx * sd, sd = the critic's running input scale
                        sd = jnp.sqrt(updates["run_stats"]["RunningMeanStd_0"]["var"] + 1e-8)
                        grad_x = grad_x * jax.lax.stop_gradient(sd)
                        loss = loss + wc_gp * jnp.mean((jnp.linalg.norm(grad_x, axis=-1) - 1.0) ** 2)
                        return loss, (updates["run_stats"], jnp.mean(scores[:n]), jnp.mean(scores[n:]))

                    (_, (run_stats, p_sc, e_sc)), grads = jax.value_and_grad(_wc_loss, has_aux=True)(wc_ts.params)
                    wc_ts = wc_ts.apply_gradients(grads=grads).replace(run_stats=run_stats)
                    return (wc_ts, key), (p_sc, e_sc)

                (wc_train_state, _), (wc_p_sc, wc_e_sc) = jax.lax.scan(
                    _update_wcrit, (wc_train_state, jax.random.fold_in(rng, 7920)), xs=None,
                    length=config.n_disc_epochs)
                jax.debug.callback(_wc_log, train_state.step // (config.num_minibatches * config.update_epochs),
                                   wc_w, jnp.mean(wc_p_sc), jnp.mean(wc_e_sc), jnp.std(wc_rew), jnp.mean(wc_okf))

            # UPDATE POSTERIOR Q(c|s): maximize the variational lower bound on I(c; s)
            def _update_posterior(carry, unused):
                post_train_state, rng = carry

                def _posterior_loss(params, post_train_state, inputs, labels):
                    logits, updates = posterior.apply({'params': params,
                                                       'run_stats': post_train_state.run_stats},
                                                      inputs, mutable=["run_stats"])
                    log_probs = jax.nn.log_softmax(logits, axis=-1)
                    if style_on:
                        # labels = the style weights w; the accuracy counts the rows at the two style values
                        loss = -jnp.mean(jnp.sum(labels * log_probs, axis=-1))
                        end = (jnp.max(labels, axis=-1) == 1.0).astype(jnp.float32)
                        hit = jnp.argmax(logits, axis=-1) == jnp.argmax(labels, axis=-1)
                        return loss, (updates["run_stats"], jnp.sum(hit * end) / jnp.maximum(jnp.sum(end), 1.0))
                    loss = -jnp.mean(jnp.take_along_axis(log_probs, labels[:, None], axis=-1))
                    acc = jnp.mean(jnp.argmax(logits, axis=-1) == labels)
                    return loss, (updates["run_stats"], acc)

                rng, _rng = jax.random.split(rng)
                idx = jax.random.randint(_rng, (config.post_minibatch_size,), 0, flat_obs.shape[0])
                inputs = q_in[idx] if win_n > 1 else _post_in(flat_obs[idx])
                labels = flat_w[idx] if style_on else traj_codes.reshape(-1)[idx]
                if post_noise > 0:
                    rng, _rng_noise = jax.random.split(rng)
                    inputs = inputs + post_noise_sd * jax.random.normal(_rng_noise, inputs.shape, dtype=inputs.dtype)
                if mirror_perm is not None:
                    # every window also mirrored left/right, with the same code
                    mirrored = inputs.reshape((-1, win_n, feat_dim))[..., mirror_perm].reshape(inputs.shape)
                    inputs = jnp.concatenate([inputs, mirrored], axis=0)
                    labels = jnp.concatenate([labels, labels], axis=0)
                inputs = _q_net_in(inputs)

                grad_fn = jax.value_and_grad(_posterior_loss, has_aux=True)
                (loss, (run_stats, acc)), grads = grad_fn(post_train_state.params, post_train_state, inputs, labels)
                post_train_state = post_train_state.apply_gradients(grads=grads).replace(run_stats=run_stats)
                return (post_train_state, rng), (loss, acc)

            (post_train_state, rng), (post_loss, post_acc) = jax.lax.scan(
                _update_posterior, (post_train_state, rng), xs=None, length=config.n_post_epochs)

            counter = ((train_state.step + 1) // config.num_minibatches) // config.update_epochs

            logged_metrics = traj_batch.metrics
            metric = InfoGailSummaryMetrics(
                discriminator_output_policy=jnp.mean(plcy_scores),
                discriminator_output_expert=jnp.mean(exp_scores),
                posterior_loss=jnp.mean(post_loss),
                posterior_accuracy=jnp.mean(post_acc),
                mean_log_posterior=jnp.mean(log_q),
                **({"mean_speed_reward": jnp.mean(speed_rew), "mean_smoothed_speed": jnp.mean(spd_batch[0])}
                  if speed_on else {}),
                **({"mean_lift_reward": jnp.mean(lift_rew), "mean_lift_level": jnp.mean(lift_batch[0])}
                  if lift_on else {}),
                mean_episode_return=jnp.sum(jnp.where(logged_metrics.done, logged_metrics.returned_episode_returns, 0.0)) / jnp.sum(logged_metrics.done),
                mean_episode_length=jnp.sum(jnp.where(logged_metrics.done, logged_metrics.returned_episode_lengths, 0.0)) / jnp.sum(logged_metrics.done),
                max_timestep=jnp.max(logged_metrics.timestep * config.num_envs),
            )

            def _evaluation_step():
                # evaluation envs cycle through the latent codes
                eval_codes = jnp.arange(config.validation.num_envs) % n_codes   # with style_latent: indices of the styles

                def _eval_env(carry, unused):
                    train_state, env_state, last_obs, rng = carry
                    rng, _rng = jax.random.split(rng)
                    y, updates = train_state.apply_fn({'params': train_state.params,
                                                       'run_stats': train_state.run_stats},
                                                      cls._augment_obs(last_obs, eval_codes, n_codes, style_latent),
                                                      mutable=["run_stats"])
                    pi, _ = y
                    train_state = train_state.replace(run_stats=updates['run_stats'])
                    action = pi.sample(seed=_rng)

                    obsv, reward, absorbing, done, info, env_state = env.step(env_state, action)

                    logged_metrics = env_state.find(LogEnvState).metrics
                    transition = MetricHandlerTransition(env_state, logged_metrics)
                    return (train_state, env_state, obsv, rng), transition

                eval_rng = jax.random.fold_in(rng, 1)
                reset_rng = jax.random.split(eval_rng, config.validation.num_envs)
                obsv, env_state = env.reset(reset_rng)

                _, traj_batch_eval = jax.lax.scan(
                    _eval_env, (train_state, env_state, obsv, eval_rng), None, config.validation.num_steps
                )
                return mh(traj_batch_eval.env_state)

            if mh is None:
                validation_metrics = ValidationSummary()
            else:
                validation_metrics = jax.lax.cond(counter % config.validation_interval == 0, _evaluation_step,
                                                  mh.get_zero_container)

            if config.debug:
                def callback(metrics):
                    return_values = metrics.returned_episode_returns[metrics.done]
                    timesteps = metrics.timestep[metrics.done] * config.num_envs

                    for t in range(len(timesteps)):
                        print(f"global step={timesteps[t]}, episodic return={return_values[t]}")

                jax.debug.callback(callback, env_state.metrics)

            train_state_buffer = jax.lax.cond(counter % config.validation_interval == 0,
                                              lambda x, y: TrainStateBuffer.add(x, y),
                                              lambda x, y: x, train_state_buffer, train_state)

            runner_state = (train_state, disc_train_state, post_train_state, env_state, last_obs, codes,
                            pending_reset, train_state_buffer, rng, hist) + tuple(spd_carry)
            if wc_on:
                runner_state = runner_state + (wc_train_state,)
            return runner_state, (metric, validation_metrics)

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, disc_train_state, post_train_state, env_state, obsv, codes, pending_reset,
                        train_state_buffer, _rng, hist) + spd_carry + lift_carry + crit_carry + wc_carry
        runner_state, metrics = jax.lax.scan(_update_step, runner_state, None, config.num_updates)

        agent_state = cls._agent_state(train_state=runner_state[0], disc_train_state=runner_state[1],
                                       post_train_state=runner_state[2])

        return {"agent_state": agent_state,
                "training_metrics": metrics[0],
                "validation_metrics": metrics[1]}

    @classmethod
    def play_policy(cls, env,
                    agent_conf: InfoGAILAgentConf,
                    agent_state: InfoGAILAgentState,
                    n_envs: int, n_steps=None, render=True,
                    record=False, rng=None, deterministic=False,
                    use_mujoco=False, wrap_env=True,
                    train_state_seed=None, code=None, z=None):
        """
        Play the policy. If code is None, env i uses latent code i % n_codes, otherwise all envs use the given code.
        With style_latent a code is the index of a style; z (a number between the two values of style_latent) asks for a
        mix of the styles instead.
        """

        config = agent_conf.config.experiment
        n_codes = config.n_codes
        style_latent = cls._style_latent(config)

        if use_mujoco:
            assert n_envs == 1, "Only one mujoco env can be run at a time."
        if z is not None:
            assert code is None and style_latent is not None, "z needs an agent trained with style_latent, and no code"
            assert style_latent[0] <= z <= style_latent[1], f"z must be in {style_latent.tolist()}"
            code = float(z)   # _augment_obs takes a number as z, an integer as the index of a style
        elif code is not None:
            assert code == int(code) and 0 <= code < n_codes, f"code must be an integer in [0, {n_codes})."
            code = int(code)

        def sample_actions(ts, obs, codes, _rng):
            y, updates = agent_conf.network.apply({'params': ts.params,
                                                   'run_stats': ts.run_stats},
                                                  cls._augment_obs(obs, codes, n_codes, style_latent),
                                                  mutable=["run_stats"])
            ts = ts.replace(run_stats=updates['run_stats'])
            pi, _ = y
            a = pi.sample(seed=_rng)
            return a, ts

        train_state = agent_state.train_state

        if deterministic:
            train_state.params["log_std"] = np.ones_like(train_state.params["log_std"]) * -np.inf

        if config.n_seeds > 1:
            assert train_state_seed is not None, ("Loaded train state has multiple seeds. Please specify "
                                                  "train_state_seed for replay.")
            train_state = jax.tree.map(lambda x: x[train_state_seed], train_state)

        if not render and n_steps is None and not record:
            warnings.warn("No rendering, no record, no n_steps specified. This will run forever with no effect.")

        if wrap_env and not use_mujoco:
            env = cls._wrap_env(env, config)

        if rng is None:
            rng = jax.random.key(0)

        keys = jax.random.split(rng, n_envs + 1)
        rng, env_keys = keys[0], keys[1:]

        if use_mujoco:
            codes = jnp.asarray(0 if code is None else code)
        elif code is not None:
            codes = jnp.full((n_envs,), code)
        else:
            codes = jnp.arange(n_envs) % n_codes

        plcy_call = jax.jit(sample_actions)

        if use_mujoco:
            obs = env.reset()
            env_state = None
        else:
            obs, env_state = env.reset(env_keys)

        if n_steps is None:
            n_steps = np.iinfo(np.int32).max

        for i in range(n_steps):

            rng, _rng = jax.random.split(rng)
            action, train_state = plcy_call(train_state, obs, codes, _rng)
            action = jnp.atleast_2d(action)

            if use_mujoco:
                obs, reward, absorbing, done, info = env.step(action)
                env.render(record=True)
                if done:
                    obs = env.reset()
            else:
                obs, reward, absorbing, done, info, env_state = env.step(env_state, action)
                env.mjx_render(env_state, record=record)

        env.stop()

    @classmethod
    def play_policy_mujoco(cls, env,
                           agent_conf: InfoGAILAgentConf,
                           agent_state: InfoGAILAgentState,
                           n_steps=None, render=True,
                           record=False, rng=None, deterministic=False,
                           train_state_seed=None, code=None, z=None):

        cls.play_policy(env, agent_conf, agent_state, 1, n_steps, render, record, rng, deterministic,
                        True, False, train_state_seed, code, z)
