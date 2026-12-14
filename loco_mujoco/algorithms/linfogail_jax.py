import os
import warnings
from dataclasses import dataclass, fields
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
from loco_mujoco.algorithms.common.progress import report_progress
from loco_mujoco.core.wrappers import LogEnvState
from loco_mujoco.utils import MetricsHandler, ValidationSummary
from dataclasses import replace
from omegaconf import OmegaConf


@struct.dataclass
class LInfoGailSummaryMetrics(GailSummaryMetrics):
    posterior_loss: float = 0.0
    condition_mae: float = 0.0
    mean_log_posterior: float = 0.0
    mean_speed_reward: float = 0.0
    mean_smoothed_speed: float = 0.0


@dataclass(frozen=True)
class LInfoGAILAgentConf(GAILAgentConf):
    posterior: FullyConnectedNet = None
    post_tx: Any = None
    expert_conditions: Any = None
    condition_pool: Any = None
    condition_indices: Any = None
    condition_counts: Any = None

    def add_style_data(self, expert_dataset, expert_conditions):
        expert_conditions = np.asarray(expert_conditions, dtype=np.float32)
        pool, ids = np.unique(expert_conditions, axis=0, return_inverse=True)
        counts = np.bincount(ids)
        indices = np.zeros((len(pool), int(counts.max())), dtype=np.int32)
        cursors = np.zeros(len(pool), dtype=np.int32)
        for i, cond_id in enumerate(ids):
            slot = int(cursors[cond_id])
            indices[cond_id, slot] = i
            cursors[cond_id] += 1
        return replace(self, expert_dataset=expert_dataset,
                       expert_conditions=jnp.asarray(expert_conditions),
                       condition_pool=jnp.asarray(pool),
                       condition_indices=jnp.asarray(indices),
                       condition_counts=jnp.asarray(counts))

    def serialize(self):
        _all = super().serialize()
        _all["posterior"] = flax.serialization.to_state_dict(self.posterior)
        return _all

    @classmethod
    def from_dict(cls, d):
        config = OmegaConf.create(d["config"])
        tx, disc_tx = LInfoGAILJax._get_optimizer(config)
        post_tx = LInfoGAILJax._get_posterior_optimizer(config)
        return cls(config=config,
                   network=flax.serialization.from_state_dict(ActorCritic, d["network"]),
                   discriminator=flax.serialization.from_state_dict(FullyConnectedNet, d["discriminator"]),
                   tx=tx, disc_tx=disc_tx,
                   expert_dataset=None,
                   posterior=flax.serialization.from_state_dict(FullyConnectedNet, d["posterior"]),
                   post_tx=post_tx,
                   expert_conditions=None, condition_pool=None,
                   condition_indices=None, condition_counts=None)


@struct.dataclass
class LInfoGAILAgentState(GAILAgentState):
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


class LInfoGAILJax(GAILJax):
    """
    LInfoGAIL (Li et al., 2017): GAIL with a latent code c that is sampled per episode, fed to the policy, and
    made recoverable from the visited states via a learned posterior Q(c|s). Uses a WGAN critic
    (weight clipping, RMSprop) as the discriminator, as in the original implementation.

    Reward: (1 - p_env) * (disc_reward_scale * D(s) + reward_bias) + p_env * r_env + info_coef * log Q(c|s)

    """

    _agent_conf = LInfoGAILAgentConf
    _agent_state = LInfoGAILAgentState

    @classmethod
    def build_train_fn(cls, env, agent_conf, mh=None, checkpoint_every=None, checkpoint_dir=None):
        """checkpoint_every (environment steps) + checkpoint_dir: also save the agent and the training curve so far
        to checkpoint_dir/step_<N>M/ during training (single seed only)."""
        return lambda rng_key: cls._train_fn(rng_key, env, agent_conf, mh=mh, checkpoint_every=checkpoint_every,
                                             checkpoint_dir=checkpoint_dir)

    @classmethod
    def build_resume_train_fn(cls, env, agent_conf, mh=None, checkpoint_every=None, checkpoint_dir=None):
        return lambda rng_key, agent_state: cls._train_fn(rng_key, env, agent_conf, agent_state, mh=mh,
                                                          checkpoint_every=checkpoint_every,
                                                          checkpoint_dir=checkpoint_dir)

    @classmethod
    def init_agent_conf(cls, env, config):

        if hasattr(config.experiment, "len_obs_history"):
            assert config.experiment.len_obs_history == 1, "LInfoGAIL does not support len_obs_history > 1."

        agent_conf = super().init_agent_conf(env, config)

        # Append a continuous, normalized motion-attribute condition to actor/critic inputs.
        obs_dim = env.info.observation_space.shape[0]
        style_dim = config.experiment.style_dim
        code_ind = obs_dim + jnp.arange(style_dim)
        network = agent_conf.network.clone(
            actor_obs_ind=jnp.concatenate([agent_conf.network.actor_obs_ind, code_ind]),
            critic_obs_ind=jnp.concatenate([agent_conf.network.critic_obs_ind, code_ind]))

        posterior = FullyConnectedNet(activation=config.experiment.activation,
                                      hidden_layer_dims=agent_conf.network.hidden_layer_dims,
                                      output_dim=2 * style_dim, output_activation=None,
                                      use_running_mean_stand=True,
                                      squeeze_output=False)

        return replace(agent_conf, network=network, posterior=posterior,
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
    def _augment_obs(obs, conditions, style_dim):
        conditions = jnp.asarray(conditions, dtype=jnp.float32)
        if conditions.ndim == obs.ndim - 1:
            conditions = jnp.broadcast_to(conditions, obs.shape[:-1] + (style_dim,))
        return jnp.concatenate([obs, conditions], axis=-1)

    @classmethod
    def _critic_scores(cls, obs, discriminator, disc_train_state):
        scores, _ = discriminator.apply({'params': disc_train_state.params,
                                         'run_stats': disc_train_state.run_stats},
                                        obs, mutable=["run_stats"])
        return scores

    @classmethod
    def _log_posterior(cls, obs, conditions, posterior, post_train_state):
        params, _ = posterior.apply({'params': post_train_state.params,
                                     'run_stats': post_train_state.run_stats},
                                    obs, mutable=["run_stats"])
        style_dim = conditions.shape[-1]
        mean, log_std = jnp.split(params, 2, axis=-1)
        log_std = jnp.clip(log_std, -5.0, 2.0)
        z = (conditions - mean) / jnp.exp(log_std)
        log_prob = -0.5 * jnp.sum(z * z + 2.0 * log_std + jnp.log(2.0 * jnp.pi), axis=-1)
        attr_error = jnp.mean(jnp.square(mean - conditions), axis=-1)
        return log_prob, mean, attr_error

    @staticmethod
    def _temporal_windows(obs, dones, window, stride=1, center=False):
        """Build oldest-to-newest state windows, clearing history at episode boundaries."""
        n_envs, obs_dim = obs.shape[1], obs.shape[2]
        initial = jnp.zeros((n_envs, (window - 1) * stride + 1, obs_dim), dtype=obs.dtype)
        done_before = jnp.concatenate([jnp.zeros_like(dones[:1]), dones[:-1]], axis=0)

        def step(history, inputs):
            current, reset = inputs
            history = jnp.where(reset[:, None, None], jnp.zeros_like(history), history)
            history = jnp.concatenate([history[:, 1:, :], current[:, None, :]], axis=1)
            selected = history[:, ::stride, :]
            if center:
                selected = selected - jnp.mean(selected, axis=1, keepdims=True)
            return history, selected.reshape((n_envs, window * obs_dim))

        _, windows = jax.lax.scan(step, initial, (obs, done_before))
        return windows

    @classmethod
    def _train_fn(cls, rng, env,
                  agent_conf: LInfoGAILAgentConf,
                  agent_state: LInfoGAILAgentState = None,
                  mh: MetricsHandler = None,
                  checkpoint_every=None, checkpoint_dir=None):

        config, network, discriminator, posterior, tx, disc_tx, post_tx, expert_dataset = \
            (agent_conf.config.experiment, agent_conf.network, agent_conf.discriminator, agent_conf.posterior,
             agent_conf.tx, agent_conf.disc_tx, agent_conf.post_tx, agent_conf.expert_dataset)
        expert_conditions = agent_conf.expert_conditions
        condition_pool = agent_conf.condition_pool
        condition_indices = agent_conf.condition_indices
        condition_counts = agent_conf.condition_counts
        if expert_conditions is None:
            raise ValueError("LInfoGAIL requires expert_conditions aligned with expert_dataset.observations.")
        if condition_pool is None or condition_indices is None or condition_counts is None:
            raise ValueError("Attach expert style data with add_style_data before training.")

        obs_dim = env.info.observation_space.shape[0]
        style_dim = int(config.style_dim)
        post_obs_ind = getattr(config, "post_obs_ind", None)
        post_obs_ind = None if post_obs_ind is None else np.asarray(list(post_obs_ind), dtype=np.int32)
        if post_obs_ind is not None:
            assert post_obs_ind.size > 0 and post_obs_ind.min() >= 0 and post_obs_ind.max() < obs_dim
        post_feat_dim = obs_dim if post_obs_ind is None else len(post_obs_ind)
        posterior_window = int(getattr(config, "posterior_window", 1) or 1)
        post_window_stride = int(getattr(config, "post_window_stride", 1) or 1)
        assert posterior_window > 0 and post_window_stride > 0
        post_window_center = bool(getattr(config, "post_window_center", False))
        post_mirror_perm = getattr(config, "post_mirror_perm", None)
        post_mirror_perm = None if post_mirror_perm is None else np.asarray(list(post_mirror_perm), dtype=np.int32)
        if post_mirror_perm is not None:
            assert sorted(post_mirror_perm.tolist()) == list(range(post_feat_dim)), \
                "post_mirror_perm must permute the selected posterior features"

        ramp_start = getattr(config, "info_ramp_start", None)
        ramp_updates = max(float(getattr(config, "info_ramp_updates", 1) or 1), 1.0)

        def _info_weight(step):
            if ramp_start is None:
                return config.info_coef
            update = step // (config.num_minibatches * config.update_epochs)
            return config.info_coef * jnp.clip((update - int(ramp_start)) / ramp_updates, 0.0, 1.0)

        speed_coef = float(getattr(config, "speed_reward_coef", 0.0) or 0.0)
        speed_on = speed_coef > 0
        if speed_on:
            sp_quat = [int(i) for i in getattr(config, "speed_reward_quat_ind", [1, 2, 3, 4])]
            sp_vel = [int(i) for i in getattr(config, "speed_reward_vel_ind", [24, 25])]
            assert len(sp_quat) == 4 and len(sp_vel) == 2 and max(sp_quat + sp_vel) < obs_dim, \
                "speed reward observation indices do not fit the environment"

            def _yaw(obs, xp=jnp):
                qw, qx, qy, qz = (obs[..., i] for i in sp_quat)
                return xp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))

            def _forward_speed(obs, xp=jnp):
                yaw = _yaw(obs, xp)
                return obs[..., sp_vel[0]] * xp.cos(yaw) + obs[..., sp_vel[1]] * xp.sin(yaw)

            expert_obs_np = np.asarray(expert_dataset.observations, dtype=np.float64)
            speed_target = getattr(config, "speed_reward_target", None)
            speed_target = float(np.mean(_forward_speed(expert_obs_np, np))) if speed_target is None else float(speed_target)
            speed_sigma = float(getattr(config, "speed_reward_sigma", 0.2))
            speed_tau = float(getattr(config, "speed_reward_tau", 1.0))
            assert speed_sigma > 0 and speed_tau > 0, "speed reward sigma and tau must be positive"
            try:
                control_dt = float(env.dt)
            except Exception:
                control_dt = float(env.info.dt)
            speed_alpha = 1.0 - float(np.exp(-control_dt / speed_tau))

        expert_conditions = jnp.asarray(expert_conditions, dtype=jnp.float32)
        if expert_conditions.ndim != 2 or expert_conditions.shape != (expert_dataset.observations.shape[0], style_dim):
            raise ValueError("expert_conditions must have shape (n_expert_observations, style_dim).")

        # Periodic checkpoints from inside the training loop: the host keeps every update's metrics, and every
        # checkpoint_updates updates writes the agent plus the curve so far to checkpoint_dir/step_<N>M/.
        checkpoint_updates = None
        if checkpoint_every:
            assert checkpoint_dir is not None, "checkpoint_every needs checkpoint_dir"
            assert int(config.n_seeds) == 1, "checkpoint_every supports single-seed runs only (n_seeds: 1)"
            steps_per_update = config.num_steps * config.num_envs
            checkpoint_updates = max(1, int(round(float(checkpoint_every) / steps_per_update)))
            metric_history = []

            def _record_metrics(m):
                metric_history.append({f.name: np.asarray(getattr(m, f.name)) for f in fields(m)})

            def _save_checkpoint(update, ts, dts, pts):
                folder = os.path.join(checkpoint_dir, f"step_{round(int(update) * steps_per_update / 1e6):03d}M")
                os.makedirs(folder, exist_ok=True)
                cls.save_agent(folder, agent_conf, cls._agent_state(train_state=ts, disc_train_state=dts,
                                                                    post_train_state=pts))
                np.savez(os.path.join(folder, "training_metrics.npz"),
                         **{k: np.stack([h[k] for h in metric_history]) for k in metric_history[0]})

        def _sample_conditions(key, n):
            inds = jax.random.randint(key, (n,), 0, condition_pool.shape[0])
            return condition_pool[inds]

        if agent_state is None:
            rng, _rng1, _rng2, _rng3 = jax.random.split(rng, 4)
            network_params = network.init(_rng1, jnp.zeros(obs_dim + style_dim))
            discrim_params = discriminator.init(_rng2, jnp.zeros(obs_dim + style_dim))
            post_params = posterior.init(_rng3, jnp.zeros(post_feat_dim * posterior_window))
            train_state = TrainState.create(
                apply_fn=network.apply, params=network_params["params"],
                run_stats=network_params["run_stats"], tx=tx,
            )
            disc_train_state = TrainState.create(
                apply_fn=discriminator.apply, params=discrim_params["params"],
                run_stats=discrim_params["run_stats"], tx=disc_tx,
            )
            post_train_state = TrainState.create(
                apply_fn=posterior.apply, params=post_params["params"],
                run_stats=post_params["run_stats"], tx=post_tx,
            )
        else:
            # Keep the checkpoint's optimizer moments and update counters. Recreating
            # TrainState from parameters alone would silently turn resume into fine-tuning.
            train_state = agent_state.train_state
            disc_train_state = agent_state.disc_train_state
            post_train_state = agent_state.post_train_state

        env = cls._wrap_env(env, config)

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config.num_envs)
        obsv, env_state = env.reset(reset_rng)

        # Sample a labeled continuous condition for each episode and retain it through terminal bootstrapping.
        rng, _rng = jax.random.split(rng)
        conditions = _sample_conditions(_rng, config.num_envs)
        pending_reset = jnp.zeros(config.num_envs, dtype=bool)

        train_state_buffer = TrainStateBuffer.create(train_state, config.validation.num)

        def _update_step(runner_state, unused):

            def _env_step(runner_state, unused):
                (train_state, disc_train_state, post_train_state, env_state, last_obs, conditions, pending_reset,
                 train_state_buffer, rng) = runner_state

                rng, _rng = jax.random.split(rng)
                obs_aug = cls._augment_obs(last_obs, conditions, style_dim)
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
                new_conditions = _sample_conditions(_rng, config.num_envs)
                conditions = jnp.where(pending_reset[:, None], new_conditions, conditions)
                pending_reset = done.astype(bool)

                runner_state = (train_state, disc_train_state, post_train_state, env_state, obsv, conditions,
                                pending_reset, train_state_buffer, rng)
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config.num_steps
            )

            (train_state, disc_train_state, post_train_state, env_state, last_obs, conditions, pending_reset,
             train_state_buffer, rng) = runner_state
            y, _ = network.apply({'params': train_state.params,
                                  'run_stats': train_state.run_stats},
                                 cls._augment_obs(last_obs, conditions, style_dim), mutable=["run_stats"])
            pi, last_val = y

            # REWARDS: WGAN critic score + log posterior of the code that generated the visited state
            obs_raw = traj_batch.obs[..., :obs_dim]
            traj_conditions = traj_batch.obs[..., obs_dim:]
            post_obs = obs_raw if post_obs_ind is None else obs_raw[..., post_obs_ind]
            windows = cls._temporal_windows(post_obs, traj_batch.done, posterior_window,
                                           post_window_stride, post_window_center)
            flat_obs = obs_raw.reshape((-1, obs_dim))
            flat_windows = windows.reshape((-1, post_feat_dim * posterior_window))
            flat_conditions = traj_conditions.reshape((-1, style_dim))
            disc_inputs = jnp.concatenate([flat_obs, flat_conditions], axis=-1)
            scores = cls._critic_scores(disc_inputs, discriminator, disc_train_state).reshape(traj_batch.reward.shape)
            log_q, _, attr_error = cls._log_posterior(flat_windows, flat_conditions, posterior, post_train_state)
            log_q = log_q.reshape(traj_batch.reward.shape)
            attr_error = attr_error.reshape(traj_batch.reward.shape)
            disc_reward = config.disc_reward_scale * scores + config.reward_bias
            rewards = (config.proportion_env_reward * traj_batch.reward +
                       (1 - config.proportion_env_reward) * disc_reward +
                       _info_weight(train_state.step) * log_q - config.attribute_coef * attr_error)

            # Optional reward centering removes the batch-wide critic offset.
            if bool(getattr(config, "disc_reward_center", False)):
                centered_scores = scores - jnp.mean(scores)
                disc_reward = config.disc_reward_scale * centered_scores + config.reward_bias
                rewards = (config.proportion_env_reward * traj_batch.reward +
                           (1 - config.proportion_env_reward) * disc_reward +
                           _info_weight(train_state.step) * log_q - config.attribute_coef * attr_error)

            if speed_on:
                speed_obs = obs_raw
                initial_speed = _forward_speed(speed_obs[0])
                done_before = jnp.concatenate([jnp.zeros_like(traj_batch.done[:1]), traj_batch.done[:-1]], axis=0)

                def _smooth_speed(previous, inp):
                    current_obs, reset = inp
                    current = _forward_speed(current_obs)
                    smoothed = jnp.where(reset, current, (1.0 - speed_alpha) * previous + speed_alpha * current)
                    return smoothed, smoothed

                _, smoothed_speed = jax.lax.scan(_smooth_speed, initial_speed, (speed_obs, done_before))
                speed_reward = speed_coef * jnp.exp(-jnp.square((smoothed_speed - speed_target) / speed_sigma))
                rewards = rewards + speed_reward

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
                        y, _ = network.apply({'params': params, 'run_stats': train_state.run_stats},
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

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config.update_epochs)
            train_state = update_state[0]
            rng = update_state[-1]

            def _get_one_batch(data, batch_size, rng):
                idx = jax.random.randint(rng, shape=(batch_size,), minval=0, maxval=data.shape[0])
                return data[idx]

            # > 0: gradient penalty (WGAN-GP) with this weight instead of weight clipping
            wgan_gp = float(getattr(config, "wgan_gp", 0.0) or 0.0)
            gp_space = str(getattr(config, "wgan_gp_space", "raw") or "raw")
            assert gp_space in ("raw", "normalized"), "wgan_gp_space must be raw or normalized"
            gp_norm_ind = getattr(config, "wgan_gp_norm_ind", None)
            gp_norm_ind = None if gp_norm_ind is None else np.asarray(list(gp_norm_ind), dtype=np.int32)
            if gp_norm_ind is not None:
                assert gp_space == "normalized" and gp_norm_ind.size > 0
                assert gp_norm_ind.min() >= 0 and gp_norm_ind.max() < obs_dim

            # UPDATE WGAN CRITIC
            def _update_discriminator(carry, unused):
                disc_train_state, rng = carry

                def _critic_loss(params, disc_train_state, inputs, gp_rng):
                    scores, updates = discriminator.apply({'params': params,
                                                           'run_stats': disc_train_state.run_stats},
                                                          inputs, mutable=["run_stats"])
                    disc_train_state = disc_train_state.replace(run_stats=updates["run_stats"])
                    plcy_scores = scores[:config.disc_minibatch_size]
                    exp_scores = scores[config.disc_minibatch_size:]
                    loss = jnp.mean(plcy_scores) - jnp.mean(exp_scores)
                    if wgan_gp > 0:
                        # (|d D / d x| - 1)^2 at random mixes of a policy and an expert input
                        n = config.disc_minibatch_size
                        eps = jax.random.uniform(gp_rng, (n, 1))
                        mix_state = eps * demo_state + (1.0 - eps) * plcy_state

                        def _score(state, cond):
                            x = jnp.concatenate([state, cond], axis=-1)
                            s, _ = discriminator.apply({'params': params, 'run_stats': updates["run_stats"]},
                                                       x[None], mutable=["run_stats"])
                            return jnp.sum(s)
                        grad_x = jax.vmap(jax.grad(_score, argnums=0))(mix_state, plcy_cond)
                        if gp_space == "normalized":
                            sd = jnp.sqrt(updates["run_stats"]["RunningMeanStd_0"]["var"] + 1e-8)[:obs_dim]
                            if gp_norm_ind is not None:
                                mask = jnp.zeros((obs_dim,), dtype=bool).at[gp_norm_ind].set(True)
                                sd = jnp.where(mask, sd, 1.0)
                            grad_x = grad_x * jax.lax.stop_gradient(sd)
                        loss = loss + wgan_gp * jnp.mean((jnp.linalg.norm(grad_x, axis=-1) - 1.0) ** 2)
                    return loss, (disc_train_state, plcy_scores, exp_scores)

                if wgan_gp > 0:
                    rng, _rng1, _rng2, gp_rng = jax.random.split(rng, 4)
                else:
                    rng, _rng1, _rng2 = jax.random.split(rng, 3)
                    gp_rng = None
                n = config.disc_minibatch_size
                plcy_idx = jax.random.randint(_rng1, (n,), 0, flat_obs.shape[0])
                plcy_state, plcy_cond = flat_obs[plcy_idx], flat_conditions[plcy_idx]
                # Pair each policy condition with the nearest labeled expert condition.
                distances = jnp.sum((plcy_cond[:, None, :] - condition_pool[None, :, :]) ** 2, axis=-1)
                cond_ids = jnp.argmin(distances, axis=-1)
                slot_u = jax.random.uniform(_rng2, (n,))
                slots = jnp.floor(slot_u * condition_counts[cond_ids]).astype(jnp.int32)
                demo_idx = condition_indices[cond_ids, slots]
                demo_state, demo_cond = expert_dataset.observations[demo_idx], expert_conditions[demo_idx]
                inputs = jnp.concatenate([jnp.concatenate([plcy_state, plcy_cond], axis=-1),
                                          jnp.concatenate([demo_state, demo_cond], axis=-1)], axis=0)

                grad_fn = jax.value_and_grad(_critic_loss, has_aux=True)
                (_, (disc_train_state, plcy_scores, exp_scores)), grads = grad_fn(
                    disc_train_state.params, disc_train_state, inputs, gp_rng)
                disc_train_state = disc_train_state.apply_gradients(grads=grads)

                if wgan_gp <= 0:
                    # Lipschitz constraint via weight clipping
                    clipped = jax.tree.map(lambda p: jnp.clip(p, -config.wgan_clip, config.wgan_clip),
                                           disc_train_state.params)
                    disc_train_state = disc_train_state.replace(params=clipped)

                return (disc_train_state, rng), (jnp.mean(plcy_scores), jnp.mean(exp_scores))

            (disc_train_state, rng), (plcy_scores, exp_scores) = jax.lax.scan(
                _update_discriminator, (disc_train_state, rng), xs=None, length=config.n_disc_epochs)

            # UPDATE POSTERIOR Q(c|s): maximize the variational lower bound on I(c; s)
            def _update_posterior(carry, unused):
                post_train_state, rng = carry

                def _posterior_loss(params, post_train_state, inputs, labels):
                    outputs, updates = posterior.apply({'params': params,
                                                        'run_stats': post_train_state.run_stats},
                                                       inputs, mutable=["run_stats"])
                    mean, log_std = jnp.split(outputs, 2, axis=-1)
                    log_std = jnp.clip(log_std, -5.0, 2.0)
                    z = (labels - mean) / jnp.exp(log_std)
                    log_prob = -0.5 * jnp.sum(z * z + 2.0 * log_std + jnp.log(2.0 * jnp.pi), axis=-1)
                    loss = -jnp.mean(log_prob)
                    mae = jnp.mean(jnp.abs(mean - labels))
                    return loss, (updates["run_stats"], mae)

                rng, _rng = jax.random.split(rng)
                idx = jax.random.randint(_rng, (config.post_minibatch_size,), 0, flat_obs.shape[0])
                inputs, labels = flat_windows[idx], flat_conditions[idx]
                if post_mirror_perm is not None:
                    mirrored = inputs.reshape((-1, posterior_window, post_feat_dim))[..., post_mirror_perm]
                    inputs = jnp.concatenate([inputs, mirrored.reshape(inputs.shape)], axis=0)
                    labels = jnp.concatenate([labels, labels], axis=0)

                grad_fn = jax.value_and_grad(_posterior_loss, has_aux=True)
                (loss, (run_stats, acc)), grads = grad_fn(post_train_state.params, post_train_state, inputs, labels)
                post_train_state = post_train_state.apply_gradients(grads=grads).replace(run_stats=run_stats)
                return (post_train_state, rng), (loss, acc)

            (post_train_state, rng), (post_loss, post_acc) = jax.lax.scan(
                _update_posterior, (post_train_state, rng), xs=None, length=config.n_post_epochs)

            counter = ((train_state.step + 1) // config.num_minibatches) // config.update_epochs

            logged_metrics = traj_batch.metrics
            metric = LInfoGailSummaryMetrics(
                discriminator_output_policy=jnp.mean(plcy_scores),
                discriminator_output_expert=jnp.mean(exp_scores),
                posterior_loss=jnp.mean(post_loss),
                condition_mae=jnp.mean(post_acc),
                mean_log_posterior=jnp.mean(log_q),
                **({"mean_speed_reward": jnp.mean(speed_reward), "mean_smoothed_speed": jnp.mean(smoothed_speed)}
                   if speed_on else {}),
                mean_episode_return=jnp.sum(jnp.where(logged_metrics.done, logged_metrics.returned_episode_returns, 0.0)) / jnp.sum(logged_metrics.done),
                mean_episode_length=jnp.sum(jnp.where(logged_metrics.done, logged_metrics.returned_episode_lengths, 0.0)) / jnp.sum(logged_metrics.done),
                max_timestep=jnp.max(logged_metrics.timestep * config.num_envs),
            )
            if getattr(config, "progress_bar", False):
                report_progress(counter, config.num_updates, metric.mean_episode_length, metric.mean_episode_return)

            def _evaluation_step():
                # evaluation envs cycle through the latent conditions
                eval_idx = jnp.arange(config.validation.num_envs) % expert_conditions.shape[0]
                eval_conditions = expert_conditions[eval_idx]

                def _eval_env(carry, unused):
                    train_state, env_state, last_obs, rng = carry
                    rng, _rng = jax.random.split(rng)
                    y, updates = train_state.apply_fn({'params': train_state.params,
                                                       'run_stats': train_state.run_stats},
                                                      cls._augment_obs(last_obs, eval_conditions, style_dim),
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

            if checkpoint_updates is not None:
                # ordered: a checkpoint's curve contains every update up to and including it
                jax.debug.callback(_record_metrics, metric, ordered=True)
                jax.lax.cond(counter % checkpoint_updates == 0,
                             lambda: jax.debug.callback(_save_checkpoint, counter, train_state, disc_train_state,
                                                        post_train_state, ordered=True),
                             lambda: None)

            runner_state = (train_state, disc_train_state, post_train_state, env_state, last_obs, conditions,
                            pending_reset, train_state_buffer, rng)
            return runner_state, (metric, validation_metrics)

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, disc_train_state, post_train_state, env_state, obsv, conditions, pending_reset,
                        train_state_buffer, _rng)
        runner_state, metrics = jax.lax.scan(_update_step, runner_state, None, config.num_updates)

        agent_state = cls._agent_state(train_state=runner_state[0], disc_train_state=runner_state[1],
                                       post_train_state=runner_state[2])

        return {"agent_state": agent_state,
                "training_metrics": metrics[0],
                "validation_metrics": metrics[1]}

    @classmethod
    def play_policy(cls, env,
                    agent_conf: LInfoGAILAgentConf,
                    agent_state: LInfoGAILAgentState,
                    n_envs: int, n_steps=None, render=True,
                    record=False, rng=None, deterministic=False,
                    use_mujoco=False, wrap_env=True,
                    train_state_seed=None, condition=None):
        """
        Play the policy with a continuous, standardized attribute condition.
        """

        config = agent_conf.config.experiment
        style_dim = config.style_dim

        if use_mujoco:
            assert n_envs == 1, "Only one mujoco env can be run at a time."
        if condition is not None:
            condition = jnp.asarray(condition, dtype=jnp.float32)
            assert condition.shape == (style_dim,), f"condition must have shape ({style_dim},)."

        def sample_actions(ts, obs, conditions, _rng):
            y, updates = agent_conf.network.apply({'params': ts.params,
                                                   'run_stats': ts.run_stats},
                                                  cls._augment_obs(obs, conditions, style_dim), mutable=["run_stats"])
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
            # Vmapped training states have a leading seed axis on array leaves, but
            # scalar bookkeeping leaves (for example TrainState.step) are shared.
            train_state = jax.tree.map(
                lambda x: x[train_state_seed] if hasattr(x, "ndim") and x.ndim > 0 else x,
                train_state,
            )

        if not render and n_steps is None and not record:
            warnings.warn("No rendering, no record, no n_steps specified. This will run forever with no effect.")

        if wrap_env and not use_mujoco:
            env = cls._wrap_env(env, config)

        if rng is None:
            rng = jax.random.key(0)

        keys = jax.random.split(rng, n_envs + 1)
        rng, env_keys = keys[0], keys[1:]

        if use_mujoco:
            if condition is None:
                raise ValueError("Pass a continuous `condition` vector for LInfoGAIL evaluation.")
            conditions = condition
        elif condition is not None:
            conditions = jnp.broadcast_to(condition, (n_envs, style_dim))
        else:
            raise ValueError("Pass a continuous `condition` vector for LInfoGAIL evaluation.")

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
            action, train_state = plcy_call(train_state, obs, conditions, _rng)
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
                           agent_conf: LInfoGAILAgentConf,
                           agent_state: LInfoGAILAgentState,
                           n_steps=None, render=True,
                           record=False, rng=None, deterministic=False,
                           train_state_seed=None, condition=None):

        cls.play_policy(env, agent_conf, agent_state, 1, n_steps, render, record, rng, deterministic,
                        True, False, train_state_seed, condition)
