from dataclasses import replace
from typing import Sequence

import distrax
import jax
import jax.numpy as jnp
import flax.linen as nn

from loco_mujoco.algorithms.common.networks import FullyConnectedNet, RunningMeanStd
from loco_mujoco.algorithms.clip_supervision_jax import CLIPSupervisionJax


def _encode_input(x, obs_dim, encoder_dim):
    """[obs, 512-d CLIP] -> [standardized obs, standardized learned encoding of the CLIP vector].

    The observation normalizer is created first, so it is RunningMeanStd_0 (the WGAN-GP code reads its variance).
    """
    obs = RunningMeanStd()(x[..., :obs_dim])
    code = RunningMeanStd()(nn.Dense(encoder_dim, name="text_encoder")(x[..., obs_dim:]))
    return jnp.concatenate([jnp.atleast_2d(obs), jnp.atleast_2d(code)], axis=-1)


class EncodedActorCritic(nn.Module):
    """ActorCritic whose CLIP condition passes through a learned Dense(512 -> encoder_dim) first."""
    action_dim: int
    obs_dim: int
    encoder_dim: int
    activation: str = "tanh"
    init_std: float = 1.0
    learnable_std: bool = True
    hidden_layer_dims: Sequence[int] = (1024, 512)

    @nn.compact
    def __call__(self, x):
        squeeze = x.ndim == 1
        x = _encode_input(x, self.obs_dim, self.encoder_dim)
        if squeeze:
            x = x[0]
        actor_mean = FullyConnectedNet(self.hidden_layer_dims, self.action_dim, self.activation,
                                       None, False, False)(x)
        log_std = self.param("log_std", nn.initializers.constant(jnp.log(self.init_std)), (self.action_dim,))
        if not self.learnable_std:
            log_std = jax.lax.stop_gradient(log_std)
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(log_std))
        value = FullyConnectedNet(self.hidden_layer_dims, 1, self.activation, None, False, False)(x)
        return pi, jnp.squeeze(value, axis=-1)


class EncodedCritic(nn.Module):
    """WGAN critic D(s, e) with its own learned Dense(512 -> encoder_dim) for the CLIP condition."""
    obs_dim: int
    encoder_dim: int
    hidden_layer_dims: Sequence[int]
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        x = _encode_input(x, self.obs_dim, self.encoder_dim)
        return jnp.squeeze(FullyConnectedNet(self.hidden_layer_dims, 1, self.activation, None, False, True)(x))


class CLIPEncoderSupervisionJax(CLIPSupervisionJax):
    """
    CLIPSupervisionJax with a learned text encoder: the 512-d CLIP caption embedding is compressed to
    `encoder_dim` (default 16) by a learned linear layer before it reaches the policy, value function and critic.

        policy / value   [obs, CLIP e] -> [norm(obs), norm(W_pi e)] -> MLP      W_pi trained by the PPO loss
        critic           [obs, CLIP e] -> [norm(obs), norm(W_D e)]  -> MLP      W_D trained by the critic loss

    Everything else (conditions, rewards, training loop) is CLIPSupervisionJax.
    """

    @classmethod
    def init_agent_conf(cls, env, config):
        assert getattr(config.experiment, "actor_obs_group", None) is None and \
            getattr(config.experiment, "critic_obs_group", None) is None, "observation groups are not supported"
        agent_conf = super().init_agent_conf(env, config)
        obs_dim = env.info.observation_space.shape[0]
        encoder_dim = int(config.experiment.encoder_dim)
        hidden = tuple(agent_conf.network.hidden_layer_dims)
        network = EncodedActorCritic(
            action_dim=agent_conf.network.action_dim, obs_dim=obs_dim, encoder_dim=encoder_dim,
            activation=config.experiment.activation, init_std=config.experiment.init_std,
            learnable_std=config.experiment.learnable_std, hidden_layer_dims=hidden)
        discriminator = EncodedCritic(obs_dim=obs_dim, encoder_dim=encoder_dim, hidden_layer_dims=hidden,
                                      activation=config.experiment.activation)
        return replace(agent_conf, network=network, discriminator=discriminator)
