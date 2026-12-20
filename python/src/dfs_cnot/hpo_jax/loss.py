from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from .env import EnvConfig
from .gae import compute_gae
from .model import ActorCritic
from .rollout import Rollout, masked_logits, rollout


@dataclasses.dataclass(frozen=True)
class HpoConfig:
    n_circuits: int = 256
    n_epochs: int = 5
    n_minibatches: int = 4
    gamma: float = 1.0
    gae_lambda: float = 0.96
    clip_eps: float = 0.15
    target_kl: float = 0.015
    learning_rate: float = 1e-3
    adam_eps: float = 1e-5
    max_grad_norm: float = 5.0
    value_coeff: float = 0.15
    pathwise_coeff: float = 5.0
    reward_scaling_pathwise: bool = True
    reward_scaling: bool = True
    normalize_advantages: bool = True
    cross_term: bool = True


def scale_rewards(rewards: jax.Array) -> jax.Array:
    std = jax.lax.stop_gradient(rewards.std(ddof=1))
    return rewards / jnp.where(std > 0, std + 1e-8, 1.0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Batch:
    obs: jax.Array
    masks: jax.Array
    pairs: jax.Array
    old_log_probs: jax.Array
    advantages: jax.Array
    returns: jax.Array

    @classmethod
    def new(cls, played: Rollout, cfg: HpoConfig) -> Batch:
        rewards, values, log_probs = jax.lax.stop_gradient((played.rewards, played.values, played.log_probs))
        if cfg.reward_scaling:
            rewards = scale_rewards(rewards)
        advantages, returns = jax.vmap(compute_gae, in_axes=(0, 0, None, None))(
            rewards, values, cfg.gamma, cfg.gae_lambda
        )
        batch = cls(played.obs, played.masks, played.pairs, log_probs, advantages, returns)
        return jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), batch)


def evaluate(model: ActorCritic, batch: Batch) -> tuple[jax.Array, jax.Array]:
    log_probs = jax.nn.log_softmax(jax.vmap(masked_logits, in_axes=(None, 0, 0))(model, batch.obs, batch.masks))
    chosen = jnp.take_along_axis(log_probs, batch.pairs[:, None], axis=1)[:, 0]
    return chosen, -(jnp.exp(log_probs) * log_probs).sum(axis=1)


def ppo_loss(
    model: ActorCritic, batch: Batch, cfg: HpoConfig, entropy_coeff: jax.Array
) -> tuple[jax.Array, dict[str, jax.Array]]:
    log_probs, entropies = evaluate(model, batch)
    adv = batch.advantages
    if cfg.normalize_advantages:
        adv = (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)
    log_ratio = jnp.clip(log_probs - batch.old_log_probs, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    clipped = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
    policy, entropy = -jnp.minimum(ratio * adv, clipped * adv).mean(), entropies.mean()

    values = jax.vmap(model.state_value)(jax.lax.stop_gradient(batch.obs))
    value = ((values - batch.returns) ** 2).mean()

    stats = dict(
        policy_loss=policy,
        value_loss=value,
        entropy=entropy,
        clip_frac=(jnp.abs(ratio - 1.0) > cfg.clip_eps).mean(),
        approx_kl=(ratio - 1.0 - log_ratio).mean(),
    )
    return policy - entropy_coeff * entropy + cfg.value_coeff * 0.5 * value, stats


def first_loss(
    model: ActorCritic, env: EnvConfig, cfg: HpoConfig, entropy_coeff: jax.Array, keys: jax.Array
) -> tuple[jax.Array, tuple[Rollout, Batch, dict[str, jax.Array]]]:
    played = jax.vmap(rollout, in_axes=(None, None, 0))(model, env, keys)
    batch = Batch.new(played, cfg)
    if not cfg.cross_term:
        batch = jax.lax.stop_gradient(batch)
    loss, stats = ppo_loss(model, batch, cfg, entropy_coeff)
    rewards = scale_rewards(played.rewards) if cfg.reward_scaling_pathwise else played.rewards
    return loss - cfg.pathwise_coeff * rewards.mean(), (played, batch, stats)
