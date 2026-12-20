from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import optax

from .env import EnvConfig
from .loss import HpoConfig, first_loss, ppo_loss
from .model import ActorCritic
from .rollout import Rollout


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainState:
    model: ActorCritic
    opt_discrete: optax.OptState
    opt_continuous: optax.OptState
    opt_value: optax.OptState

    @classmethod
    def new(cls, model: ActorCritic, cfg: HpoConfig) -> TrainState:
        init = optimizer(cfg).init
        return cls(model, init(model.discrete), init(model.continuous), init(model.value))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class UpdateStats:
    policy_loss: jax.Array
    value_loss: jax.Array
    entropy: jax.Array
    clip_frac: jax.Array
    approx_kl: jax.Array
    n_epochs: jax.Array


def optimizer(cfg: HpoConfig) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.learning_rate, eps=cfg.adam_eps)
    )


def descend(train: TrainState, grads: ActorCritic, networks: tuple[str, ...], cfg: HpoConfig) -> TrainState:
    nets, opts = {}, {}
    for name in networks:
        net = getattr(train.model, name)
        updates, opts[f"opt_{name}"] = optimizer(cfg).update(getattr(grads, name), getattr(train, f"opt_{name}"), net)
        nets[name] = optax.apply_updates(net, updates)
    return dataclasses.replace(train, model=dataclasses.replace(train.model, **nets), **opts)


@functools.partial(jax.jit, static_argnames="cfg")
def update(
    train: TrainState, env: EnvConfig, cfg: HpoConfig, entropy_coeff: jax.Array, key: jax.Array
) -> tuple[TrainState, Rollout, UpdateStats]:
    n_pulses = cfg.n_circuits * env.max_pulses
    if n_pulses % cfg.n_minibatches != 0:
        raise ValueError(f"{n_pulses} pulses do not split into {cfg.n_minibatches} equal minibatches")
    k_play, k_shuffle = jax.random.split(key)

    keys = jax.random.split(k_play, cfg.n_circuits)
    grads, (played, batch, totals) = jax.grad(first_loss, has_aux=True)(train.model, env, cfg, entropy_coeff, keys)
    train = descend(train, grads, ("discrete", "continuous", "value"), cfg)

    orders = jax.vmap(lambda k: jax.random.permutation(k, n_pulses))(jax.random.split(k_shuffle, cfg.n_epochs - 1))
    minibatches = orders.reshape((cfg.n_epochs - 1) * cfg.n_minibatches, n_pulses // cfg.n_minibatches)

    def minibatch(carry):
        train, n, _, totals = carry
        rows = jax.tree_util.tree_map(lambda x: x[minibatches[n]], batch)
        grads, stats = jax.grad(ppo_loss, has_aux=True)(train.model, rows, cfg, entropy_coeff)
        train = descend(train, grads, ("discrete", "value"), cfg)
        return train, n + 1, stats["approx_kl"], jax.tree_util.tree_map(jnp.add, totals, stats)

    def keep_going(carry):
        _, n, kl, _ = carry
        return (n < len(minibatches)) & (kl <= cfg.target_kl)

    start = (train, jnp.int32(0), totals["approx_kl"], totals)
    train, n, kl, totals = jax.lax.while_loop(keep_going, minibatch, start)
    means = {name: totals[name] / (1 + n) for name in ("policy_loss", "value_loss", "entropy", "clip_frac")}
    return train, played, UpdateStats(**means, approx_kl=kl, n_epochs=1 + n / cfg.n_minibatches)
