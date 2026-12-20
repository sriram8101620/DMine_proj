from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from .action import ApplyGate, Gate
from .env import EnvConfig, reset
from .model import ActorCritic
from .observation import flatten
from .state import State
from .transition import Transition, step

MASKED_LOGIT = -1.0e9


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Sampled:
    pair: jax.Array
    power: jax.Array
    log_prob: jax.Array
    value: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Rollout:
    obs: jax.Array
    masks: jax.Array
    pairs: jax.Array
    powers: jax.Array
    log_probs: jax.Array
    values: jax.Array
    rewards: jax.Array
    final: State


def masked_logits(model: ActorCritic, obs: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask, model.pair_logits(obs), MASKED_LOGIT)


def act(model: ActorCritic, obs: jax.Array, mask: jax.Array, key: jax.Array) -> Sampled:
    logits = masked_logits(model, obs, mask)
    pair = jax.random.categorical(key, logits).astype(jnp.int32)
    return Sampled(
        pair=pair,
        power=model.power(obs, pair),
        log_prob=jax.nn.log_softmax(logits)[pair],
        value=model.state_value(obs),
    )


def act_greedy(model: ActorCritic, obs: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    pair = jnp.argmax(masked_logits(model, obs, mask)).astype(jnp.int32)
    return pair, model.power(obs, pair)


def rollout(model: ActorCritic, config: EnvConfig, key: jax.Array) -> Rollout:
    def pulse(state: State, key: jax.Array):
        obs, mask = flatten(state), state.allowed_pairs()
        s = act(model, obs, mask, key)
        gate = Gate.new(s.pair, s.power)
        t = step(state, ApplyGate(gate), config.target)
        return t.next, (obs, mask, gate.pair, gate.p, s.log_prob, s.value, t.reward)

    final, records = jax.lax.scan(pulse, reset(config), jax.random.split(key, config.max_pulses))
    return Rollout(*records, final=final)


def greedy_episode(model: ActorCritic, config: EnvConfig) -> Transition:
    def pulse(state: State, _):
        pair, power = act_greedy(model, flatten(state), state.allowed_pairs())
        t = step(state, ApplyGate(Gate.new(pair, power)), config.target)
        return t.next, (t.reward, t.done)

    final, (rewards, dones) = jax.lax.scan(pulse, reset(config), length=config.max_pulses)
    return Transition(next=final, reward=rewards[-1], done=dones[-1])
