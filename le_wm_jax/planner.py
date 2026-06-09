# JAX planners that score action candidates.
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from le_wm_jax.ops import Array


@dataclass(frozen=True)
class PlannerConfig:
    horizon: int = 5
    action_block: int = 5
    num_samples: int = 300
    topk: int = 30
    n_steps: int = 30
    var_scale: float = 1.0
    seed: int = 42


@dataclass(frozen=True)
class PlanResult:
    best_sequence: Array
    best_cost: Array
    costs: Array
    mean_history: Array
    std_history: Array
    elite_cost_history: Array


def _validate_config(config: PlannerConfig, history_size: int) -> int:
    if config.horizon < history_size:
        raise ValueError(
            f"Planner horizon ({config.horizon}) must be >= history size ({history_size})."
        )
    if config.num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if not 0 < config.topk <= config.num_samples:
        raise ValueError("topk must be between 1 and num_samples.")
    if config.n_steps <= 0:
        raise ValueError("n_steps must be positive.")
    return config.horizon - history_size


def _history_prefix(info: dict[str, Array], *, num_samples: int, action_dim: int) -> Array:
    pixels = info["pixels"]
    history_size = pixels.shape[2]
    batch = pixels.shape[0]
    if "action" not in info:
        return jnp.zeros((batch, num_samples, history_size, action_dim), dtype=jnp.float32)

    action = jnp.asarray(info["action"], dtype=jnp.float32)
    if action.shape[0] != batch:
        raise ValueError("info['action'] batch dimension must match info['pixels'].")
    if action.shape[2] < history_size:
        raise ValueError("info['action'] must contain at least one action block per history frame.")
    if action.shape[-1] != action_dim:
        raise ValueError(
            f"info['action'] action dim ({action.shape[-1]}) does not match {action_dim}."
        )

    action = action[:, :, :history_size]
    if action.shape[1] == num_samples:
        return action
    if action.shape[1] != 1:
        raise ValueError("info['action'] sample dimension must be 1 or num_samples.")
    return jnp.broadcast_to(action, (batch, num_samples, history_size, action_dim))


def _join_candidates(prefix: Array, future: Array) -> Array:
    if future.shape[2] == 0:
        return prefix
    return jnp.concatenate([prefix, future], axis=2)


def _select_best(candidates: Array, costs: Array) -> tuple[Array, Array]:
    best_idx = jnp.argmin(costs, axis=1)
    gather_idx = best_idx[:, None, None, None]
    gather_idx = jnp.broadcast_to(gather_idx, (candidates.shape[0], 1) + candidates.shape[2:])
    best_sequence = jnp.take_along_axis(candidates, gather_idx, axis=1)[:, 0]
    best_cost = jnp.take_along_axis(costs, best_idx[:, None], axis=1)[:, 0]
    return best_sequence, best_cost


def random_shooting_plan(
    model,
    info: dict[str, Array],
    config: PlannerConfig,
    *,
    action_dim: int,
) -> PlanResult:
    """Sample once from a zero-mean Gaussian future action distribution."""
    future_steps = _validate_config(config, info["pixels"].shape[2])
    batch = info["pixels"].shape[0]
    prefix = _history_prefix(info, num_samples=config.num_samples, action_dim=action_dim)
    key = jax.random.PRNGKey(config.seed)
    future = jax.random.normal(
        key,
        (batch, config.num_samples, future_steps, action_dim),
        dtype=jnp.float32,
    )
    future = future * jnp.asarray(config.var_scale, dtype=jnp.float32)
    candidates = _join_candidates(prefix, future)
    costs = model.get_cost(info, candidates)
    best_sequence, best_cost = _select_best(candidates, costs)
    mean = jnp.zeros((batch, future_steps, action_dim), dtype=jnp.float32)
    std = jnp.full_like(mean, config.var_scale)
    return PlanResult(
        best_sequence=best_sequence,
        best_cost=best_cost,
        costs=costs,
        mean_history=mean[None],
        std_history=std[None],
        elite_cost_history=jnp.min(costs, axis=1, keepdims=True),
    )


def cem_plan(
    model,
    info: dict[str, Array],
    config: PlannerConfig,
    *,
    action_dim: int,
) -> PlanResult:
    """Run CEM over future action blocks while keeping observed history fixed."""
    future_steps = _validate_config(config, info["pixels"].shape[2])
    batch = info["pixels"].shape[0]
    prefix = _history_prefix(info, num_samples=config.num_samples, action_dim=action_dim)
    mean = jnp.zeros((batch, future_steps, action_dim), dtype=jnp.float32)
    std = jnp.full_like(mean, config.var_scale)
    key = jax.random.PRNGKey(config.seed)

    mean_history = []
    std_history = []
    elite_cost_history = []
    final_candidates = None
    final_costs = None

    for _ in range(config.n_steps):
        key, sample_key = jax.random.split(key)
        noise = jax.random.normal(
            sample_key,
            (batch, config.num_samples, future_steps, action_dim),
            dtype=jnp.float32,
        )
        future = mean[:, None] + std[:, None] * noise
        candidates = _join_candidates(prefix, future)
        costs = model.get_cost(info, candidates)

        elite_idx = jnp.argsort(costs, axis=1)[:, : config.topk]
        gather_idx = elite_idx[:, :, None, None]
        gather_idx = jnp.broadcast_to(gather_idx, (batch, config.topk, future_steps, action_dim))
        elite_future = jnp.take_along_axis(future, gather_idx, axis=1)
        elite_costs = jnp.take_along_axis(costs, elite_idx, axis=1)

        mean = jnp.mean(elite_future, axis=1)
        std = jnp.std(elite_future, axis=1) + jnp.asarray(1e-6, dtype=jnp.float32)
        mean_history.append(mean)
        std_history.append(std)
        elite_cost_history.append(jnp.mean(elite_costs, axis=1))
        final_candidates = candidates
        final_costs = costs

    if final_candidates is None or final_costs is None:
        raise RuntimeError("CEM did not run any iterations.")
    best_sequence, best_cost = _select_best(final_candidates, final_costs)
    return PlanResult(
        best_sequence=best_sequence,
        best_cost=best_cost,
        costs=final_costs,
        mean_history=jnp.stack(mean_history),
        std_history=jnp.stack(std_history),
        elite_cost_history=jnp.stack(elite_cost_history),
    )
