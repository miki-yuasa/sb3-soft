"""Gradient update and rollout sampling kernels for SD-SAC."""

from __future__ import annotations

from typing import TYPE_CHECKING

from stable_baselines3.common.distributions import (
    CategoricalDistribution,
    MultiCategoricalDistribution,
)
from stable_baselines3.common.type_aliases import PyTorchObs
from stable_baselines3.common.utils import polyak_update
import torch as th

from sb3_soft.sdsac.networks import DiscreteActor
from sb3_soft.sdsac.storage import SDSACReplayBufferSamples

if TYPE_CHECKING:
    from sb3_soft.sdsac.sdsac import SDSAC


def is_stateless_extractor(extractor: th.nn.Module) -> bool:
    """Returns True when a features extractor has no parameters or buffers."""
    return (
        next(extractor.parameters(), None) is None
        and next(extractor.buffers(), None) is None
    )


def sample_discrete_actions(
    actor: DiscreteActor, obs_tensor: PyTorchObs
) -> tuple[th.Tensor, th.Tensor]:
    """Samples discrete actions and computes policy entropy in one pass."""
    probs, log_probs = actor.get_action_probs(obs_tensor)
    entropy = -(probs * log_probs).sum(dim=-1)
    action_dist = actor.action_dist
    if isinstance(action_dist, CategoricalDistribution):
        actions_t = th.distributions.Categorical(logits=log_probs).sample()
    elif isinstance(action_dist, MultiCategoricalDistribution):
        splits = th.split(log_probs, list(action_dist.action_dims), dim=1)
        actions_t = th.stack(
            [
                th.distributions.Categorical(logits=lp).sample()
                for lp in splits
            ],
            dim=1,
        )
    else:
        raise TypeError("Invalid action distribution.")
    return actions_t, entropy


def compute_action_gather_index(
    actions_long: th.Tensor, action_offsets: th.Tensor | None
) -> th.Tensor:
    """Converts action indices to offset-adjusted gather indices."""
    if action_offsets is not None:
        return actions_long + action_offsets.to(device=actions_long.device)
    return actions_long


class TrainMetrics:
    """On-device scalar accumulator for one SD-SAC train() call.

    Attributes:
        has_ent_coef_loss: Whether temperature alpha was updated.
    """

    def __init__(self, device: th.device) -> None:
        self.ent_coef_loss_sum = th.zeros((), device=device)
        self.ent_coef_sum = th.zeros((), device=device)
        self.actor_loss_sum = th.zeros((), device=device)
        self.critic_loss_sum = th.zeros((), device=device)
        self.ent_penalty_sum = th.zeros((), device=device)
        self.q_mean_sum = th.zeros((), device=device)
        self.q_qf0_sum = th.zeros((), device=device)
        self.q_qf1_sum = th.zeros((), device=device)
        self.policy_entropy_sum = th.zeros((), device=device)
        self.q_disagreement_sum = th.zeros((), device=device)
        self.has_ent_coef_loss = False

    def to_means(self, gradient_steps: int) -> list[float]:
        """Transfers all accumulated sums to CPU in a single batched sync."""
        inv_steps = 1.0 / max(gradient_steps, 1)
        stacked = th.stack(
            [
                self.ent_coef_sum,
                self.actor_loss_sum,
                self.critic_loss_sum,
                self.ent_penalty_sum,
                self.q_mean_sum,
                self.q_qf0_sum,
                self.q_qf1_sum,
                self.ent_coef_loss_sum,
                self.policy_entropy_sum,
                self.q_disagreement_sum,
            ]
        )
        return stacked.mul_(inv_steps).cpu().tolist()


def _extract_features_pair(
    algo: SDSAC, replay_data: SDSACReplayBufferSamples
) -> tuple[th.Tensor | None, th.Tensor | None]:
    """Extracts obs and next_obs features once when extractors are stateless."""
    if not algo._stateless_features:
        return None, None
    with th.no_grad():
        obs_f = algo.actor.extract_features(
            replay_data.observations, algo.actor.features_extractor
        )
        next_f = algo.actor.extract_features(
            replay_data.next_observations, algo.actor.features_extractor
        )
    return obs_f, next_f


def _update_ent_coef(
    algo: SDSAC, entropy: th.Tensor, metrics: TrainMetrics
) -> th.Tensor:
    """Updates learnable temperature alpha when automatic tuning is enabled."""
    if algo.ent_coef_optimizer is None or algo.log_ent_coef is None:
        ent_coef = algo.ent_coef_tensor
        metrics.ent_coef_sum += ent_coef.detach().squeeze()
        return ent_coef
    ent_coef = th.exp(algo.log_ent_coef.detach())
    if not isinstance(algo.target_entropy, float):
        raise TypeError("target_entropy must be resolved to float.")
    ent_coef_loss = (
        algo.log_ent_coef * (entropy.detach() - algo.target_entropy)
    ).mean()
    metrics.ent_coef_loss_sum += ent_coef_loss.detach()
    metrics.has_ent_coef_loss = True
    algo.ent_coef_optimizer.zero_grad(set_to_none=True)
    ent_coef_loss.backward()
    algo.ent_coef_optimizer.step()
    metrics.ent_coef_sum += ent_coef.detach().squeeze()
    return ent_coef


def _compute_td_and_target_q(
    algo: SDSAC,
    replay_data: SDSACReplayBufferSamples,
    obs_features: th.Tensor | None,
    next_obs_features: th.Tensor | None,
    ent_coef: th.Tensor,
) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
    """Computes double-average TD targets and current-state target Q-values."""
    discounts = (
        replay_data.discounts
        if replay_data.discounts is not None
        else algo.gamma
    )
    with th.no_grad():
        if next_obs_features is not None:
            next_probs, next_log_probs = (
                algo.actor.get_action_probs_from_features(next_obs_features)
            )
            next_q = th.stack(
                algo.critic_target.forward_from_features(next_obs_features),
                dim=0,
            )
        else:
            next_probs, next_log_probs = algo.actor.get_action_probs(
                replay_data.next_observations
            )
            next_q = th.stack(
                algo.critic_target(replay_data.next_observations), dim=0
            )
        next_q_avg = next_q.mean(dim=0)
        next_v = (
            next_probs * (next_q_avg - ent_coef * next_log_probs)
        ).sum(dim=1, keepdim=True)
        target_q = (
            replay_data.rewards + (1 - replay_data.dones) * discounts * next_v
        )
        target_q = th.nan_to_num(target_q, nan=0.0, posinf=1e6, neginf=-1e6)
        if obs_features is not None:
            target_q_all = algo.critic_target.forward_from_features(
                obs_features
            )
        else:
            target_q_all = algo.critic_target(replay_data.observations)
    return target_q, target_q_all


def run_gradient_step(
    algo: SDSAC,
    batch_size: int,
    gradient_step: int,
    is_multi_discrete: bool,
    metrics: TrainMetrics,
) -> None:
    """Executes one SD-SAC gradient step and accumulates GPU logging metrics."""
    if algo.replay_buffer is None:
        raise RuntimeError("Replay buffer is not initialized.")
    replay_data = algo.replay_buffer.sample(
        batch_size, env=algo._vec_normalize_env
    )
    if not isinstance(replay_data, SDSACReplayBufferSamples):
        raise TypeError("Expected SDSACReplayBufferSamples from replay buffer.")

    obs_f, next_obs_f = _extract_features_pair(algo, replay_data)
    if obs_f is not None:
        probs, log_probs = algo.actor.get_action_probs_from_features(obs_f)
    else:
        probs, log_probs = algo.actor.get_action_probs(replay_data.observations)
    entropy = -(probs * log_probs).sum(dim=1, keepdim=True)
    entropy = th.nan_to_num(entropy, nan=0.0, posinf=1e6, neginf=0.0)
    metrics.policy_entropy_sum += entropy.detach().mean()
    ent_coef = _update_ent_coef(algo, entropy, metrics)

    # Critic update with Q-clip (Zhou et al. 2024, Algorithm 1 line 10).
    target_q, target_q_all = _compute_td_and_target_q(
        algo, replay_data, obs_f, next_obs_f, ent_coef
    )
    current_q_all = (
        algo.critic.forward_from_features(obs_f)
        if obs_f is not None
        else algo.critic(replay_data.observations)
    )
    current_q_stacked = th.stack(current_q_all, dim=0)
    target_q_stacked = th.stack(target_q_all, dim=0)
    gather_idx = compute_action_gather_index(
        replay_data.actions.long(), algo._action_offsets
    )
    expanded_idx = gather_idx.unsqueeze(0).expand(
        current_q_stacked.shape[0], -1, -1
    )
    q_local = th.gather(current_q_stacked, dim=2, index=expanded_idx)
    q_target = th.gather(target_q_stacked, dim=2, index=expanded_idx)
    if is_multi_discrete:
        q_local = q_local.sum(dim=2, keepdim=True)
        q_target = q_target.sum(dim=2, keepdim=True)
    q_local = th.nan_to_num(q_local, nan=0.0, posinf=1e6, neginf=-1e6)
    q_target = th.nan_to_num(q_target, nan=0.0, posinf=1e6, neginf=-1e6)

    target_u = target_q.unsqueeze(0)
    loss_plain = (q_local - target_u).pow(2)
    q_clipped = q_target + th.clamp(
        q_local - q_target, -algo.clip_range, algo.clip_range
    )
    loss_clipped = (q_clipped - target_u).pow(2)
    critic_loss = th.max(loss_plain, loss_clipped).mean(dim=(1, 2)).sum()

    q_all_detached = th.nan_to_num(
        current_q_stacked.detach(), nan=0.0, posinf=1e6, neginf=-1e6
    )
    q_taken = q_local.detach().mean(dim=(1, 2))
    metrics.q_mean_sum += q_taken.mean()
    metrics.q_qf0_sum += q_taken[0]
    if algo.critic.n_critics > 1:
        metrics.q_qf1_sum += q_taken[1]
        metrics.q_disagreement_sum += (
            (q_all_detached[0] - q_all_detached[1]).abs().mean()
        )
    metrics.critic_loss_sum += critic_loss.detach()

    algo.critic.optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    th.nn.utils.clip_grad_norm_(
        algo._critic_params, max_norm=10.0, foreach=True
    )
    algo.critic.optimizer.step()

    # Actor update with entropy penalty (Algorithm 1 line 12).
    q_avg = q_all_detached.mean(dim=0)
    actor_loss = (probs * (ent_coef * log_probs - q_avg)).sum(dim=1).mean()
    actor_loss = th.nan_to_num(actor_loss, nan=0.0, posinf=1e6, neginf=-1e6)
    ent_penalty = (
        algo.beta * 0.5 * (replay_data.old_entropies - entropy).pow(2).mean()
    )
    actor_loss = actor_loss + ent_penalty
    metrics.actor_loss_sum += actor_loss.detach()
    metrics.ent_penalty_sum += ent_penalty.detach()

    algo.actor.optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    th.nn.utils.clip_grad_norm_(algo._actor_params, max_norm=10.0, foreach=True)
    algo.actor.optimizer.step()

    if (algo._n_updates + gradient_step) % algo.target_update_interval == 0:
        with th.no_grad():
            th._foreach_lerp_(
                algo._target_params, algo._critic_params, algo.tau
            )
        if algo.batch_norm_stats:
            polyak_update(
                algo.batch_norm_stats, algo.batch_norm_stats_target, 1.0
            )


def record_train_metrics(
    algo: SDSAC, metrics: TrainMetrics, gradient_steps: int
) -> None:
    """Flushes GPU-accumulated training metrics into SB3's logger once."""
    means = metrics.to_means(gradient_steps)
    algo.logger.record(
        "train/n_updates", algo._n_updates, exclude="tensorboard"
    )
    for name, val in zip(
        ("ent_coef", "actor_loss", "critic_loss", "ent_penalty"),
        means[:4],
        strict=True,
    ):
        algo.logger.record(f"train/{name}", val)
    if gradient_steps > 0:
        algo.logger.record("train/q_value_mean", means[4])
        algo.logger.record("train/q_value_mean_qf0", means[5])
        algo.logger.record("train/policy_entropy", means[8])
        if algo.critic.n_critics > 1:
            algo.logger.record("train/q_value_mean_qf1", means[6])
            algo.logger.record("train/q_disagreement", means[9])
    if metrics.has_ent_coef_loss:
        algo.logger.record("train/ent_coef_loss", means[7])
