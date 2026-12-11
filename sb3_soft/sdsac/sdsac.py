"""Stable Discrete Soft Actor-Critic (SD-SAC) algorithm implementation.

Implements Zhou et al. (2024), "Revisiting Discrete Soft Actor-Critic"
(TMLR, Algorithm 1) with double-average Q-learning, Q-clip, and entropy penalty.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, TypeVar

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import (
    GymEnv,
    MaybeCallback,
    Schedule,
)
from stable_baselines3.common.utils import get_parameters_by_name
import torch as th

from sb3_soft.sdsac.buffers import SDSACDictReplayBuffer, SDSACReplayBuffer
from sb3_soft.sdsac.policies import (
    CnnPolicy,
    DiscreteActor,
    DiscreteCritic,
    MlpPolicy,
    MultiInputPolicy,
    SDSACPolicy,
)
from sb3_soft.sdsac.storage import effective_replay_buffer_kwargs
from sb3_soft.sdsac.updates import (
    TrainMetrics,
    compute_action_gather_index,
    is_stateless_extractor,
    record_train_metrics,
    run_gradient_step,
    sample_discrete_actions,
)

SelfSDSAC = TypeVar("SelfSDSAC", bound="SDSAC")


class SDSAC(OffPolicyAlgorithm):
    """Stable Discrete Soft Actor-Critic (SD-SAC) off-policy RL algorithm.

    Attributes:
        policy: Actor-critic policy instance.
        actor: Discrete categorical actor network.
        critic: Online twin Q-critic network.
        critic_target: Target twin Q-critic network.
        target_entropy: Target policy entropy for automatic alpha tuning.
        log_ent_coef: Learnable log temperature tensor when auto-tuned.
        ent_coef: Temperature specification (``"auto"``, ``"auto_<init>"``, or
            float).
        target_update_interval: Gradient steps between Polyak target updates.
        ent_coef_optimizer: Optimizer for ``log_ent_coef``.
        beta: Entropy-penalty weight in the actor loss.
        clip_range: Clipping radius for Q-clip critic loss.
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }
    policy: SDSACPolicy  # ty: ignore[incompatible-mutable-override]
    actor: DiscreteActor  # ty: ignore[incompatible-mutable-override]
    critic: DiscreteCritic
    critic_target: DiscreteCritic

    def __init__(
        self,
        policy: str | type[SDSACPolicy],
        env: GymEnv | str,
        learning_rate: float | Schedule = 3e-4,
        buffer_size: int = 1_000_000,
        learning_starts: int = 100,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: int | tuple[int, str] = 1,
        gradient_steps: int = 1,
        replay_buffer_class: type[ReplayBuffer] | None = None,
        replay_buffer_kwargs: Mapping[str, Any] | None = None,
        optimize_memory_usage: bool = False,
        n_steps: int = 1,
        ent_coef: str | float = "auto",
        target_update_interval: int = 1,
        target_entropy: str | float = "auto",
        beta: float = 0.5,
        clip_range: float = 0.5,
        stats_window_size: int = 100,
        tensorboard_log: str | None = None,
        policy_kwargs: Mapping[str, Any] | None = None,
        verbose: int = 0,
        seed: int | None = None,
        device: th.device | str = "auto",
        _init_setup_model: bool = True,
    ) -> None:
        rb_kw = dict(replay_buffer_kwargs) if replay_buffer_kwargs else None
        pol_kw = dict(policy_kwargs) if policy_kwargs else None
        super().__init__(
            policy, env, learning_rate, buffer_size, learning_starts,
            batch_size, tau, gamma, train_freq, gradient_steps,
            replay_buffer_class=replay_buffer_class, replay_buffer_kwargs=rb_kw,
            optimize_memory_usage=optimize_memory_usage, n_steps=n_steps,
            policy_kwargs=pol_kw, stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log, verbose=verbose, device=device,
            seed=seed, sde_support=False, support_multi_env=True,
            supported_action_spaces=(spaces.Discrete, spaces.MultiDiscrete),
        )
        self.target_entropy, self.ent_coef = target_entropy, ent_coef
        self.log_ent_coef: th.Tensor | None = None
        self.ent_coef_optimizer: th.optim.Adam | None = None
        self.target_update_interval = target_update_interval
        self.beta, self.clip_range = beta, clip_range
        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        if self.replay_buffer_class is None:
            self.replay_buffer_class = (
                SDSACDictReplayBuffer
                if isinstance(self.observation_space, spaces.Dict)
                else SDSACReplayBuffer
            )
        orig_rb_kw = self.replay_buffer_kwargs
        self.replay_buffer_kwargs = effective_replay_buffer_kwargs(
            orig_rb_kw,
            has_env=self.env is not None,
            has_vec_normalize=self._vec_normalize_env is not None,
            is_sdsac_buffer=self.replay_buffer_class
            in (SDSACReplayBuffer, SDSACDictReplayBuffer),
        )
        try:
            super()._setup_model()
        finally:
            self.replay_buffer_kwargs = orig_rb_kw
        self._create_aliases()
        self.batch_norm_stats = get_parameters_by_name(
            self.critic, ["running_"]
        )
        self.batch_norm_stats_target = get_parameters_by_name(
            self.critic_target, ["running_"]
        )
        self._init_entropy_params()

    def _init_entropy_params(self) -> None:
        """Initializes target entropy and learnable or fixed temperature."""
        if self.target_entropy == "auto":
            if isinstance(self.action_space, spaces.MultiDiscrete):
                self.target_entropy = float(
                    0.98 * sum(np.log(n) for n in self.action_space.nvec)
                )
            elif isinstance(self.action_space, spaces.Discrete):
                self.target_entropy = float(0.98 * np.log(self.action_space.n))
            else:
                raise TypeError("Unsupported action space for target_entropy.")
        else:
            self.target_entropy = float(self.target_entropy)

        if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
            init_val = 0.1
            if "_" in self.ent_coef:
                init_val = float(self.ent_coef.split("_")[1])
                if init_val <= 0.0:
                    raise ValueError("Initial ent_coef must be positive.")
            self.log_ent_coef = th.log(
                th.ones(1, device=self.device) * init_val
            ).requires_grad_(True)
            adam_kw: dict[str, Any] = (
                {"fused": True} if self.device.type == "cuda" else {}
            )
            self.ent_coef_optimizer = th.optim.Adam(
                [self.log_ent_coef], lr=self.lr_schedule(1), **adam_kw
            )
        else:
            self.ent_coef_tensor = th.tensor(
                float(self.ent_coef), device=self.device
            )

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target
        self._stateless_features = all(
            is_stateless_extractor(net.features_extractor)
            for net in (self.actor, self.critic, self.critic_target)
        )
        self._actor_params: list[th.Tensor] = list(self.actor.parameters())
        self._critic_params: list[th.Tensor] = list(self.critic.parameters())
        self._target_params: list[th.Tensor] = list(
            self.critic_target.parameters()
        )
        self._staged_rollout_entropy: th.Tensor | None = None
        if isinstance(self.action_space, spaces.MultiDiscrete):
            nvec = self.action_space.nvec
            offsets = np.concatenate([[0], np.cumsum(nvec[:-1])])
            self._action_offsets: th.Tensor | None = th.tensor(
                offsets, device=self.device, dtype=th.long
            ).unsqueeze(0)
        else:
            self._action_offsets = None

    def _sample_action(
        self,
        learning_starts: int,
        action_noise: ActionNoise | None = None,
        n_envs: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Samples actions and stages rollout policy entropy in one pass."""
        del action_noise
        if self.num_timesteps < learning_starts:
            self._staged_rollout_entropy = None
            unscaled = np.array(
                [self.action_space.sample() for _ in range(n_envs)]
            )
            return unscaled, unscaled
        if self._last_obs is None or isinstance(self._last_obs, tuple):
            raise RuntimeError("self._last_obs must be set before sampling.")
        self.policy.set_training_mode(False)
        with th.no_grad():
            obs_t, _ = self.policy.obs_to_tensor(self._last_obs)
            actions_t, entropy = sample_discrete_actions(self.actor, obs_t)
            self._staged_rollout_entropy = entropy
            actions = actions_t.cpu().numpy()
        return actions, actions

    def _store_transition(
        self,
        replay_buffer: ReplayBuffer,
        buffer_action: np.ndarray,
        new_obs: np.ndarray | dict[str, np.ndarray],
        reward: np.ndarray,
        dones: np.ndarray,
        infos: Sequence[dict[str, Any]],
    ) -> None:
        """Stores a transition along with its collection policy entropy."""
        staged = self._staged_rollout_entropy
        self._staged_rollout_entropy = None
        if isinstance(
            replay_buffer, (SDSACReplayBuffer, SDSACDictReplayBuffer)
        ):
            if staged is not None:
                replay_buffer.set_entropy(staged)
            else:
                if self._last_obs is None or isinstance(self._last_obs, tuple):
                    raise RuntimeError("self._last_obs is not initialized.")
                with th.no_grad():
                    obs_t, _ = self.policy.obs_to_tensor(self._last_obs)
                    probs, log_probs = self.actor.get_action_probs(obs_t)
                    replay_buffer.set_entropy(-(probs * log_probs).sum(dim=-1))
        super()._store_transition(
            replay_buffer, buffer_action, new_obs, reward, dones, list(infos)
        )

    def _get_action_gather_index(self, actions_long: th.Tensor) -> th.Tensor:
        """Converts raw action indices to offset-adjusted gather indices."""
        return compute_action_gather_index(actions_long, self._action_offsets)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """Performs SD-SAC gradient updates and logs aggregated metrics."""
        self.policy.set_training_mode(True)
        optimizers: list[th.optim.Optimizer] = [
            self.actor.optimizer,
            self.critic.optimizer,
        ]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)

        metrics = TrainMetrics(self.device)
        is_md = isinstance(self.action_space, spaces.MultiDiscrete)
        for step_idx in range(gradient_steps):
            run_gradient_step(self, batch_size, step_idx, is_md, metrics)

        self._n_updates += gradient_steps
        record_train_metrics(self, metrics, gradient_steps)

    def predict(
        self,
        observation: np.ndarray | dict[str, np.ndarray],
        state: tuple[np.ndarray, ...] | None = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        """Returns policy actions and optional recurrent state."""
        return self.policy.predict(
            observation, state, episode_start, deterministic
        )

    def learn(
        self: SelfSDSAC,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "SDSAC",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfSDSAC:
        """Trains the SD-SAC agent for ``total_timesteps`` environment steps."""
        return super().learn(
            total_timesteps=total_timesteps, callback=callback,
            log_interval=log_interval, tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps, progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> list[str]:
        return [
            *super()._excluded_save_params(), "actor", "critic",
            "critic_target", "_staged_rollout_entropy", "_actor_params",
            "_critic_params", "_target_params", "_stateless_features",
            "_action_offsets",
        ]

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer"]
        if self.ent_coef_optimizer is not None:
            return [*state_dicts, "ent_coef_optimizer"], ["log_ent_coef"]
        return state_dicts, ["ent_coef_tensor"]
