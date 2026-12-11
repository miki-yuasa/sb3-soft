"""Custom replay buffers for SD-SAC with optional GPU-resident storage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import VecNormalize
import torch as th

from sb3_soft.sdsac.dict_buffer import SDSACDictReplayBuffer
from sb3_soft.sdsac.storage import (
    DEFAULT_MAX_GPU_BYTES,
    GpuScalarStorage,
    SDSACReplayBufferSamples,
    advance_ring,
    numpy_dtype_to_torch,
    resolve_gpu_storage,
    sample_gpu_indices,
    stage_entropy,
)

__all__ = [
    "SDSACDictReplayBuffer",
    "SDSACReplayBuffer",
    "SDSACReplayBufferSamples",
]


class SDSACReplayBuffer(ReplayBuffer):
    """Replay buffer storing per-transition collection policy entropy.

    Attributes:
        old_entropies: CPU entropy buffer when ``store_on_device`` is False.
        store_on_device: Whether transition tensors reside on the GPU device.
    """

    old_entropies: np.ndarray

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space[Any],
        action_space: spaces.Space[Any],
        device: th.device | str = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        store_on_device: bool | Literal["auto"] = "auto",
        max_gpu_bytes: int = DEFAULT_MAX_GPU_BYTES,
    ) -> None:
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
        )
        self.store_on_device = resolve_gpu_storage(
            store_on_device,
            self.device,
            self.buffer_size,
            self.n_envs,
            self.observation_space,
            self.action_dim,
            self.actions.dtype,
            self.optimize_memory_usage,
            max_gpu_bytes,
        )
        self._pending_entropy: np.ndarray | th.Tensor | None = None
        self._gpu_obs: th.Tensor | None = None
        self._gpu_next_obs: th.Tensor | None = None
        self._gpu_scalars: GpuScalarStorage | None = None

        if self.store_on_device:
            obs_dtype = numpy_dtype_to_torch(self.observations.dtype)
            shape = (self.buffer_size, self.n_envs, *self.obs_shape)
            self._gpu_obs = th.zeros(shape, dtype=obs_dtype, device=self.device)
            if not self.optimize_memory_usage:
                self._gpu_next_obs = th.zeros(
                    shape, dtype=obs_dtype, device=self.device
                )
            self._gpu_scalars = GpuScalarStorage(
                self.buffer_size,
                self.n_envs,
                self.action_dim,
                self.actions.dtype,
                self.device,
            )
            # Release duplicate large CPU arrays when storing on GPU.
            self.observations = np.empty((0,), dtype=self.observations.dtype)
            if not self.optimize_memory_usage:
                self.next_observations = np.empty(
                    (0,), dtype=self.next_observations.dtype
                )
            self.old_entropies = np.empty((0, 0), dtype=np.float32)
        else:
            self.old_entropies = np.zeros(
                (self.buffer_size, self.n_envs), dtype=np.float32
            )

    def set_entropy(self, entropy: np.ndarray | th.Tensor) -> None:
        """Stages entropy values to be written on the next ``add`` call."""
        self._pending_entropy = stage_entropy(
            entropy, self.store_on_device, self.n_envs, self.device
        )

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: Sequence[dict[str, Any]],
    ) -> None:
        """Stores a transition along with any staged collection entropy."""
        if not self.store_on_device:
            self.old_entropies[self.pos] = (
                self._pending_entropy
                if self._pending_entropy is not None
                else 0.0
            )
            self._pending_entropy = None
            super().add(obs, next_obs, action, reward, done, list(infos))
            return

        if self._gpu_obs is None or self._gpu_scalars is None:
            raise RuntimeError("GPU replay storage is not initialized.")
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs, *self.obs_shape))
            next_obs = next_obs.reshape((self.n_envs, *self.obs_shape))
        self._gpu_obs[self.pos] = th.as_tensor(
            obs, dtype=self._gpu_obs.dtype, device=self.device
        )
        if self.optimize_memory_usage:
            next_pos = (self.pos + 1) % self.buffer_size
            self._gpu_obs[next_pos] = th.as_tensor(
                next_obs, dtype=self._gpu_obs.dtype, device=self.device
            )
        elif self._gpu_next_obs is not None:
            self._gpu_next_obs[self.pos] = th.as_tensor(
                next_obs, dtype=self._gpu_next_obs.dtype, device=self.device
            )
        self._gpu_scalars.write(
            self.pos,
            action,
            reward,
            done,
            infos,
            self.handle_timeout_termination,
            self._pending_entropy,
        )
        self._pending_entropy = None
        self.pos, self.full = advance_ring(
            self.pos, self.buffer_size, self.full
        )

    def sample(  # ty: ignore[incompatible-method-override]
        self,
        batch_size: int,
        env: VecNormalize | None = None,
    ) -> SDSACReplayBufferSamples:
        """Samples a transition batch directly on GPU when enabled."""
        if not self.store_on_device:
            return cast(
                SDSACReplayBufferSamples, super().sample(batch_size, env=env)
            )
        batch_inds, env_inds = sample_gpu_indices(
            self.buffer_size,
            self.pos,
            self.full,
            self.optimize_memory_usage,
            batch_size,
            self.n_envs,
            self.device,
        )
        return self._get_gpu_samples(batch_inds, env_inds, env=env)

    def _get_gpu_samples(
        self,
        batch_inds: th.Tensor,
        env_inds: th.Tensor,
        env: VecNormalize | None = None,
    ) -> SDSACReplayBufferSamples:
        """Gathers a GPU-resident batch without CPU round-trips."""
        if self._gpu_obs is None or self._gpu_scalars is None:
            raise RuntimeError("GPU replay storage is not initialized.")
        observations = self._gpu_obs[batch_inds, env_inds]
        if self.optimize_memory_usage:
            next_obs = self._gpu_obs[
                (batch_inds + 1) % self.buffer_size, env_inds
            ]
        elif self._gpu_next_obs is not None:
            next_obs = self._gpu_next_obs[batch_inds, env_inds]
        else:
            raise RuntimeError("GPU next-observation storage is missing.")
        actions, rewards, dones, old_entropies = self._gpu_scalars.gather(
            batch_inds, env_inds
        )
        if env is not None:
            obs_np = self._normalize_obs(observations.cpu().numpy(), env)
            next_np = self._normalize_obs(next_obs.cpu().numpy(), env)
            rew_np = self._normalize_reward(rewards.cpu().numpy(), env)
            if isinstance(obs_np, dict) or isinstance(next_np, dict):
                raise TypeError("Expected ndarray observations.")
            observations = self.to_torch(obs_np)
            next_obs = self.to_torch(next_np)
            rewards = self.to_torch(rew_np)
        return SDSACReplayBufferSamples(
            observations=observations,
            actions=actions,
            next_observations=next_obs,
            dones=dones,
            rewards=rewards,
            old_entropies=old_entropies,
        )

    def _get_samples(  # ty: ignore[incompatible-method-override]
        self,
        batch_inds: np.ndarray,
        env: VecNormalize | None = None,
    ) -> SDSACReplayBufferSamples:
        """Returns a CPU-sampled transition batch including old entropies."""
        env_inds = np.random.randint(0, high=self.n_envs, size=len(batch_inds))
        if self.optimize_memory_usage:
            raw_next = self.observations[
                (batch_inds + 1) % self.buffer_size, env_inds, :
            ]
        else:
            raw_next = self.next_observations[batch_inds, env_inds, :]
        next_obs = self._normalize_obs(raw_next, env)
        obs_np = self._normalize_obs(
            self.observations[batch_inds, env_inds, :], env
        )
        if isinstance(obs_np, dict) or isinstance(next_obs, dict):
            raise TypeError("Expected ndarray observations.")
        dones = (
            self.dones[batch_inds, env_inds]
            * (1 - self.timeouts[batch_inds, env_inds])
        ).reshape(-1, 1)
        rewards = self._normalize_reward(
            self.rewards[batch_inds, env_inds].reshape(-1, 1), env
        )
        return SDSACReplayBufferSamples(
            observations=self.to_torch(obs_np),
            actions=self.to_torch(self.actions[batch_inds, env_inds, :]),
            next_observations=self.to_torch(next_obs),
            dones=self.to_torch(dones),
            rewards=self.to_torch(rewards),
            old_entropies=self.to_torch(
                self.old_entropies[batch_inds, env_inds].reshape(-1, 1)
            ),
        )
