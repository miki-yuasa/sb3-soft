"""Dictionary replay buffer for SD-SAC with optional GPU-resident storage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.vec_env import VecNormalize
import torch as th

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


class SDSACDictReplayBuffer(DictReplayBuffer):
    """Dict replay buffer storing per-transition collection policy entropy.

    Attributes:
        old_entropies: CPU entropy buffer when ``store_on_device`` is False.
        store_on_device: Whether transition tensors reside on the GPU device.
    """

    old_entropies: np.ndarray

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Dict,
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
        self._obs_keys = tuple(self.observations.keys())
        self._gpu_obs_by_key: dict[str, th.Tensor] = {}
        self._gpu_next_obs_by_key: dict[str, th.Tensor] = {}
        self._gpu_scalars: GpuScalarStorage | None = None

        if self.store_on_device:
            for key in self._obs_keys:
                dtype = numpy_dtype_to_torch(self.observations[key].dtype)
                shape = (self.buffer_size, self.n_envs, *self.obs_shape[key])
                self._gpu_obs_by_key[key] = th.zeros(
                    shape, dtype=dtype, device=self.device
                )
                self._gpu_next_obs_by_key[key] = th.zeros(
                    shape, dtype=dtype, device=self.device
                )
                self.observations[key] = np.empty(
                    (0,), dtype=self.observations[key].dtype
                )
                self.next_observations[key] = np.empty(
                    (0,), dtype=self.next_observations[key].dtype
                )
            self._gpu_scalars = GpuScalarStorage(
                self.buffer_size,
                self.n_envs,
                self.action_dim,
                self.actions.dtype,
                self.device,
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
        obs: Mapping[str, np.ndarray],
        next_obs: Mapping[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: Sequence[dict[str, Any]],
    ) -> None:
        """Stores a dict transition along with any staged entropy."""
        if not self.store_on_device:
            self.old_entropies[self.pos] = (
                self._pending_entropy
                if self._pending_entropy is not None
                else 0.0
            )
            self._pending_entropy = None
            super().add(
                dict(obs), dict(next_obs), action, reward, done, list(infos)
            )
            return

        if self._gpu_scalars is None:
            raise RuntimeError("GPU replay storage is not initialized.")
        for key in self._obs_keys:
            obs_val, next_val = obs[key], next_obs[key]
            if isinstance(self.observation_space.spaces[key], spaces.Discrete):
                shape = (self.n_envs, *self.obs_shape[key])
                obs_val = obs_val.reshape(shape)
                next_val = next_val.reshape(shape)
            obs_buf = self._gpu_obs_by_key[key]
            next_buf = self._gpu_next_obs_by_key[key]
            obs_buf[self.pos] = th.as_tensor(
                obs_val, dtype=obs_buf.dtype, device=self.device
            )
            next_buf[self.pos] = th.as_tensor(
                next_val, dtype=next_buf.dtype, device=self.device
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
        """Samples a dict transition batch directly on GPU when enabled."""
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
        """Gathers a GPU-resident dict batch without CPU round-trips."""
        if self._gpu_scalars is None:
            raise RuntimeError("GPU replay storage is not initialized.")
        obs_by_key = {
            key: buf[batch_inds, env_inds]
            for key, buf in self._gpu_obs_by_key.items()
        }
        next_obs_by_key = {
            key: buf[batch_inds, env_inds]
            for key, buf in self._gpu_next_obs_by_key.items()
        }
        actions, rewards, dones, old_entropies = self._gpu_scalars.gather(
            batch_inds, env_inds
        )
        if env is not None:
            obs_np = self._normalize_obs(
                {k: v.cpu().numpy() for k, v in obs_by_key.items()}, env
            )
            next_np = self._normalize_obs(
                {k: v.cpu().numpy() for k, v in next_obs_by_key.items()}, env
            )
            rew_np = self._normalize_reward(rewards.cpu().numpy(), env)
            if not isinstance(obs_np, dict) or not isinstance(next_np, dict):
                raise TypeError("Expected dict observations.")
            obs_by_key = {k: self.to_torch(v) for k, v in obs_np.items()}
            next_obs_by_key = {k: self.to_torch(v) for k, v in next_np.items()}
            rewards = self.to_torch(rew_np)
        return SDSACReplayBufferSamples(
            observations=obs_by_key,
            actions=actions,
            next_observations=next_obs_by_key,
            dones=dones,
            rewards=rewards,
            old_entropies=old_entropies,
        )

    def _get_samples(  # ty: ignore[incompatible-method-override]
        self,
        batch_inds: np.ndarray,
        env: VecNormalize | None = None,
    ) -> SDSACReplayBufferSamples:
        """Returns a CPU-sampled dict batch including old entropies."""
        env_inds = np.random.randint(0, high=self.n_envs, size=len(batch_inds))
        obs_by_key = self._normalize_obs(
            {
                key: obs[batch_inds, env_inds, :]
                for key, obs in self.observations.items()
            },
            env,
        )
        next_obs_by_key = self._normalize_obs(
            {
                key: obs[batch_inds, env_inds, :]
                for key, obs in self.next_observations.items()
            },
            env,
        )
        if not isinstance(obs_by_key, dict) or not isinstance(
            next_obs_by_key, dict
        ):
            raise TypeError("Expected dict observations.")
        dones = (
            self.dones[batch_inds, env_inds]
            * (1 - self.timeouts[batch_inds, env_inds])
        ).reshape(-1, 1)
        rewards = self._normalize_reward(
            self.rewards[batch_inds, env_inds].reshape(-1, 1), env
        )
        return SDSACReplayBufferSamples(
            observations={k: self.to_torch(v) for k, v in obs_by_key.items()},
            actions=self.to_torch(self.actions[batch_inds, env_inds]),
            next_observations={
                k: self.to_torch(v) for k, v in next_obs_by_key.items()
            },
            dones=self.to_torch(dones),
            rewards=self.to_torch(rewards),
            old_entropies=self.to_torch(
                self.old_entropies[batch_inds, env_inds].reshape(-1, 1)
            ),
        )
