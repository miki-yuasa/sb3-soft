"""GPU-resident tensor storage and sampling helpers for SD-SAC buffers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

from gymnasium import spaces
import numpy as np
import torch as th

DEFAULT_MAX_GPU_BYTES = 2 * 1024**3


def advance_ring(pos: int, buffer_size: int, full: bool) -> tuple[int, bool]:
    """Increments ring write pointer and updates wraparound flag."""
    next_pos = pos + 1
    if next_pos == buffer_size:
        return 0, True
    return next_pos, full


def numpy_dtype_to_torch(dtype: np.dtype[Any]) -> th.dtype:
    """Converts a NumPy dtype to the matching PyTorch tensor dtype."""
    return th.from_numpy(np.empty(0, dtype=dtype)).dtype


def _estimate_space_bytes(space: spaces.Space[Any]) -> int:
    """Estimates memory in bytes for a single observation element."""
    if isinstance(space, spaces.Dict):
        return sum(_estimate_space_bytes(sub) for sub in space.spaces.values())
    if isinstance(space, spaces.Discrete):
        return int(np.dtype(np.int64).itemsize)
    if isinstance(space, spaces.MultiDiscrete):
        return int(len(space.nvec) * np.dtype(np.int64).itemsize)
    if isinstance(space, spaces.Box):
        return int(int(np.prod(space.shape)) * np.dtype(space.dtype).itemsize)
    return 0


def resolve_gpu_storage(
    store_on_device: bool | Literal["auto"],
    device: th.device,
    buffer_size: int,
    n_envs: int,
    obs_space: spaces.Space[Any],
    action_dim: int,
    action_dtype: np.dtype[Any],
    optimize_memory_usage: bool,
    max_gpu_bytes: int,
) -> bool:
    """Decides whether replay storage should reside on the target GPU."""
    if device.type != "cuda":
        return False
    if store_on_device != "auto":
        return bool(store_on_device)
    obs_copies = 1 if optimize_memory_usage else 2
    obs_bytes = obs_copies * _estimate_space_bytes(obs_space)
    action_bytes = action_dim * int(np.dtype(action_dtype).itemsize)
    # Four float32 scalars per transition: reward, done, timeout, entropy.
    scalar_bytes = 4 * 4
    estimated = buffer_size * n_envs * (obs_bytes + action_bytes + scalar_bytes)
    return estimated <= max_gpu_bytes


def effective_replay_buffer_kwargs(
    replay_buffer_kwargs: Mapping[str, Any],
    *,
    has_env: bool,
    has_vec_normalize: bool,
    is_sdsac_buffer: bool,
) -> dict[str, Any]:
    """Disables GPU replay storage for inference-only or VecNormalize setups."""
    kwarg_by_name = dict(replay_buffer_kwargs)
    if not is_sdsac_buffer:
        return kwarg_by_name
    if not has_env or (
        has_vec_normalize and "store_on_device" not in kwarg_by_name
    ):
        kwarg_by_name["store_on_device"] = False
    return kwarg_by_name


def sample_gpu_indices(
    buffer_size: int,
    pos: int,
    full: bool,
    optimize_memory_usage: bool,
    batch_size: int,
    n_envs: int,
    device: th.device,
) -> tuple[th.Tensor, th.Tensor]:
    """Samples (batch_inds, env_inds) directly on GPU using SB3 ring rules."""
    if optimize_memory_usage and full:
        batch_inds = (
            th.randint(1, buffer_size, (batch_size,), device=device) + pos
        ) % buffer_size
    else:
        upper = buffer_size if full else pos
        batch_inds = th.randint(0, upper, (batch_size,), device=device)
    env_inds = th.randint(0, n_envs, (batch_size,), device=device)
    return batch_inds, env_inds


def stage_entropy(
    entropy: np.ndarray | th.Tensor,
    store_on_device: bool,
    n_envs: int,
    device: th.device,
) -> np.ndarray | th.Tensor:
    """Converts staged rollout entropy to the buffer's storage backend."""
    if store_on_device:
        return th.as_tensor(entropy, dtype=th.float32, device=device).reshape(
            n_envs
        )
    if isinstance(entropy, th.Tensor):
        return (
            entropy.detach()
            .to(dtype=th.float32, device="cpu")
            .numpy()
            .reshape(n_envs)
        )
    return np.asarray(entropy, dtype=np.float32).reshape(n_envs)


class SDSACReplayBufferSamples(NamedTuple):
    """Replay-buffer batch carrying per-transition collection entropy.

    Attributes:
        observations: Batched observations.
        actions: Batched actions.
        next_observations: Batched next observations.
        dones: Done flags of shape ``(batch, 1)``.
        rewards: Rewards of shape ``(batch, 1)``.
        old_entropies: Policy entropy at collection time, shape ``(batch, 1)``.
        discounts: Optional per-sample discount factors for n-step buffers.
    """

    observations: th.Tensor | dict[str, th.Tensor]
    actions: th.Tensor
    next_observations: th.Tensor | dict[str, th.Tensor]
    dones: th.Tensor
    rewards: th.Tensor
    old_entropies: th.Tensor
    discounts: th.Tensor | None = None


class GpuScalarStorage:
    """Device-resident ring storage for scalar SD-SAC transition fields.

    Attributes:
        actions: Action tensor of shape ``(buffer_size, n_envs, action_dim)``.
        rewards: Reward tensor of shape ``(buffer_size, n_envs)``.
        dones: Done tensor of shape ``(buffer_size, n_envs)``.
        timeouts: Timeout tensor of shape ``(buffer_size, n_envs)``.
        old_entropies: Entropy tensor of shape ``(buffer_size, n_envs)``.
    """

    def __init__(
        self,
        buffer_size: int,
        n_envs: int,
        action_dim: int,
        action_dtype: np.dtype[Any],
        device: th.device,
    ) -> None:
        self._n_envs = n_envs
        self._action_dim = action_dim
        self._device = device
        act_dtype = numpy_dtype_to_torch(action_dtype)
        self.actions = th.zeros(
            (buffer_size, n_envs, action_dim), dtype=act_dtype, device=device
        )
        self.rewards = th.zeros(
            (buffer_size, n_envs), dtype=th.float32, device=device
        )
        self.dones = th.zeros(
            (buffer_size, n_envs), dtype=th.float32, device=device
        )
        self.timeouts = th.zeros(
            (buffer_size, n_envs), dtype=th.float32, device=device
        )
        self.old_entropies = th.zeros(
            (buffer_size, n_envs), dtype=th.float32, device=device
        )

    def write(
        self,
        pos: int,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: Sequence[dict[str, Any]],
        handle_timeout_termination: bool,
        pending_entropy: np.ndarray | th.Tensor | None,
    ) -> None:
        """Writes scalar transition fields into GPU storage at ring slot."""
        reshaped = action.reshape((self._n_envs, self._action_dim))
        self.actions[pos] = th.as_tensor(
            reshaped, dtype=self.actions.dtype, device=self._device
        )
        self.rewards[pos] = th.as_tensor(
            reward, dtype=th.float32, device=self._device
        )
        self.dones[pos] = th.as_tensor(
            done, dtype=th.float32, device=self._device
        )
        if handle_timeout_termination:
            flags = [
                float(info.get("TimeLimit.truncated", False)) for info in infos
            ]
            self.timeouts[pos] = th.tensor(
                flags, dtype=th.float32, device=self._device
            )
        if pending_entropy is not None:
            self.old_entropies[pos] = th.as_tensor(
                pending_entropy, dtype=th.float32, device=self._device
            )
        else:
            self.old_entropies[pos].zero_()

    def gather(
        self, batch_inds: th.Tensor, env_inds: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """Gathers actions, rewards, dones, and old entropies on device."""
        actions = self.actions[batch_inds, env_inds]
        rewards = self.rewards[batch_inds, env_inds].unsqueeze(-1)
        dones = (
            self.dones[batch_inds, env_inds]
            * (1.0 - self.timeouts[batch_inds, env_inds])
        ).unsqueeze(-1)
        old_entropies = self.old_entropies[batch_inds, env_inds].unsqueeze(-1)
        return actions, rewards, dones, old_entropies
