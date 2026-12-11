from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tempfile
from typing import Any, cast

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pytest
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch as th
from torch import nn

from sb3_soft import SDSAC
from sb3_soft.sdsac.buffers import SDSACDictReplayBuffer, SDSACReplayBuffer


class _ToyEnv(gym.Env[Any, Any]):
    """Synthetic Box or Dict environment for SD-SAC unit tests."""

    def __init__(
        self, *, dict_obs: bool = True, multi_discrete: bool = False
    ) -> None:
        self._dict_obs = dict_obs
        if dict_obs:
            self.observation_space: spaces.Space[Any] = spaces.Dict(
                {
                    "obs": spaces.Box(-1.0, 1.0, shape=(16,), dtype=np.float32),
                    "goal": spaces.MultiDiscrete([2, 2, 2]),
                }
            )
        else:
            self.observation_space = spaces.Box(
                -1.0, 1.0, shape=(12,), dtype=np.float32
            )
        self.action_space: spaces.Space[Any] = (
            spaces.MultiDiscrete([4, 3])
            if multi_discrete
            else spaces.Discrete(7 if dict_obs else 5)
        )
        self._rng = np.random.default_rng(0)

    def _sample_obs(self) -> Any:
        if not self._dict_obs:
            return self._rng.uniform(-1.0, 1.0, size=(12,)).astype(np.float32)
        return {
            "obs": self._rng.uniform(-1.0, 1.0, size=(16,)).astype(np.float32),
            "goal": self._rng.integers(0, 2, size=(3,), dtype=np.int64),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        del options
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return self._sample_obs(), {}

    def step(
        self, action: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        del action
        rew = float(self._rng.normal(0.0, 1.0)) if self._dict_obs else 0.5
        done = bool(self._rng.random() < 0.1) if self._dict_obs else False
        return self._sample_obs(), rew, done, False, {}


class _LearnableExtractor(BaseFeaturesExtractor):
    """Parametric features extractor verifying non-stateless fallback."""

    def __init__(self, observation_space: spaces.Box) -> None:
        super().__init__(observation_space, features_dim=16)
        self.net = nn.Linear(int(observation_space.shape[0]), 16)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return th.relu(self.net(observations))


def _make_vec(
    *, n_envs: int = 4, dict_obs: bool = True, multi_discrete: bool = False
) -> DummyVecEnv:
    return DummyVecEnv(
        [
            lambda: _ToyEnv(dict_obs=dict_obs, multi_discrete=multi_discrete)
            for _ in range(n_envs)
        ]
    )


def _populate_both_buffers(
    cpu_model: SDSAC, gpu_model: SDSAC, n_steps: int = 32
) -> None:
    """Writes identical synthetic transitions into CPU and GPU dict buffers."""
    rng = np.random.default_rng(42)
    is_md = isinstance(cpu_model.action_space, spaces.MultiDiscrete)
    env = _make_vec(dict_obs=True, multi_discrete=is_md)
    obs = cast(dict[str, np.ndarray], env.reset())
    cpu_rb, gpu_rb = cpu_model.replay_buffer, gpu_model.replay_buffer
    if not (
        isinstance(cpu_rb, SDSACDictReplayBuffer)
        and isinstance(gpu_rb, SDSACDictReplayBuffer)
    ):
        raise TypeError("Expected SDSACDictReplayBuffer instances.")
    for _ in range(n_steps):
        if isinstance(cpu_model.action_space, spaces.MultiDiscrete):
            nvec = cpu_model.action_space.nvec
            act = np.stack([rng.integers(0, n, size=4) for n in nvec], axis=1)
        elif isinstance(cpu_model.action_space, spaces.Discrete):
            act = rng.integers(0, int(cpu_model.action_space.n), size=(4,))
        else:
            raise TypeError("Unsupported action space.")
        next_raw, rew, done, infos = env.step(act)
        next_obs = cast(dict[str, np.ndarray], next_raw)
        ent = rng.uniform(0.1, 1.2, size=(4,)).astype(np.float32)
        cpu_rb.set_entropy(ent)
        gpu_rb.set_entropy(ent)
        cpu_rb.add(obs, next_obs, act, rew, done, infos)
        gpu_rb.add(obs, next_obs, act, rew, done, infos)
        obs = next_obs
    env.close()


@pytest.mark.skipif(not th.cuda.is_available(), reason="CUDA required.")
@pytest.mark.parametrize("multi_discrete", [False, True])
def test_gpu_buffer_and_fused_train_fp32_parity(multi_discrete: bool) -> None:
    venv = _make_vec(dict_obs=True, multi_discrete=multi_discrete)
    common: dict[str, Any] = {
        "policy": "MultiInputPolicy",
        "env": venv,
        "learning_rate": 1e-4,
        "buffer_size": 256,
        "learning_starts": 16,
        "batch_size": 64,
        "policy_kwargs": {"net_arch": [64, 64]},
        "device": "cuda:0",
        "seed": 7,
    }
    cpu_m = SDSAC(**common, replay_buffer_kwargs={"store_on_device": False})
    gpu_m = SDSAC(**common, replay_buffer_kwargs={"store_on_device": True})
    gpu_m.policy.load_state_dict(cpu_m.policy.state_dict())
    if cpu_m.log_ent_coef is None or gpu_m.log_ent_coef is None:
        raise RuntimeError("Expected learnable log_ent_coef.")
    gpu_m.log_ent_coef.data.copy_(cpu_m.log_ent_coef.data)
    _populate_both_buffers(cpu_m, gpu_m)

    b_idx = np.arange(0, 32, dtype=np.int64)
    e_idx = np.arange(32, dtype=np.int64) % 4
    cpu_rb, gpu_rb = cpu_m.replay_buffer, gpu_m.replay_buffer
    if not (
        isinstance(cpu_rb, SDSACDictReplayBuffer)
        and isinstance(gpu_rb, SDSACDictReplayBuffer)
    ):
        raise TypeError("Expected SDSACDictReplayBuffer instances.")
    cpu_batch = cpu_rb._get_samples(b_idx)
    gpu_batch = gpu_rb._get_gpu_samples(
        th.as_tensor(b_idx, device="cuda:0"),
        th.as_tensor(e_idx, device="cuda:0"),
    )
    cpu_exact = cpu_batch._replace(
        observations={
            k: cpu_rb.to_torch(v[b_idx, e_idx, :])
            for k, v in cpu_rb.observations.items()
        },
        next_observations={
            k: cpu_rb.to_torch(v[b_idx, e_idx, :])
            for k, v in cpu_rb.next_observations.items()
        },
        actions=cpu_rb.to_torch(cpu_rb.actions[b_idx, e_idx]),
        dones=cpu_rb.to_torch(
            cpu_rb.dones[b_idx, e_idx] * (1 - cpu_rb.timeouts[b_idx, e_idx])
        ).reshape(-1, 1),
        rewards=cpu_rb.to_torch(cpu_rb.rewards[b_idx, e_idx].reshape(-1, 1)),
        old_entropies=cpu_rb.to_torch(
            cpu_rb.old_entropies[b_idx, e_idx].reshape(-1, 1)
        ),
    )
    cpu_rb.sample = lambda *a, **kw: cpu_exact  # type: ignore[method-assign]
    gpu_rb.sample = lambda *a, **kw: gpu_batch  # type: ignore[method-assign]
    cpu_m._setup_learn(total_timesteps=100)
    gpu_m._setup_learn(total_timesteps=100)
    cpu_m.train(gradient_steps=1, batch_size=32)
    gpu_m.train(gradient_steps=1, batch_size=32)

    max_actor = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(
            cpu_m.actor.parameters(), gpu_m.actor.parameters(), strict=True
        )
    )
    max_critic = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(
            cpu_m.critic.parameters(), gpu_m.critic.parameters(), strict=True
        )
    )
    alpha_diff = abs(cpu_m.log_ent_coef.item() - gpu_m.log_ent_coef.item())
    venv.close()
    assert max(max_actor, max_critic, alpha_diff) < 1e-5


@pytest.mark.parametrize("multi_discrete", [False, True])
def test_rollout_entropy_staging_warmup_and_active(
    multi_discrete: bool,
) -> None:
    venv = _make_vec(dict_obs=True, multi_discrete=multi_discrete)
    model = SDSAC(
        "MultiInputPolicy",
        venv,
        buffer_size=128,
        learning_starts=8,
        batch_size=16,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
        seed=3,
    )
    last_obs = cast(dict[str, np.ndarray], venv.reset())
    model._last_obs = last_obs
    model.num_timesteps = 0
    model._sample_action(learning_starts=8, n_envs=4)
    warmup_staged = model._staged_rollout_entropy

    model.num_timesteps = 12
    model._sample_action(learning_starts=8, n_envs=4)
    active_staged = model._staged_rollout_entropy
    assert active_staged is not None
    with th.no_grad():
        obs_t, _ = model.policy.obs_to_tensor(last_obs)
        probs, log_probs = model.actor.get_action_probs(obs_t)
        expected = -(probs * log_probs).sum(dim=-1)
    venv.close()
    assert warmup_staged is None
    assert th.allclose(active_staged, expected, atol=1e-6)


def test_guardrail_fallbacks_and_box_optimize_memory() -> None:
    box_vec = _make_vec(n_envs=2, dict_obs=False)
    base_kw: dict[str, Any] = {
        "policy": "MlpPolicy",
        "env": box_vec,
        "buffer_size": 64,
        "learning_starts": 4,
        "batch_size": 8,
        "optimize_memory_usage": True,
        "seed": 0,
    }
    cpu_model = SDSAC(
        **base_kw,
        replay_buffer_kwargs={"handle_timeout_termination": False},
        policy_kwargs={
            "net_arch": [32],
            "features_extractor_class": _LearnableExtractor,
        },
        device="cpu",
    )
    cpu_model.learn(total_timesteps=24)
    cpu_rb = cpu_model.replay_buffer
    assert isinstance(cpu_rb, SDSACReplayBuffer)
    assert (cpu_rb.store_on_device, cpu_model._stateless_features) == (
        False,
        False,
    )

    if th.cuda.is_available():
        tiny = SDSAC(
            **base_kw,
            replay_buffer_kwargs={
                "handle_timeout_termination": False,
                "max_gpu_bytes": 1,
            },
            device="cuda:0",
        )
        gpu_mem = SDSAC(
            **base_kw,
            replay_buffer_kwargs={"handle_timeout_termination": False},
            device="cuda:0",
        )
        gpu_mem.learn(total_timesteps=80)
        assert (
            isinstance(tiny.replay_buffer, SDSACReplayBuffer),
            isinstance(gpu_mem.replay_buffer, SDSACReplayBuffer),
            getattr(tiny.replay_buffer, "store_on_device", None),
            getattr(gpu_mem.replay_buffer, "store_on_device", None),
        ) == (True, True, False, True)
    box_vec.close()


@pytest.mark.skipif(not th.cuda.is_available(), reason="CUDA required.")
def test_cuda_save_and_cpu_cuda_reload_roundtrip() -> None:
    venv = _make_vec(dict_obs=True, multi_discrete=False)
    model = SDSAC(
        "MultiInputPolicy",
        venv,
        buffer_size=128,
        learning_starts=8,
        batch_size=16,
        train_freq=2,
        gradient_steps=2,
        policy_kwargs={"net_arch": [32, 32]},
        replay_buffer_kwargs={"store_on_device": True},
        device="cuda:0",
        seed=5,
    )
    model.learn(total_timesteps=32)
    sample_obs = cast(dict[str, np.ndarray], venv.reset())
    expected_act, _ = model.predict(sample_obs, deterministic=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt = Path(tmp_dir) / "sdsac_test.zip"
        model.save(ckpt)
        cpu_loaded = SDSAC.load(ckpt, device="cpu")
        cuda_infer = SDSAC.load(ckpt, device="cuda:0")
        cuda_train = SDSAC.load(ckpt, env=venv, device="cuda:0")
        cpu_act, _ = cpu_loaded.predict(sample_obs, deterministic=True)
        cuda_act, _ = cuda_infer.predict(sample_obs, deterministic=True)
    venv.close()
    assert np.array_equal(expected_act, cpu_act)
    assert np.array_equal(expected_act, cuda_act)
    assert (
        getattr(cuda_infer.replay_buffer, "store_on_device", None),
        getattr(cuda_train.replay_buffer, "store_on_device", None),
    ) == (False, True)
