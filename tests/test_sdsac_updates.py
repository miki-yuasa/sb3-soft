from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
import torch as th

from sb3_soft import SDSAC


def test_global_target_update_interval_and_diagnostic_metrics() -> None:
    venv = DummyVecEnv([lambda: gym.make("CartPole-v1")] * 2)
    model = SDSAC(
        "MlpPolicy",
        venv,
        buffer_size=128,
        learning_starts=100,
        batch_size=16,
        tau=0.5,
        target_update_interval=5,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
        seed=11,
    )
    model.learn(total_timesteps=32)

    updated: list[bool] = []
    for _ in range(6):
        prev = [p.detach().clone() for p in model.critic_target.parameters()]
        model.train(gradient_steps=2, batch_size=16)
        changed = any(
            not th.equal(p_old, p_new)
            for p_old, p_new in zip(
                prev, model.critic_target.parameters(), strict=True
            )
        )
        updated.append(changed)

    logged = model.logger.name_to_value
    pol_ent = logged.get("train/policy_entropy")
    q_dis = logged.get("train/q_disagreement")
    venv.close()

    assert updated == [True, False, True, False, False, True]
    assert (
        pol_ent is not None
        and q_dis is not None
        and bool(np.isfinite(pol_ent))
        and pol_ent >= 0.0
        and bool(np.isfinite(q_dis))
        and q_dis >= 0.0
    )
