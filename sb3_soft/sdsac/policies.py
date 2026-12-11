"""Policies for Stable Discrete Soft Actor-Critic (SD-SAC)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gymnasium import spaces
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    NatureCNN,
    get_actor_critic_arch,
)
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule
import torch as th
from torch import nn

from sb3_soft.sdsac.networks import (
    DiscreteActor,
    DiscreteCritic,
    build_optimizer,
)

__all__ = [
    "CnnPolicy",
    "DiscreteActor",
    "DiscreteCritic",
    "MlpPolicy",
    "MultiInputPolicy",
    "SDSACPolicy",
]


def _normalize_net_arch(
    net_arch: Sequence[int] | Mapping[str, Sequence[int]] | None,
) -> list[int] | dict[str, list[int]]:
    """Converts abstract net_arch specifications to concrete SB3 containers."""
    if net_arch is None:
        return [256, 256]
    if isinstance(net_arch, Mapping):
        return {key: list(val) for key, val in net_arch.items()}
    return list(net_arch)


class SDSACPolicy(BasePolicy):
    """Policy container holding the discrete actor and twin Q-critics.

    Attributes:
        actor: Discrete categorical actor network.
        critic: Online twin Q-critic network.
        critic_target: Target twin Q-critic network.
        net_arch: Resolved network architecture specification.
        activation_fn: Activation module class.
        share_features_extractor: Whether actor and critic share features.
    """

    actor: DiscreteActor
    critic: DiscreteCritic
    critic_target: DiscreteCritic

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Discrete | spaces.MultiDiscrete,
        lr_schedule: Schedule,
        net_arch: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        features_extractor_class: type[
            BaseFeaturesExtractor
        ] = FlattenExtractor,
        features_extractor_kwargs: Mapping[str, Any] | None = None,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Mapping[str, Any] | None = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
    ) -> None:
        fe_kwargs = (
            dict(features_extractor_kwargs)
            if features_extractor_kwargs is not None
            else None
        )
        opt_kwargs = (
            dict(optimizer_kwargs) if optimizer_kwargs is not None else None
        )
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            fe_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=opt_kwargs,
            normalize_images=normalize_images,
        )
        resolved_arch = _normalize_net_arch(net_arch)
        actor_arch, critic_arch = get_actor_critic_arch(resolved_arch)

        self.net_arch = resolved_arch
        self.activation_fn = activation_fn
        self.net_args: dict[str, Any] = {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "net_arch": actor_arch,
            "activation_fn": self.activation_fn,
            "normalize_images": normalize_images,
        }
        self.actor_kwargs: dict[str, Any] = self.net_args.copy()
        self.critic_kwargs: dict[str, Any] = {
            **self.net_args,
            "n_critics": n_critics,
            "net_arch": critic_arch,
            "share_features_extractor": share_features_extractor,
        }
        self.share_features_extractor = share_features_extractor
        self._build(lr_schedule)

    def _build(self, lr_schedule: Schedule) -> None:
        self.actor = self.make_actor()
        self.actor.optimizer = build_optimizer(
            self.optimizer_class,
            self.actor.parameters(),
            lr=lr_schedule(1),
            optimizer_kwargs=self.optimizer_kwargs,
            device=self.device,
        )
        if self.share_features_extractor:
            self.critic = self.make_critic(
                features_extractor=self.actor.features_extractor
            )
            # Exclude shared features extractor from critic updates.
            critic_params = [
                param
                for name, param in self.critic.named_parameters()
                if "features_extractor" not in name
            ]
        else:
            self.critic = self.make_critic(features_extractor=None)
            critic_params = list(self.critic.parameters())

        # Target critic keeps its own features extractor in eval mode.
        self.critic_target = self.make_critic(features_extractor=None)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic.optimizer = build_optimizer(
            self.optimizer_class,
            critic_params,
            lr=lr_schedule(1),
            optimizer_kwargs=self.optimizer_kwargs,
            device=self.device,
        )
        self.critic_target.set_training_mode(False)

    def make_actor(
        self, features_extractor: BaseFeaturesExtractor | None = None
    ) -> DiscreteActor:
        """Instantiates the discrete actor module on the policy device."""
        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs, features_extractor
        )
        return DiscreteActor(**actor_kwargs).to(self.device)

    def make_critic(
        self, features_extractor: BaseFeaturesExtractor | None = None
    ) -> DiscreteCritic:
        """Instantiates the discrete twin-critic module on the policy device."""
        critic_kwargs = self._update_features_extractor(
            self.critic_kwargs, features_extractor
        )
        return DiscreteCritic(**critic_kwargs).to(self.device)

    def forward(
        self, obs: PyTorchObs, deterministic: bool = False
    ) -> th.Tensor:
        """Selects actions using the actor network."""
        return self._predict(obs, deterministic=deterministic)

    def _predict(
        self, observation: PyTorchObs, deterministic: bool = False
    ) -> th.Tensor:
        return self.actor(observation, deterministic)

    def evaluate_actions(
        self, obs: PyTorchObs, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        """Evaluates Q-values, log-probabilities, and entropy for actions."""
        distribution = self.get_distribution(obs)
        q_all = th.stack(self.critic(obs), dim=0).mean(dim=0)
        if isinstance(self.action_space, spaces.MultiDiscrete):
            nvec = list(self.action_space.nvec)
            act_idx = actions.long()
            q_splits = th.split(q_all, nvec, dim=1)
            q_gathered = th.stack(
                [
                    th.gather(q_s, 1, act_idx[:, i : i + 1])
                    for i, q_s in enumerate(q_splits)
                ],
                dim=1,
            ).sum(dim=1)
            return (
                q_gathered,
                distribution.log_prob(act_idx),
                distribution.entropy(),
            )

        act_idx = actions.long().reshape(-1)
        values = th.gather(q_all, dim=1, index=act_idx.unsqueeze(-1))
        return values, distribution.log_prob(act_idx), distribution.entropy()

    def get_distribution(self, obs: PyTorchObs) -> Distribution:
        """Returns the current actor distribution given observations."""
        return self.actor.get_distribution(obs)

    def predict_values(self, obs: PyTorchObs) -> th.Tensor:
        """Estimates state values V(s) under the current policy."""
        probs, _ = self.actor.get_action_probs(obs)
        q_all = th.stack(self.critic(obs), dim=0).mean(dim=0)
        # Factored sub-action probs and Q align across Discrete and Multi.
        return (probs * q_all).sum(dim=1, keepdim=True)

    def set_training_mode(self, mode: bool) -> None:
        """Switches actor, critic, and policy container training mode."""
        self.actor.set_training_mode(mode)
        self.critic.set_training_mode(mode)
        self.training = mode

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            {
                "net_arch": self.net_arch,
                "activation_fn": self.net_args["activation_fn"],
                "n_critics": self.critic_kwargs["n_critics"],
                "lr_schedule": self._dummy_schedule,
                "optimizer_class": self.optimizer_class,
                "optimizer_kwargs": self.optimizer_kwargs,
                "features_extractor_class": self.features_extractor_class,
                "features_extractor_kwargs": self.features_extractor_kwargs,
                "share_features_extractor": self.share_features_extractor,
            }
        )
        return data


MlpPolicy = SDSACPolicy


class CnnPolicy(SDSACPolicy):
    """SD-SAC policy using NatureCNN for image observations."""

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Discrete,
        lr_schedule: Schedule,
        net_arch: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        features_extractor_class: type[BaseFeaturesExtractor] = NatureCNN,
        features_extractor_kwargs: Mapping[str, Any] | None = None,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Mapping[str, Any] | None = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
    ) -> None:
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )


class MultiInputPolicy(SDSACPolicy):
    """SD-SAC policy using CombinedExtractor for dictionary observations."""

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Discrete | spaces.MultiDiscrete,
        lr_schedule: Schedule,
        net_arch: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        features_extractor_class: type[
            BaseFeaturesExtractor
        ] = CombinedExtractor,
        features_extractor_kwargs: Mapping[str, Any] | None = None,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Mapping[str, Any] | None = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
    ) -> None:
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            features_extractor_class,
            features_extractor_kwargs,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            n_critics,
            share_features_extractor,
        )
