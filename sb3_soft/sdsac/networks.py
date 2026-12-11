"""Actor and twin-critic network modules for SD-SAC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gymnasium import spaces
from stable_baselines3.common.distributions import (
    CategoricalDistribution,
    Distribution,
    MultiCategoricalDistribution,
)
from stable_baselines3.common.policies import BaseModel, BasePolicy
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    create_mlp,
)
from stable_baselines3.common.type_aliases import PyTorchObs
import torch as th
from torch import nn


def build_optimizer(
    optimizer_class: type[Any],
    params: Any,
    lr: float,
    optimizer_kwargs: Mapping[str, Any],
    device: th.device,
) -> th.optim.Optimizer:
    """Builds an optimizer, enabling CUDA fused kernels for Adam/AdamW."""
    kwargs = dict(optimizer_kwargs)
    if (
        device.type == "cuda"
        and optimizer_class in (th.optim.Adam, th.optim.AdamW)
        and "fused" not in kwargs
        and "foreach" not in kwargs
    ):
        kwargs["fused"] = True
    return optimizer_class(params, lr=lr, **kwargs)


class DiscreteActor(BasePolicy):
    """Categorical actor network for discrete-action SAC.

    Attributes:
        net_arch: Hidden layer sizes for the policy MLP.
        features_dim: Dimensionality of extracted features.
        activation_fn: Activation module class.
        latent_pi: Policy backbone MLP.
        action_dist: Categorical or MultiCategorical distribution helper.
        action_net: Linear projection from latent features to action logits.
    """

    action_space: spaces.Discrete | spaces.MultiDiscrete
    action_dist: CategoricalDistribution | MultiCategoricalDistribution

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Discrete | spaces.MultiDiscrete,
        net_arch: Sequence[int],
        features_extractor: nn.Module,
        features_dim: int,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
    ) -> None:
        super().__init__(
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
        )
        arch_list = list(net_arch)
        self.net_arch = arch_list
        self.features_dim = features_dim
        self.activation_fn = activation_fn

        latent_net = create_mlp(features_dim, -1, arch_list, activation_fn)
        self.latent_pi = nn.Sequential(*latent_net)
        last_layer_dim = arch_list[-1] if arch_list else features_dim

        if isinstance(action_space, spaces.Discrete):
            self.action_dist = CategoricalDistribution(int(action_space.n))
        elif isinstance(action_space, spaces.MultiDiscrete):
            self.action_dist = MultiCategoricalDistribution(
                list(action_space.nvec)
            )
        else:
            raise NotImplementedError(
                f"Unsupported action space for DiscreteActor: "
                f"{type(action_space)}"
            )
        self.action_net = self.action_dist.proba_distribution_net(
            latent_dim=last_layer_dim
        )

    def get_action_dist_params(self, obs: PyTorchObs) -> th.Tensor:
        """Computes raw action logits from observations."""
        features = self.extract_features(obs, self.features_extractor)
        return self.action_net(self.latent_pi(features))

    def _get_action_dist_from_latent(
        self, latent_pi: th.Tensor
    ) -> Distribution:
        action_logits = self.action_net(latent_pi)
        if isinstance(
            self.action_dist,
            (CategoricalDistribution, MultiCategoricalDistribution),
        ):
            return self.action_dist.proba_distribution(
                action_logits=action_logits
            )
        raise TypeError("Invalid action distribution.")

    def get_action_probs_from_features(
        self, features: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor]:
        """Computes action probabilities and log-probabilities from features."""
        logits = self.action_net(self.latent_pi(features))
        if isinstance(self.action_dist, CategoricalDistribution):
            log_probs = th.log_softmax(logits, dim=-1)
        elif isinstance(self.action_dist, MultiCategoricalDistribution):
            splits = th.split(logits, list(self.action_dist.action_dims), dim=1)
            log_probs = th.cat(
                [th.log_softmax(split, dim=-1) for split in splits], dim=1
            )
        else:
            raise TypeError("Invalid action distribution.")
        probs = th.exp(log_probs)
        # Clamp for numerical stability in entropy and loss computations.
        log_probs = th.clamp(log_probs, min=th.finfo(log_probs.dtype).min)
        return probs, log_probs

    def get_action_probs(
        self, obs: PyTorchObs, epsilon: float = 1e-8
    ) -> tuple[th.Tensor, th.Tensor]:
        """Computes action probabilities and log-probabilities from obs."""
        del epsilon
        features = self.extract_features(obs, self.features_extractor)
        return self.get_action_probs_from_features(features)

    def forward(
        self, obs: PyTorchObs, deterministic: bool = False
    ) -> th.Tensor:
        """Selects actions from observations."""
        return self.get_distribution(obs).get_actions(
            deterministic=deterministic
        )

    def get_distribution(self, obs: PyTorchObs) -> Distribution:
        """Returns the current policy distribution given observations."""
        features = super().extract_features(obs, self.features_extractor)
        return self._get_action_dist_from_latent(self.latent_pi(features))

    def _predict(
        self, observation: PyTorchObs, deterministic: bool = False
    ) -> th.Tensor:
        return self(observation, deterministic)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            {
                "net_arch": self.net_arch,
                "features_dim": self.features_dim,
                "activation_fn": self.activation_fn,
                "features_extractor": self.features_extractor,
            }
        )
        return data


class DiscreteCritic(BaseModel):
    """Twin Q-network critic for discrete-action SAC.

    Attributes:
        share_features_extractor: Whether features extractor is shared.
        n_critics: Number of Q-networks.
        q_networks: List of Q-value MLP modules.
    """

    features_extractor: BaseFeaturesExtractor

    def __init__(
        self,
        observation_space: spaces.Space[Any],
        action_space: spaces.Discrete | spaces.MultiDiscrete,
        net_arch: Sequence[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
        n_critics: int = 2,
        share_features_extractor: bool = True,
    ) -> None:
        super().__init__(
            observation_space,
            action_space,
            features_extractor=features_extractor,
            normalize_images=normalize_images,
        )
        if isinstance(action_space, spaces.MultiDiscrete):
            n_actions = int(sum(action_space.nvec))
        else:
            n_actions = int(action_space.n)
        arch_list = list(net_arch)
        self.share_features_extractor = share_features_extractor
        self.n_critics = n_critics
        self.q_networks: list[nn.Module] = []
        for idx in range(n_critics):
            q_net = nn.Sequential(
                *create_mlp(features_dim, n_actions, arch_list, activation_fn)
            )
            self.add_module(f"qf{idx}", q_net)
            self.q_networks.append(q_net)

    def forward_from_features(
        self, features: th.Tensor
    ) -> tuple[th.Tensor, ...]:
        """Computes Q-values for all actions from extracted features."""
        return tuple(q_net(features) for q_net in self.q_networks)

    def forward(self, obs: PyTorchObs) -> tuple[th.Tensor, ...]:
        """Computes Q-values for all actions from all critic networks."""
        with th.set_grad_enabled(not self.share_features_extractor):
            features = self.extract_features(obs, self.features_extractor)
        return self.forward_from_features(features)

    def q1_forward(self, obs: PyTorchObs) -> th.Tensor:
        """Computes Q-values using only the first critic network."""
        with th.no_grad():
            features = self.extract_features(obs, self.features_extractor)
        return self.q_networks[0](features)
