"""Primary networks for the monotone experiment."""

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from nsv.nn.fnn import activation, net


class MonotoneModel(Module):
    """Scalar function ``[N] -> [N]`` around an ``mlp`` or ``siren`` (see :func:`nsv.nn.fnn.net`)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.f = net(in_channels=1, out_channels=1, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        return self.f(x.unsqueeze(-1)).squeeze(-1)


class MonotonicLinear(torch.nn.Linear):
    """Linear layer ``W+ act(x) + W- act(-x) + 2b`` with ``W+ = relu(W)``, ``W- = -relu(-W)``.

    Increasing in ``x`` for an increasing ``act`` (Sartor, Sinigaglia and Susto, ICML 2025).
    """

    def __init__(self, in_features: int, out_features: int, act: Module):
        super().__init__(in_features, out_features)
        self.act = act

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(self.act(x), self.weight.clamp(min=0.0), self.bias) + F.linear(
            self.act(-x), self.weight.clamp(max=0.0), self.bias
        )


class CMNN(Module):
    """Constrained monotonic network of :class:`MonotonicLinear` layers, increasing by construction.

    The first layer has the identity pre-activation, the others ``hidden_activation``, which must be
    increasing (e.g. ``'softplus'``, ``'selu'``); weights are Xavier uniform, biases zero.
    """

    def __init__(self, hidden_channels: list[int], hidden_activation: str):
        super().__init__()
        channels = [1, *hidden_channels, 1]
        act = activation(hidden_activation)
        layers = [
            MonotonicLinear(channels[i], channels[i + 1], torch.nn.Identity() if i == 0 else act)
            for i in range(len(channels) - 1)
        ]
        for layer in layers:
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        self.f = torch.nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.f(x.unsqueeze(-1)).squeeze(-1)
