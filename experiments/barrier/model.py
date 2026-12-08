"""Barrier certificate networks."""

import torch
from torch import Tensor
from torch.nn import Linear, Module, Sequential

from nsv.nn.fnn import siren


class Square(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.square()


ACTIVATIONS = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh, "softplus": torch.nn.Softplus, "square": Square}


class BarrierModel(Module):
    """Certificate ``h: [..., 2] -> [...]``.

    ``type='plain'`` is a residual free ``Linear -> act -> ... -> Linear`` stack, the form
    FOSSIL's symbolic verifier translates; ``type='siren'`` is a :func:`nsv.nn.fnn.siren`.

    Other Parameters
    ----------------
    hidden_activation : str
        ``relu``, ``tanh``, ``softplus`` or ``square``; required when ``type='plain'``.
    omega_0 : float
        Required when ``type='siren'``.
    """

    def __init__(self, type: str, hidden_channels: list[int], **kwargs):
        super().__init__()
        if type == "siren":
            self.f = siren(2, 1, hidden_channels, kwargs.pop("omega_0"))
            return
        act = ACTIVATIONS[kwargs.pop("hidden_activation")]
        widths = [2, *hidden_channels, 1]
        layers = []
        for i in range(len(widths) - 1):
            layers.append(Linear(widths[i], widths[i + 1]))
            if i < len(widths) - 2:
                layers.append(act())
        self.f = Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.f(x).squeeze(-1)
