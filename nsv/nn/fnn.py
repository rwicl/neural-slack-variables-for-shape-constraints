"""Feedforward networks: MLP, SIREN and the positive output map."""

import math

import torch
from torch import Tensor
from torch.nn import Linear, Module, Sequential


def activation(name: str) -> Module:
    """Look up a ``torch.nn`` activation by case insensitive name (``'softplus'``, ``'GELU'``)."""
    names = {key.lower(): key for key in vars(torch.nn)}
    return getattr(torch.nn, names[name.lower()])()


class Layer(Module):
    """Linear layer followed by an optional activation and residual.

    With ``residual=True`` the output is ``(act(z) + z) / sqrt(2)`` for the pre-activation ``z``;
    every hidden to hidden layer of :class:`FNN` has this residual.
    """

    def __init__(self, linear: Linear, act: Module | None, residual: bool):
        super().__init__()
        self.linear = linear
        self.act = act
        self.residual = residual

    def forward(self, x: Tensor) -> Tensor:
        z = self.linear(x)
        if self.act is None:
            return z
        if self.residual:
            return (self.act(z) + z) / math.sqrt(2.0)
        return self.act(z)


class FNN(Sequential):
    """Feedforward network of :class:`Layer` with a linear output layer.

    Parameters
    ----------
    in_channels, out_channels : int
        Input and output widths.
    hidden_channels : list[int]
        Hidden widths.
    hidden_activation : Module
        Activation of the hidden to hidden layers.
    input_activation : Module
        Activation of the first layer.

    Notes
    -----
    The first layer has no residual, the output layer no activation.
    Layers are built in order, so a fixed seed gives a fixed initialization.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: list[int],
        hidden_activation: Module,
        input_activation: Module,
    ):
        channels = [in_channels, *hidden_channels, out_channels]
        n = len(channels) - 1
        layers = []
        for i in range(n):
            act = None if i == n - 1 else input_activation if i == 0 else hidden_activation
            layers.append(Layer(Linear(channels[i], channels[i + 1]), act, 0 < i < n - 1))
        super().__init__(*layers)

    def init_output(self, value: float) -> None:
        """Set the output to the constant ``value`` by zeroing the last weight."""
        last = self[-1].linear
        with torch.no_grad():
            last.weight.zero_()
            last.bias.fill_(value)


def mlp(
    in_channels: int,
    out_channels: int,
    hidden_channels: list[int],
    hidden_activation: str = "gelu",
) -> FNN:
    """MLP with the same activation on every hidden layer."""
    return FNN(
        in_channels,
        out_channels,
        hidden_channels,
        activation(hidden_activation),
        activation(hidden_activation),
    )


class Sine(Module):
    def __init__(self, omega_0: float):
        super().__init__()
        self.omega_0 = omega_0

    def forward(self, x: Tensor) -> Tensor:
        return torch.sin(self.omega_0 * x)


def siren(
    in_channels: int,
    out_channels: int,
    hidden_channels: list[int],
    omega_0: float,
) -> FNN:
    """SIREN (Sitzmann et al., 2020) with first layer frequency ``omega_0`` and hidden frequency 30.

    Weights and biases are uniform in ``[-1/n, 1/n]`` for the first layer and
    ``[-sqrt(6/n)/30, sqrt(6/n)/30]`` for the others, with ``n`` the fan in.
    """
    hidden_omega_0 = 30.0
    net = FNN(in_channels, out_channels, hidden_channels, Sine(hidden_omega_0), Sine(omega_0))
    with torch.no_grad():
        for i, layer in enumerate(net):
            n = layer.linear.in_features
            bound = 1.0 / n if i == 0 else math.sqrt(6.0 / n) / hidden_omega_0
            layer.linear.weight.uniform_(-bound, bound)
            layer.linear.bias.uniform_(-bound, bound)
    return net


POSITIVE_MAPS = {"exp": torch.exp, "square": torch.square, "abs": torch.abs}


class PositiveOutput(Module):
    """Positive output map ``s = map(raw)`` with ``map`` in ``exp``, ``square``, ``abs``."""

    def __init__(self, map: str):
        super().__init__()
        self.map = map

    def forward(self, raw: Tensor) -> Tensor:
        return POSITIVE_MAPS[self.map](raw)

    def extra_repr(self) -> str:
        return self.map


NETS = {"plain": mlp, "siren": siren}


def net(type: str, in_channels: int, out_channels: int, raw_init: float | None = None, **kwargs) -> FNN:
    """An ``mlp`` (``type='plain'``) or ``siren``.

    Parameters
    ----------
    type : str
        ``'plain'`` or ``'siren'``.
    in_channels, out_channels : int
        Input and output widths.
    raw_init : float | None, optional
        Constant initial output (default: ``None`` keeps the random initialization).

    Other Parameters
    ----------------
    **kwargs
        Passed to :func:`mlp` or :func:`siren`.
    """
    body = NETS[type](in_channels, out_channels, **kwargs)
    if raw_init is not None:
        body.init_output(raw_init)
    return body


def positive_net(output: str, **kwargs) -> Sequential:
    """:func:`net` followed by :class:`PositiveOutput` with map ``output``, for neural slack variables."""
    return Sequential(net(**kwargs), PositiveOutput(output))
