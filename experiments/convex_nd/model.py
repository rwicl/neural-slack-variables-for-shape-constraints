"""Primary networks for the convex experiment."""

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, ModuleList
from torch.nn.utils import parametrize

from nsv.nn.fnn import net


class ConvexModel(Module):
    """Scalar function ``[N, d] -> [N]`` around an ``mlp`` or ``siren`` (see :func:`nsv.nn.fnn.net`)."""

    def __init__(self, dim: int, **kwargs):
        super().__init__()
        self.f = net(in_channels=dim, out_channels=1, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        return self.f(x).squeeze(-1)


class SoftplusWeight(Module):
    def forward(self, w: Tensor) -> Tensor:
        return F.softplus(w)


def _positive(linear: Linear) -> Linear:
    parametrize.register_parametrization(linear, "weight", SoftplusWeight())
    return linear


class ICNN(Module):
    """Input convex network (Amos et al., 2017): convex in ``x`` by construction.

    ``z_1 = act(W_0 x)``, ``z_{k+1} = act(softplus(U_k) z_k + W_k x)``,
    ``f = softplus(U_L) z_L + W_L x`` with softplus activations.
    The initialization keeps the positive weights small (softplus of negative means).
    """

    def __init__(self, dim: int, hidden_channels: list[int]):
        super().__init__()
        self.first = Linear(dim, hidden_channels[0])
        self.hidden = ModuleList()
        self.skip = ModuleList()
        for n_in, n_out in zip(hidden_channels[:-1], hidden_channels[1:]):
            self.hidden.append(_positive(Linear(n_in, n_out, bias=False)))
            self.skip.append(Linear(dim, n_out))
        self.out_hidden = _positive(Linear(hidden_channels[-1], 1, bias=False))
        self.out_skip = Linear(dim, 1)
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(self.first.weight, gain=0.5)
            torch.nn.init.zeros_(self.first.bias)
            for hidden, skip in zip(self.hidden, self.skip):
                hidden.parametrizations.weight.original.normal_(mean=-3.0, std=hidden.in_features**-0.5)
                torch.nn.init.xavier_uniform_(skip.weight, gain=0.1)
                torch.nn.init.constant_(skip.bias, -0.05)
            self.out_hidden.parametrizations.weight.original.normal_(mean=-4.0, std=self.out_hidden.in_features**-0.5)
            torch.nn.init.xavier_uniform_(self.out_skip.weight, gain=0.05)
            torch.nn.init.constant_(self.out_skip.bias, -1.0)

    def forward(self, x: Tensor) -> Tensor:
        z = F.softplus(self.first(x))
        for hidden, skip in zip(self.hidden, self.skip):
            z = F.softplus(hidden(z) + skip(x))
        return (self.out_hidden(z) + self.out_skip(x)).squeeze(-1)
