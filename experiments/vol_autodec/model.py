"""Transformer autodecoder of implied volatility surfaces with slicewise Asyren decoders."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, ModuleDict, ModuleList, MultiheadAttention, Parameter

from experiments.vol_autodec.prior import MaternGPPrior, SliceCodebook, transform_tte
from nsv.nn.fnn import Sine, mlp


class FiLMLayer(Module):
    """Bias free linear layer modulated by ``gamma(cond) * z + beta(cond)``, then activated.

    ``(gamma, beta)`` come from a GELU MLP of the condition; ``gamma`` passes through a sigmoid
    times ``scale``, a learnable scale that the layers of one network share (see :class:`Asyren`).
    """

    def __init__(self, in_channels: int, out_channels: int, cond_channels: int, hidden_channels: list[int], act: Module | None):
        super().__init__()
        self.linear = Linear(in_channels, out_channels, bias=False)
        self.film = mlp(cond_channels, 2 * out_channels, hidden_channels)
        self.act = act

    def forward(self, x: Tensor, cond: Tensor, scale: Tensor) -> Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        z = gamma.sigmoid() * scale * self.linear(x) + beta
        return z if self.act is None else self.act(z)


class Asyren(Module):
    """Slice decoder ``(params, t, k) -> [..., out_channels]`` on the normalized log-moneyness ``k / sqrt(t)``.

    Layers are FiLM conditioned on the slice parameters, with activations tanh, ``sin(omega_0 x)``,
    then ``sin(30 x)``, and ``output`` on the last layer (tanh and ``output`` with one hidden layer).
    The first layer is Xavier initialized, the second as a SIREN first layer and the others as SIREN
    hidden layers with frequency 30. All layers share one learnable modulation scale, initially 2,
    so an untrained modulation is close to the identity.

    Parameters
    ----------
    cond_channels : int
        Slice parameter channels.
    out_channels : int
        Output channels.
    hidden_channels : list[int]
        Hidden widths.
    omega_0 : float
        Frequency of the first sine layer.
    film_hidden_channels : list[int]
        Hidden widths of the modulation MLPs.
    output : Module | None
        Output activation.
    """

    def __init__(self, cond_channels, out_channels, hidden_channels, omega_0, film_hidden_channels, output):
        super().__init__()
        channels = [1, *hidden_channels, out_channels]
        n = len(channels) - 1
        acts = [torch.nn.Tanh(), output] if n == 2 else [torch.nn.Tanh(), Sine(omega_0)] + [Sine(30.0)] * (n - 3) + [output]
        self.scale = Parameter(torch.tensor(2.0))
        self.layers = ModuleList(
            [FiLMLayer(channels[i], channels[i + 1], cond_channels, film_hidden_channels, acts[i]) for i in range(n)]
        )
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                w = layer.linear.weight
                if i == 0:
                    torch.nn.init.xavier_uniform_(w)
                else:
                    bound = 1.0 / w.shape[1] if i == 1 else math.sqrt(6.0 / w.shape[1]) / 30.0
                    w.uniform_(-bound, bound)

    def forward(self, params: Tensor, time_to_expiry: Tensor, log_moneyness: Tensor) -> Tensor:
        x = (log_moneyness / time_to_expiry.sqrt()).unsqueeze(-1)
        for layer in self.layers:
            x = layer(x, params, self.scale)
        return x

    def init_output(self, value: float) -> None:
        """Set the output before its activation to the constant ``value`` through the last FiLM shift."""
        last = self.layers[-1]
        head = last.film[-1].linear
        out = last.linear.out_features
        with torch.no_grad():
            last.linear.weight.zero_()
            head.weight.zero_()
            head.bias[:out].zero_()
            head.bias[out:].fill_(value)


class Exp(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.exp()


class AttentionBlock(Module):
    """Pre-normalized (RMSNorm) self attention and GELU feedforward block."""

    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        self.norm_attn = torch.nn.RMSNorm(channels)
        self.norm_fnn = torch.nn.RMSNorm(channels)
        self.self_attn = MultiheadAttention(channels, num_heads, batch_first=True)
        self.linear1 = Linear(channels, 4 * channels)
        self.linear2 = Linear(4 * channels, channels)

    def forward(self, x: Tensor, key_padding_mask: Tensor, attn_mask: Tensor) -> Tensor:
        h = self.norm_attn(x)
        x = x + self.self_attn(h, h, h, key_padding_mask=key_padding_mask, attn_mask=attn_mask, need_weights=False)[0]
        return x + self.linear2(F.gelu(self.linear1(self.norm_fnn(x))))


def _gelu_mlp(in_channels: int, out_channels: int, hidden_channels: list[int]) -> torch.nn.Sequential:
    layers = []
    for width in hidden_channels:
        layers += [Linear(in_channels, width), torch.nn.GELU()]
        in_channels = width
    return torch.nn.Sequential(*layers, Linear(in_channels, out_channels))


class SliceTransformer(Module):
    """Causal transformer over the slices of a surface, from latent codes to decoder parameters.

    Slices are keyed by Fourier features of :func:`~experiments.vol_autodec.prior.transform_tte`;
    padded slices (NaN expiries) are masked.
    """

    def __init__(self, channels, num_layers, num_fourier_features, num_heads, value_channels, lifting_hidden_channels, projection_hidden_channels):
        super().__init__()
        width = num_heads * value_channels
        self.register_buffer("B", torch.randn(1, num_fourier_features))
        self.fourier_proj = Linear(2 * num_fourier_features, width)
        self.lifting = _gelu_mlp(channels, width, lifting_hidden_channels)
        self.norm_value = torch.nn.RMSNorm(width)
        self.norm_out = torch.nn.RMSNorm(width)
        self.projection = _gelu_mlp(width, channels, projection_hidden_channels)
        self.encoder = ModuleList([AttentionBlock(width, num_heads) for _ in range(num_layers)])

    def forward(self, latent: Tensor, slice_times: Tensor) -> Tensor:
        """``latent: [B, S, D]`` and NaN padded ``slice_times: [B, S, 1]`` to parameters ``[B, S, D]``."""
        is_valid = ~slice_times.isnan()
        latent = torch.where(is_valid, latent, 0.0)
        phase = 2 * math.pi * (transform_tte(slice_times.nan_to_num(nan=1.0)) @ self.B)
        x = self.norm_value(self.lifting(latent)) + self.fourier_proj(torch.cat([phase.sin(), phase.cos()], dim=-1))
        num_slices = x.shape[-2]
        causal = torch.triu(torch.ones(num_slices, num_slices, dtype=torch.bool, device=x.device), diagonal=1)
        for block in self.encoder:
            x = block(x, ~is_valid.squeeze(-1), causal)
        return self.projection(self.norm_out(x))


class AutoDecoder(Module):
    """Autodecoder of implied volatility surfaces.

    Every training surface has a Gaussian posterior over per slice latent codes (one codebook per
    dataset); a slice transformer maps codes to slice parameters, and an :class:`Asyren` decoder
    maps parameters, expiry and log-moneyness to the implied volatility.

    Parameters
    ----------
    slice_times : dict[str, Tensor]
        Per codebook NaN padded expiries ``[N, max_slices, 1]`` of its surfaces.
    max_slices, latent_channels : int
        Codebook shape.
    init_alpha : float
        Codebook initialization, see :class:`~experiments.vol_autodec.prior.SliceCodebook`.
    transformer : dict
        :class:`SliceTransformer` options besides the channels.
    vol : dict
        ``hidden_channels``, ``omega_0`` and ``film_hidden_channels`` of the volatility decoder.
    gp_prior : dict
        :class:`~experiments.vol_autodec.prior.MaternGPPrior` options.
    """

    def __init__(self, slice_times: dict[str, Tensor], max_slices: int, latent_channels: int, init_alpha: float, transformer: dict, vol: dict, gp_prior: dict):
        super().__init__()
        self.max_slices = max_slices
        self.latent_channels = latent_channels
        self.gp_prior = MaternGPPrior(**gp_prior)
        self.codebooks = ModuleDict({
            key: SliceCodebook(
                t.shape[0], max_slices, latent_channels, init_alpha, t, self.gp_prior.lengthscale, self.gp_prior.variance,
            )
            for key, t in slice_times.items()
        })
        self.transformer = SliceTransformer(latent_channels, **transformer)
        self.vol_decoder = Asyren(latent_channels, 1, output=Exp(), **vol)

    def posterior(self, codebook_ids: Tensor, sample_ids: Tensor, slice_times: Tensor, deterministic: bool) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Slice parameters of a posterior draw (the mean when ``deterministic``), with the posterior mean and precision factor."""
        positions, mus, diagonals, uppers = [], [], [], []
        for i, codebook in enumerate(self.codebooks.values()):
            selected = torch.nonzero(codebook_ids == i).flatten()
            if selected.numel() == 0:
                continue
            mu, (diagonal, upper) = codebook.variational_params(sample_ids[selected])
            positions.append(selected)
            mus.append(mu)
            diagonals.append(diagonal)
            uppers.append(upper)
        order = torch.cat(positions).argsort()
        mu = torch.cat(mus)[order]
        factor = (torch.cat(diagonals)[order], torch.cat(uppers)[order])
        latent = SliceCodebook.reparameterize(mu, factor, slice_times, deterministic=deterministic)
        return self.transformer(latent, slice_times), mu, factor

    def decode_nodes(self, params: Tensor, time_to_expiry: Tensor, log_moneyness: Tensor) -> Tensor:
        """Implied volatility at slice nodes; the arguments broadcast (``params`` with a trailing channel axis)."""
        return self.vol_decoder(params, time_to_expiry, log_moneyness).squeeze(-1)

    def kl_divergence(self, mu: Tensor, factor: tuple[Tensor, Tensor], slice_times: Tensor) -> Tensor:
        """Mean over surfaces of the GP KL divergence per valid slice."""
        per_surface = self.gp_prior.kl_divergence(mu, factor, slice_times)
        return (per_surface / (~slice_times.squeeze(-1).isnan()).sum(-1)).mean()

    def param_groups(self) -> dict[str, list[Parameter]]:
        """Parameters by optimizer group: ``transformer``, ``decoder``, ``codes`` and ``gp``."""
        return {
            "transformer": list(self.transformer.parameters()),
            "decoder": list(self.vol_decoder.parameters()),
            "codes": list(self.codebooks.parameters()),
            "gp": list(self.gp_prior.parameters()),
        }
