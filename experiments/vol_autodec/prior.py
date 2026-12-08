"""Structured slice-code posterior and Matérn GP prior."""

import torch
from torch import Tensor
from torch.nn import Module, Parameter


def transform_tte(time_to_expiry: Tensor) -> Tensor:
    """Map expiry to the common transformer and GP coordinate."""
    return time_to_expiry.log() / 2.0


def build_upper_banded_precision_factor(
    precision_factor_diagonals: tuple[Tensor, ...],
    slice_times: Tensor,
) -> Tensor:
    """Build dense upper-banded posterior precision factors.

    Parameters
    ----------
    precision_factor_diagonals : tuple[Tensor, ...]
        Main log diagonal ``[B, K, D]`` followed by raw upper diagonals.
    slice_times : Tensor
        NaN-padded slice times ``[B, K, 1]``.

    Returns
    -------
    Tensor
        Upper-banded factors ``[B, D, K, K]``.
    """
    log_diag, *upper_diags = precision_factor_diagonals
    valid = ~slice_times.squeeze(-1).isnan()

    log_diag = torch.where(
        valid.unsqueeze(-1),
        log_diag,
        torch.zeros_like(log_diag),
    )
    factor = torch.diag_embed(log_diag.exp().transpose(-1, -2))

    for offset, upper_diag in enumerate(upper_diags, start=1):
        if upper_diag.shape[-2] == 0:
            continue
        connected = valid[..., :-offset] & valid[..., offset:]
        upper_diag = torch.where(
            connected.unsqueeze(-1),
            upper_diag,
            torch.zeros_like(upper_diag),
        )
        factor = factor + torch.diag_embed(
            upper_diag.transpose(-1, -2),
            offset=offset,
        )

    return factor


def _initialize_gp(
    num_surfaces: int,
    max_slices: int,
    latent_channels: int,
    init_alpha: float,
    slice_times: Tensor,
    lengthscale: Tensor,
    variance: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    valid = ~slice_times.squeeze(-1).isnan()
    coords = transform_tte(slice_times.nan_to_num(nan=1.0)).squeeze(-1)
    lengthscale = lengthscale.detach().to(coords)
    variance = variance.detach().to(coords)
    alpha = coords.new_tensor(init_alpha)

    connected = valid[..., :-1] & valid[..., 1:]
    rho = torch.exp(
        -(coords[..., 1:] - coords[..., :-1]).abs() / lengthscale,
    )
    innovation_precision_sqrt = (
        variance * (1.0 - rho.square())
    ).rsqrt()

    precision_diag = torch.ones_like(coords)
    precision_diag[..., :-1] = torch.where(
        connected,
        innovation_precision_sqrt,
        precision_diag[..., :-1],
    )
    has_next = torch.zeros_like(valid)
    has_next[..., :-1] = valid[..., 1:]
    last_valid = valid & ~has_next
    precision_diag = torch.where(
        last_valid,
        variance.rsqrt(),
        precision_diag,
    )
    precision_upper_diag = torch.where(
        connected,
        -rho * innovation_precision_sqrt,
        torch.zeros_like(rho),
    )

    log_precision_diag = precision_diag.log().unsqueeze(-1).expand(
        num_surfaces,
        max_slices,
        latent_channels,
    ).clone()
    precision_upper_diag = precision_upper_diag.unsqueeze(-1).expand(
        num_surfaces,
        max_slices - 1,
        latent_channels,
    ).clone()

    factor = build_upper_banded_precision_factor(
        (log_precision_diag, precision_upper_diag),
        slice_times,
    )
    eps = torch.randn(
        num_surfaces,
        latent_channels,
        max_slices,
        1,
        device=slice_times.device,
        dtype=slice_times.dtype,
    )
    sample = torch.linalg.solve_triangular(
        factor,
        eps,
        upper=True,
    ).squeeze(-1).transpose(-1, -2)
    mu = alpha.sqrt() * sample
    mu = torch.where(valid.unsqueeze(-1), mu, torch.zeros_like(mu))

    posterior_precision_scale = (1.0 - alpha).rsqrt()
    log_precision_diag = (
        log_precision_diag + posterior_precision_scale.log()
    )
    precision_upper_diag = (
        posterior_precision_scale * precision_upper_diag
    )
    return mu, log_precision_diag, precision_upper_diag


class SliceCodebook(Module):
    """Upper-bidiagonal Gaussian posteriors over fixed width slice codes.

    Initialized from the Matérn-1/2 prior: the means are prior draws scaled by ``sqrt(init_alpha)``
    and the posterior precisions are the prior precision scaled by ``1 / (1 - init_alpha)``.

    Parameters
    ----------
    num_surfaces : int
        Number of surface posteriors.
    max_slices : int
        Padded width of every latent path.
    latent_channels : int
        Number of independent latent channels.
    init_alpha : float
        Fraction of the prior variance allocated to the initial means.
    slice_times : Tensor
        NaN padded ``[num_surfaces, max_slices, 1]`` expiries.
    lengthscale, variance : Tensor
        Matérn-1/2 hyperparameters.
    """

    def __init__(self, num_surfaces: int, max_slices: int, latent_channels: int, init_alpha: float, slice_times: Tensor, lengthscale: Tensor, variance: Tensor):
        super().__init__()
        self.max_slices = max_slices
        self.latent_channels = latent_channels
        mu, log_precision_diag, precision_upper_diag = _initialize_gp(
            num_surfaces, max_slices, latent_channels, init_alpha, slice_times, lengthscale, variance,
        )
        self.mu = Parameter(mu)
        self.log_precision_diag = Parameter(log_precision_diag)
        self.precision_upper_diag = Parameter(precision_upper_diag)

    def __len__(self) -> int:
        return self.mu.shape[0]

    def variational_params(
        self,
        code_indices: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Look up full ``max_slices`` posterior parameters."""
        mu = self.mu[code_indices]
        diagonals = (
            self.log_precision_diag[code_indices],
            self.precision_upper_diag[code_indices],
        )
        return mu, diagonals

    @staticmethod
    def reparameterize(
        mu: Tensor,
        precision_factor_diagonals: tuple[Tensor, ...],
        slice_times: Tensor,
        deterministic: bool = False,
    ) -> Tensor:
        """Sample slice codes using the upper-banded precision factor."""
        valid = ~slice_times.squeeze(-1).isnan()
        mu = torch.where(valid.unsqueeze(-1), mu, torch.zeros_like(mu))
        if deterministic:
            return mu
        factor = build_upper_banded_precision_factor(
            precision_factor_diagonals,
            slice_times,
        )
        eps = torch.randn_like(mu).transpose(-1, -2).unsqueeze(-1)
        sample = torch.linalg.solve_triangular(
            factor,
            eps,
            upper=True,
        ).squeeze(-1)
        latent = mu + sample.transpose(-1, -2)
        return torch.where(valid.unsqueeze(-1), latent, torch.zeros_like(latent))


def matern12_cov(
    coords: Tensor,
    lengthscale: float | Tensor,
    variance: float | Tensor,
) -> Tensor:
    """Evaluate a Matérn-1/2 covariance matrix on one coordinate vector."""
    lengthscale = coords.new_tensor(lengthscale).squeeze()
    variance = coords.new_tensor(variance).squeeze()
    distance = (coords.unsqueeze(-1) - coords.unsqueeze(-2)).pow(2).sqrt()
    return variance * torch.exp(-distance / lengthscale)


def sample_z_matern_prior(
    slice_times: Tensor,
    lengthscale: float | Tensor,
    variance: float | Tensor,
    latent_channels: int,
    jitter: float = 1e-5,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample channel-last slice codes from a Matérn-1/2 GP."""
    coords = transform_tte(slice_times).squeeze(-1)
    size, = coords.shape
    covariance = matern12_cov(coords, lengthscale, variance)
    covariance = covariance + jitter * torch.eye(
        size,
        device=covariance.device,
        dtype=covariance.dtype,
    )
    cholesky = torch.linalg.cholesky(covariance)
    samples = []
    for _ in range(latent_channels):
        eps = torch.randn(
            size,
            device=cholesky.device,
            dtype=cholesky.dtype,
            generator=generator,
        )
        samples.append(cholesky @ eps)
    return torch.stack(samples, dim=-1)


class MaternGPPrior(Module):
    """Learnable Matérn-1/2 prior in log-square-root expiry coordinates."""

    def __init__(
        self,
        lengthscale: float = 0.5,
        variance: float = 0.5,
        jitter: float = 1e-5,
        learn_hyperparams: bool = True,
    ) -> None:
        super().__init__()
        self.jitter = jitter
        log_lengthscale = torch.tensor(lengthscale).log()
        log_variance = torch.tensor(variance).log()
        if learn_hyperparams:
            self.log_lengthscale = Parameter(log_lengthscale)
            self.log_variance = Parameter(log_variance)
        else:
            self.register_buffer("log_lengthscale", log_lengthscale)
            self.register_buffer("log_variance", log_variance)

    @property
    def lengthscale(self) -> Tensor:
        return self.log_lengthscale.exp()

    @property
    def variance(self) -> Tensor:
        return self.log_variance.exp()

    def _build_kernel(self, coords: Tensor, mask: Tensor) -> Tensor:
        distance = (coords.unsqueeze(-1) - coords.unsqueeze(-2)).abs()
        kernel = self.variance * torch.exp(-distance / self.lengthscale)
        kernel = kernel * (mask.unsqueeze(-1) * mask.unsqueeze(-2))
        diagonal = torch.where(
            mask,
            torch.full_like(coords, self.jitter),
            torch.ones_like(coords),
        )
        return kernel + torch.diag_embed(diagonal)

    def unwhiten(self, whitened: Tensor, slice_times: Tensor) -> Tensor:
        """Codes ``L w`` ``[B, K, D]`` of whitened codes ``w`` ``[B, K, D]``, with ``L L^T`` the kernel of each channel.

        ``0.5 |w|^2`` is then the quadratic term of the prior's negative log density, the term of
        :meth:`kl_divergence` that depends on the codes. Padded slices have a unit kernel diagonal.
        """
        mask = ~slice_times.squeeze(-1).isnan()
        coords = transform_tte(slice_times.nan_to_num(nan=1.0)).squeeze(-1)
        return torch.linalg.cholesky(self._build_kernel(coords, mask)) @ whitened

    def kl_divergence(
        self,
        mu: Tensor,
        precision_factor_diagonals: tuple[Tensor, ...],
        slice_times: Tensor,
    ) -> Tensor:
        """Evaluate ``KL(q || p)`` per surface."""
        batch_size, num_slices, latent_channels = mu.shape
        mask = ~slice_times.squeeze(-1).isnan()
        coords = transform_tte(slice_times.nan_to_num(nan=1.0)).squeeze(-1)
        mu = torch.where(mask.unsqueeze(-1), mu, torch.zeros_like(mu))

        kernel = self._build_kernel(coords, mask)
        cholesky = torch.linalg.cholesky(kernel)
        kernel_inv_mu = torch.cholesky_solve(mu.to(cholesky.dtype), cholesky)
        quadratic = (mu * kernel_inv_mu).sum(dim=(-1, -2))

        identity = torch.eye(
            num_slices,
            device=cholesky.device,
            dtype=cholesky.dtype,
        ).expand(batch_size, -1, -1)
        kernel_inv = torch.cholesky_solve(identity, cholesky)

        precision_factor = build_upper_banded_precision_factor(
            precision_factor_diagonals,
            slice_times,
        ).to(cholesky.dtype)
        channel_identity = identity.unsqueeze(1).expand(
            batch_size,
            latent_channels,
            -1,
            -1,
        )
        factor_inv = torch.linalg.solve_triangular(
            precision_factor,
            channel_identity,
            upper=True,
        )
        covariance = factor_inv @ factor_inv.transpose(-1, -2)
        trace = (
            kernel_inv.unsqueeze(1) * covariance
        ).sum(dim=(-1, -2)).sum(dim=-1)

        log_det_kernel = (
            latent_channels
            * 2.0
            * cholesky.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        )
        log_det_precision = (
            2.0
            * precision_factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=(-1, -2))
        )
        event_dim = mu.new_full(
            (batch_size,),
            latent_channels * num_slices,
        )
        return 0.5 * (
            trace
            + quadratic
            + log_det_kernel
            + log_det_precision
            - event_dim
        )

    def sample(
        self,
        slice_times: Tensor,
        latent_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample codes on an explicit expiry grid."""
        return sample_z_matern_prior(
            slice_times,
            lengthscale=self.lengthscale,
            variance=self.variance,
            latent_channels=latent_channels,
            jitter=self.jitter,
            generator=generator,
        )
