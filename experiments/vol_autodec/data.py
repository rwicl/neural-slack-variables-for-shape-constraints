"""Surface datasets and NaN padded slice batches."""

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.utils.data import ConcatDataset, Dataset, Subset

from experiments.vol_autodec.dataset import IndexOptionDataset

FIELDS = (
    "log_moneyness",
    "strike",
    "bid",
    "ask",
    "mid",
    "time_to_expiry",
    "underlying_forward",
    "discount_factor",
    "implied_volatility_mid",
    "implied_volatility_bid",
    "implied_volatility_ask",
    "vega_mid",
    "vega_bid",
    "vega_ask",
)


class DomainFilter(Dataset):
    """Keep the observations with expiry in ``(t_min, t_max)``.

    With ``keep_enclosing_slices`` the closest expiries at or beyond either bound are kept too,
    so that interpolation in expiry covers the whole domain; without, the bounds are inclusive.
    """

    def __init__(self, inner: Dataset, t_min: float, t_max: float, keep_enclosing_slices: bool):
        self.inner = inner
        self.t_min = t_min
        self.t_max = t_max
        self.keep_enclosing_slices = keep_enclosing_slices

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> TensorDict:
        sample = self.inner[index]
        t = sample["time_to_expiry"]
        if self.keep_enclosing_slices:
            mask = (t > self.t_min) & (t < self.t_max)
            if (t <= self.t_min).any():
                mask |= t == t[t <= self.t_min].max()
            if (t >= self.t_max).any():
                mask |= t == t[t >= self.t_max].min()
        else:
            mask = (t >= self.t_min) & (t <= self.t_max)
        filtered = sample.clone()
        for key, value in sample.items():
            if isinstance(value, Tensor):
                filtered[key] = value[mask]
        return filtered


class Reflected(Dataset):
    """Surfaces with negated log-moneyness, a data augmentation."""

    def __init__(self, inner: Dataset):
        self.inner = inner

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> TensorDict:
        sample = self.inner[index]
        sample["log_moneyness"] = -sample["log_moneyness"]
        return sample


class Tagged(Dataset):
    """Surfaces tagged with their codebook and index within it."""

    def __init__(self, inner: Dataset, codebook_id: int):
        self.inner = inner
        self.codebook_id = codebook_id

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int) -> tuple[TensorDict, int, int]:
        return self.inner[index], self.codebook_id, index


def build_datasets(data_dir: str, specs: dict, t_min: float, t_max: float, keep_enclosing_slices: bool, reflect: bool) -> dict[str, Dataset]:
    """Datasets keyed by name, followed by their reflections ``<name>_reflected`` when ``reflect``.

    Each spec has ``underlying``, ``start``, ``end`` and ``indices``, the ``range`` arguments of the
    selected snapshots or ``None`` for all of them.
    """
    datasets = {}
    for key, spec in specs.items():
        dataset = IndexOptionDataset(data_dir, spec["underlying"], spec["start"], spec["end"])
        if spec["indices"] is not None:
            dataset = Subset(dataset, list(range(*spec["indices"])))
        datasets[key] = DomainFilter(dataset, t_min, t_max, keep_enclosing_slices)
    if reflect:
        datasets |= {f"{key}_reflected": Reflected(dataset) for key, dataset in list(datasets.items())}
    return datasets


def tagged(datasets: dict[str, Dataset]) -> Dataset:
    """Concatenation of the datasets, each surface tagged with the position of its dataset as codebook id."""
    return ConcatDataset([Tagged(dataset, i) for i, dataset in enumerate(datasets.values())])


def slice_times(dataset: Dataset, max_slices: int) -> Tensor:
    """NaN padded sorted expiries ``[N, max_slices, 1]`` of every surface."""
    out = torch.full((len(dataset), max_slices, 1), float("nan"))
    for i in range(len(dataset)):
        t = torch.unique(dataset[i]["time_to_expiry"], sorted=True)
        out[i, : t.shape[0], 0] = t
    return out


class Collator:
    """Collate tagged surfaces into a NaN padded batch.

    Observation fields have shape ``[B, N, max_slices]`` with ``N`` the largest slice size rounded up
    to a multiple of ``k_bucket``, strikes sorted within a slice; ``slice_times`` is ``[B, max_slices, 1]``.
    """

    def __init__(self, max_slices: int, k_bucket: int):
        self.max_slices = max_slices
        self.k_bucket = k_bucket

    def __call__(self, samples: list[tuple[TensorDict, int, int]]) -> TensorDict:
        slice_index, strike_index, uniques = [], [], []
        size = 1
        for sample, _, _ in samples:
            t, index = torch.unique(sample["time_to_expiry"], sorted=True, return_inverse=True)
            position = torch.empty_like(index)
            for s in range(t.shape[0]):
                mask = index == s
                position[mask] = torch.argsort(torch.argsort(sample["log_moneyness"][mask], stable=True))
                size = max(size, int(mask.sum()))
            slice_index.append(index)
            strike_index.append(position)
            uniques.append(t)
        size = -(-size // self.k_bucket) * self.k_bucket
        batch_size = len(samples)
        out = {f: torch.full((batch_size, size, self.max_slices), float("nan")) for f in FIELDS}
        times = torch.full((batch_size, self.max_slices, 1), float("nan"))
        for b, (sample, _, _) in enumerate(samples):
            times[b, : uniques[b].shape[0], 0] = uniques[b]
            for f in FIELDS:
                out[f][b, strike_index[b], slice_index[b]] = sample[f].to(torch.float32)
        batch = TensorDict(out, batch_size=[batch_size])
        batch["slice_times"] = times
        batch["codebook_id"] = torch.tensor([c for _, c, _ in samples])
        batch["sample_id"] = torch.tensor([i for _, _, i in samples])
        return batch
