"""Processed OptionMetrics index option surfaces, read from a data directory."""

import json
from bisect import bisect_left, bisect_right
from pathlib import Path

import torch
from tensordict import TensorDict
from torch.utils.data import Dataset


class IndexOptionDataset(Dataset):
    """Surfaces of one index, one TensorDict of out of the money quotes per market date.

    Parameters
    ----------
    data_dir : str
        Directory with one subdirectory per index, each holding ``manifest.json`` (the ``underlying``
        and the ordered ``snapshots`` with their date ``as_of`` and ``file``) and the snapshot files.
    underlying : str
        Index ticker, such as ``'SPX'``.
    start, end : str | None
        Inclusive ``YYYY-MM-DD`` bounds of the market dates; ``None`` leaves the side open.
    """

    def __init__(self, data_dir: str, underlying: str, start: str | None, end: str | None):
        manifests = {json.loads(p.read_text())["underlying"]: p for p in Path(data_dir).glob("*/manifest.json")}
        manifest = manifests[underlying]
        snapshots = json.loads(manifest.read_text())["snapshots"]
        dates = [snapshot["as_of"] for snapshot in snapshots]
        selected = snapshots[bisect_left(dates, start) if start else 0 : bisect_right(dates, end) if end else len(dates)]
        self.as_of = tuple(snapshot["as_of"] for snapshot in selected)
        self.paths = tuple(manifest.parent / snapshot["file"] for snapshot in selected)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> TensorDict:
        return TensorDict(torch.load(self.paths[index], weights_only=False))
