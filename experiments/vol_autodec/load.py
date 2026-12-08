"""Trained volatility autodecoder runs."""

from pathlib import Path

import torch
from omegaconf import OmegaConf

from experiments.vol_autodec.run import build


def load_run(run_dir: Path, overrides: list[str]):
    """Config, datasets, problem, final model and method of a finished run.

    ``overrides`` (``key=value`` dotlist) are merged into the saved config before building, e.g. the device
    or the problem's ``spread_beta``. The final checkpoint exists only once training finished, so loading an
    unfinished run fails here.
    """
    cfg = OmegaConf.merge(OmegaConf.load(run_dir / ".hydra" / "config.yaml"), OmegaConf.from_dotlist(overrides))
    datasets, model, problem, method = build(cfg)
    checkpoint = run_dir / "checkpoints" / f"epoch_{cfg.train.num_epochs:04d}"
    model.load_state_dict(torch.load(checkpoint / "model.pt", map_location=cfg.device, weights_only=True))
    for key in ("slack_net", "multiplier_net"):
        if hasattr(method, key):
            getattr(method, key).load_state_dict(torch.load(checkpoint / f"{key}.pt", map_location=cfg.device, weights_only=True))
    return cfg, datasets, problem, model, method
