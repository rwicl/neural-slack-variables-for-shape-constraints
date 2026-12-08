"""Trained barrier runs."""

from pathlib import Path

import torch
from omegaconf import OmegaConf

from experiments.barrier.run import build


def load_run(run_dir: Path):
    """Config, problem, trained model and method of a finished run (on the CPU)."""
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    problem, model, method = build(cfg)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    if hasattr(method, "slack_net"):
        method.slack_net.load_state_dict(torch.load(run_dir / "slack_net.pt", weights_only=True))
    return cfg, problem, model, method
