"""Trained convex runs."""

from pathlib import Path

import torch
from omegaconf import OmegaConf

from experiments.convex_nd.problem import target
from experiments.convex_nd.run import build


def load_run(run_dir: Path):
    """Config, target (on the CPU), problem, trained model and method of a finished run (on its device)."""
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    problem, model, method = build(cfg)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    if hasattr(method, "slack_net"):
        method.slack_net.load_state_dict(torch.load(run_dir / "slack_net.pt", weights_only=True))
    p = cfg.problem
    return cfg, target(p.num_pieces, p.dim, p.mu, p.eps, cfg.seed.target), problem, model, method
