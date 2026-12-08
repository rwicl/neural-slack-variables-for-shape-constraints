"""Constraint drift of NSV against other methods trained at NSV's margin.

For every seed, NSV trains first and records its neural slack variable on the training points before
every step. Every arm of ``cfg.arms`` follows with the same seed and protocol, at a margin set by its
``margin``:

- ``replayed_min``: at step ``t`` a uniform margin, the minimum of NSV's ``eps + s`` before its step ``t``.

All runs record ``df/dx`` after every epoch; :func:`regenerate` then writes the drift figures and tail
statistics of every seed. Runs land in ``seed_<seed>/{nsv,<arm>,...}/``, each with the config it trained with.
"""

import os
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from torch import Tensor

from experiments.monotone.drift.regenerate import regenerate
from experiments.monotone.run import build, fit
from experiments.monotone.trajectory import Trajectory


class SlackTrajectory:
    """NSV's ``eps + s`` on the training points; row ``t`` is the slack before step ``t``.

    Used as a training callback, which runs after each epoch's single (full batch) step.
    """

    def __init__(self, problem, method, num_epochs: int):
        self.problem = problem
        self.method = method
        self.values = np.empty((num_epochs + 1, problem.num_points), dtype=np.float32)
        self.values[0] = self.slack()

    def slack(self) -> np.ndarray:
        with torch.no_grad():
            s = self.problem.evaluate(self.method.slack_net, TensorDict({"points": self.problem.points(None)}))["dfdx"]
        return self.method.eps["dfdx"] + s[:, 0].cpu().numpy()

    def __call__(self, epoch: int, model) -> dict:
        self.values[epoch + 1] = self.slack()
        return {}


class ReplayedMargin:
    """Training callback that sets the margin of step ``t`` to ``bound[t]`` before the step.

    Requires one step per epoch (full batch, fixed points) so that steps align with the recorded bound.
    """

    def __init__(self, method, bound: Tensor):
        self.method = method
        self.bound = bound
        method.eps = {"dfdx": bound[0]}

    def __call__(self, epoch: int, model) -> dict:
        self.method.eps = {"dfdx": self.bound[epoch + 1]}
        return {}


REPLAYS = {
    "replayed_min": (lambda slack: slack.amin(dim=1, keepdim=True).expand_as(slack), "replayed minimum of ../nsv/slack_trajectory.npz"),
}


def train(cfg: DictConfig, problem, model, method, run_dir: Path, record=None) -> None:
    """Fit and save the config, ``metrics.csv``, the ``df/dx`` trajectory and the model into ``run_dir``.

    ``record`` is an additional per epoch callback.
    """
    run_dir.mkdir(parents=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    trajectory = Trajectory(problem, cfg.trajectory_points, cfg.train.num_epochs)
    fit(cfg, problem, model, method, [trajectory] if record is None else [trajectory, record]).to_csv(run_dir / "metrics.csv", index=False)
    trajectory.save(run_dir)
    torch.save(model.state_dict(), run_dir / "model.pt")


def pair(cfg: DictConfig, seed: int, pair_dir: Path) -> None:
    torch.set_num_threads(1)
    protocol = OmegaConf.to_container(cfg.protocol)
    shared = {"seed": {"init": seed, "noise": seed}}
    nsv_arm = OmegaConf.to_container(cfg.nsv, resolve=True)

    nsv_cfg = OmegaConf.merge(protocol, nsv_arm, shared)
    problem, model, nsv = build(nsv_cfg)
    slack = SlackTrajectory(problem, nsv, nsv_cfg.train.num_epochs)
    train(nsv_cfg, problem, model, nsv, pair_dir / "nsv", slack)
    torch.save(nsv.slack_net.state_dict(), pair_dir / "nsv" / "slack_net.pt")
    np.savez_compressed(pair_dir / "nsv" / "slack_trajectory.npz", slack=slack.values)

    final = float(slack.values[-1].min())
    pointwise = torch.from_numpy(slack.values).unsqueeze(-1)
    for name, arm in OmegaConf.to_container(cfg.arms, resolve=True).items():
        arm_cfg = OmegaConf.merge(protocol, {"method": arm["method"]}, shared, {"method": {"eps": {"dfdx": final}}})
        problem, model, method = build(arm_cfg)
        replayed, label = REPLAYS[arm["margin"]]
        replay = ReplayedMargin(method, replayed(pointwise))
        train(OmegaConf.merge(arm_cfg, {"method": {"eps": {"dfdx": label}}}), problem, model, method, pair_dir / name, replay)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    Parallel(n_jobs=cfg.n_jobs)(delayed(pair)(cfg, seed, output_dir / f"seed_{seed}") for seed in cfg.seeds)
    regenerate(output_dir)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
