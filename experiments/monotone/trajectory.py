"""Per epoch derivative profiles of monotone runs."""

from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict


class Trajectory:
    """Record ``df/dx`` after every epoch on a fixed lattice of the constraint domain.

    Used as the training callback; :meth:`save` writes ``dfdx_trajectory.npz`` with ``epochs``,
    ``x`` and ``dfdx`` (epochs by points).
    """

    def __init__(self, problem, num_points: int, num_epochs: int):
        self.problem = problem
        self.x = torch.linspace(problem.lo, problem.hi, num_points, device=problem.grid.device).unsqueeze(-1)
        self.values = np.empty((num_epochs, num_points), dtype=np.float32)

    def __call__(self, epoch: int, model) -> dict:
        with torch.no_grad():
            c = self.problem.constraints(model, TensorDict({"points": TensorDict({"dfdx": self.x.clone()})}))
        self.values[epoch] = c["dfdx"][:, 0].cpu().numpy()
        return {}

    def save(self, run_dir: Path) -> None:
        np.savez_compressed(
            run_dir / "dfdx_trajectory.npz",
            epochs=np.arange(len(self.values)),
            x=self.x[:, 0].cpu().numpy(),
            dfdx=self.values,
        )


def load(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Epochs, lattice and ``dfdx: [epochs, points]`` of a recorded run."""
    with np.load(run_dir / "dfdx_trajectory.npz") as data:
        return data["epochs"], data["x"], data["dfdx"]
