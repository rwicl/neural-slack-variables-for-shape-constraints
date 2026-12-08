"""Constraint weights."""

import torch
from tensordict import TensorDict

from nsv.violations import min_c


class Constant:
    """Constant constraint weight."""

    def __init__(self, value: float):
        self.value = value

    def observe(self, c: TensorDict) -> None:
        pass

    def step(self, epoch: int) -> None:
        pass


class _Ramp:
    """Adaptive weight driven by the epoch minimum of the constraint profiles the method enforces.

    The method calls :meth:`observe` with its profile every step and :meth:`step` at the end of
    the epoch, which reads and resets the epoch minimum.
    """

    epoch_min = None

    def observe(self, c: TensorDict) -> None:
        m = min_c(c)
        self.epoch_min = m if self.epoch_min is None else torch.minimum(self.epoch_min, m)

    def _pop_epoch_min(self) -> float:
        epoch_min, self.epoch_min = float(self.epoch_min), None
        return epoch_min


class Plateau(_Ramp):
    """Multiply the weight by ``factor`` when the epoch level violation stops improving.

    Parameters
    ----------
    value : float
        Initial weight.
    factor : float
        Growth factor.
    patience : int
        Epochs without relative improvement ``threshold`` tolerated before growing.
    threshold : float
        Relative improvement of the violation that resets the patience.
    tolerance : float
        Violations ``-min c <= tolerance`` count as feasible.
    weight_max : float
        Cap on the weight.
    active_epochs : int
        The weight is frozen from this epoch on.
    """

    def __init__(
        self,
        value: float,
        factor: float,
        patience: int,
        threshold: float,
        tolerance: float,
        weight_max: float,
        active_epochs: int,
    ):
        self.value = value
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.tolerance = tolerance
        self.weight_max = weight_max
        self.active_epochs = active_epochs
        self.best = None
        self.bad_epochs = 0

    def step(self, epoch: int) -> None:
        raw = -self._pop_epoch_min()
        if epoch + 1 >= self.active_epochs:
            return
        violation = max(raw - min(self.tolerance, 0.0), 0.0)
        if raw <= self.tolerance:
            if self.best is None or violation < self.best:
                self.best = violation
            self.bad_epochs = 0
            return
        if self.best is None or violation < self.best * (1.0 - self.threshold):
            self.best = violation
            self.bad_epochs = 0
            return
        self.bad_epochs += 1
        if self.bad_epochs > self.patience:
            self.bad_epochs = 0
            self.value = min(self.value * self.factor, self.weight_max)


class Andreani(_Ramp):
    """Multiply the weight by ``factor`` whenever the epoch level violation ``relu(-min c)``
    fails to shrink below ``tau`` times its previous value (Andreani et al., 2008).

    Parameters
    ----------
    value : float
        Initial weight.
    factor : float
        Growth factor.
    tau : float
        Required contraction of the violation.
    weight_max : float
        Cap on the weight.
    active_epochs : int
        The weight is frozen from this epoch on.
    """

    def __init__(self, value: float, factor: float, tau: float, weight_max: float, active_epochs: int):
        self.value = value
        self.factor = factor
        self.tau = tau
        self.weight_max = weight_max
        self.active_epochs = active_epochs
        self.previous = None

    def step(self, epoch: int) -> None:
        violation = max(-self._pop_epoch_min(), 0.0)
        if epoch + 1 >= self.active_epochs:
            return
        if self.previous is not None and violation > self.tau * self.previous:
            self.value = min(self.value * self.factor, self.weight_max)
        self.previous = violation


class Cooldown(_Ramp):
    """Multiply the weight by ``factor`` once ``patience`` epochs have passed since the last growth
    (or the start) and an epoch since then had a violation ``min c < 0``.

    Parameters
    ----------
    value : float
        Initial weight.
    factor : float
        Growth factor.
    patience : int
        Epochs after a growth before the next one.
    weight_max : float
        Cap on the weight.
    active_epochs : int
        The weight is frozen from this epoch on.
    """

    def __init__(self, value: float, factor: float, patience: int, weight_max: float, active_epochs: int):
        self.value = value
        self.factor = factor
        self.patience = patience
        self.weight_max = weight_max
        self.active_epochs = active_epochs
        self.epochs = 0
        self.violated = False

    def step(self, epoch: int) -> None:
        violated = self._pop_epoch_min() < 0
        if epoch + 1 >= self.active_epochs:
            return
        self.violated |= violated
        self.epochs += 1
        if self.epochs >= self.patience and self.violated:
            self.value = min(self.value * self.factor, self.weight_max)
            self.epochs = 0
            self.violated = False


RAMPS = {"plateau": Plateau, "andreani": Andreani, "cooldown": Cooldown}


def weight(spec: float | dict) -> Constant | Plateau | Andreani | Cooldown:
    """Build a constraint weight: a number is a :class:`Constant`, a mapping ``{ramp, **kwargs}``
    the ramp ``RAMPS[ramp](**kwargs)``."""
    if not isinstance(spec, dict):
        return Constant(float(spec))
    spec = dict(spec)
    return RAMPS[spec.pop("ramp")](**spec)
