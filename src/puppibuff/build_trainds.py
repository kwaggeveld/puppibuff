from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import initial_noise, no_conditions

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

@dataclass
class Paths:
    """Array-like of shape (n_steps, N, n_channels) for lazy
    computation of each step xt on the path between x0 and x1"""

    x0: NDArray                         # (n_events, n_channels)
    x1: NDArray                         # (n_events, n_channels)
    ts: NDArray                         # (n_steps,)
    conditions: NDArray                 # (n_events, n_conditions), fixed in t

    @property
    def n_steps(self) -> int:
        return len(self.ts)

    def __getitem__(self, step: int) -> NDArray:
        t = self.ts[step]
        return t * self.x1 + (1. - t) * self.x0

def build_trainds(
        x1: NDArray, 
        n_steps: int, 
        x0: NDArray | None = None,
        rng: np.random.Generator | None = None,
        *,
        conditions: NDArray | None = None,
    ) -> tuple[Paths, NDArray]:
    """Draw noise x0 if not provided and build Paths from `x0` to `x1` with
    `n_steps` time steps, conditioned on per-event `conditions` if given.
    """
    if x0 is not None and x0.shape != x1.shape:
        raise ValueError(f"Expected x0 with shape { x1.shape }, got { x0.shape }")

    x0 = initial_noise(x1.shape, x0, rng)

    ts = np.linspace(0, 1, num = n_steps, dtype = np.float32)

    if conditions is None:
        conditions = no_conditions(len(x1))

    return Paths(x0, x1, ts, conditions), x1 - x0
