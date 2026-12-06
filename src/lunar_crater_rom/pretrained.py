"""Pretrained POD basis shipped with the package.

data/basis.npz holds the first 20 state modes and 40 nonlinear modes of the
POD basis from the report, built from five training slopes s0 = 0, 0.025, ...,
0.1 on the N = 128 grid. That is enough for every POD-DEIM ROM with r <= 20
and m = 2 r, and r = 16 already keeps all but 1e-8 of the snapshot energy.
scripts/make_basis.py rebuilds it from new snapshots.
"""

import warnings
from functools import lru_cache
from importlib.resources import files

import numpy as np

from .fom import Grid
from .rom import DeimROM, GalerkinROM


@lru_cache(maxsize=1)
def load_basis():
    """Loads the shipped POD basis.

    Returns:
        Dict with the state basis V of shape (n, 20), the nonlinear basis U of
        shape (n, 40), the fresh crater x0, the state and nonlinear singular
        values S and SF, the grid size N, and the training slopes mu and output
        times tau.
    """
    with files(__package__).joinpath("data", "basis.npz").open("rb") as f, np.load(f) as data:
        return {k: data[k] for k in data.files}


def load_rom(r=10, m=None, galerkin=False):
    """Builds a ROM from the shipped basis.

    Args:
        r: Reduced dimension, at most 20.
        m: Number of DEIM nodes, at most 40. Defaults to 2 r.
        galerkin: If True, returns a POD-Galerkin ROM instead of POD-DEIM.

    Returns:
        A DeimROM, or a GalerkinROM if galerkin is True. Its grid attribute is
        the crater grid.

    Raises:
        ValueError: If r or m exceeds the shipped basis.
    """
    basis = load_basis()
    m = 2 * r if m is None else m
    if not 1 <= r <= basis["V"].shape[1]:
        raise ValueError(f"r must be between 1 and {basis['V'].shape[1]}, got {r}")
    grid = Grid.build(int(basis["N"]))
    V = basis["V"][:, :r]
    if galerkin:
        return GalerkinROM(grid, V, basis["x0"])
    if not r <= m <= basis["U"].shape[1]:
        raise ValueError(f"m must be between r and {basis['U'].shape[1]}, got {m}")
    return DeimROM(grid, V, basis["x0"], basis["U"][:, :m])


def degrade(s0, tau, r=10, rom=None):
    """Relief of a crater degraded to one or more ages on a regional slope.

    The relief is in units of the crater diameter D on the scaled grid
    [-1, 1]^2, with the rim at radius 1/2 and +x pointing uphill. Multiply by
    D to get meters, and see terrain.stamp to add it to a DEM.

    Args:
        s0: Regional slope, the tangent of the slope angle. The basis is
            trained on 0 <= s0 <= 0.1 and extrapolates outside it.
        tau: Dimensionless age kappa0 t / D^2, a scalar or a sequence.
        r: Reduced dimension of the POD-DEIM ROM, ignored if rom is given.
        rom: A ROM from load_rom to reuse across calls.

    Returns:
        Relief on every grid node, shape (N, N) for a scalar tau, or
        (len(tau), N, N) for a sequence.

    Raises:
        ValueError: If any tau is negative.
    """
    rom = load_rom(r) if rom is None else rom
    mu = load_basis()["mu"]
    if not mu.min() <= s0 <= mu.max():
        warnings.warn(f"s0 = {s0} is outside the training range [{mu.min()}, {mu.max()}]", stacklevel=2)
    scalar = np.ndim(tau) == 0
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    if np.any(tau < 0.0):
        raise ValueError("tau must be nonnegative")
    times = np.unique(np.concatenate([[0.0], tau]))
    X = rom.x0[:, None] if times.size == 1 else rom.lift(rom.solve(s0, times))
    relief = np.stack([rom.grid.to_full(X[:, np.searchsorted(times, t)]) for t in tau])
    return relief[0] if scalar else relief
