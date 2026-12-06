"""Generates FOM snapshot data for the crater degradation ROM.

Runs the FOM for a set of training and test regional slopes s0 and
saves one compressed .npz file per set in data/. The steepest fresh wall has
slope 3 d/D + s0, and keeping it below the angle of repose of lunar regolith
bounds the training slopes to s0 <= tan(35 deg) - 3 d/D = S0_MAX, about 0.10.
The test slopes lie between the training slopes, plus s0 = 0.12 just beyond
the bound to probe extrapolation. Each file holds

    X          state snapshots, shape (n_mu, n, n_t)
    F          nonlinear right side f(x; s0) at every snapshot, same shape as X
    x0         fresh crater initial state, shape (n,)
    tau        output times, shape (n_t,)
    mu         regional slopes s0, shape (n_mu,)
    wall_time  FOM solve time per run in seconds, shape (n_mu,)
    x_pts      node coordinates along one side, shape (N,)
    y_pts      same as x_pts
    N, dx      nodes per side and node spacing
    Sc, n_exp  flux law constants
    depth, rim, r_ejecta  fresh profile constants
    rtol, atol solver tolerances

with n = (N - 2)^2 interior unknowns ordered as grid.to_interior. The
snapshot matrix for POD is X.transpose(1, 0, 2).reshape(n, -1).

Run from the repository root with
    uv run python scripts/make_snapshots.py
"""

from pathlib import Path

import numpy as np

from lunar_crater_rom.fom import (DEPTH, N_EXP, R_EJECTA, REPOSE_DEG, RIM, SC_DEG, crater_depth,
                                  initial_condition, rhs, run_fom)

DATA = Path(__file__).resolve().parent.parent / "data"
N = 128
TAU_MAX = 0.4
N_TAU = 80
RTOL, ATOL = 1e-6, 1e-8
S0_MAX = np.tan(np.radians(REPOSE_DEG)) - 3.0 * DEPTH
S0_TRAIN = np.linspace(0.0, np.floor(100 * S0_MAX) / 100, 5)
S0_TEST = np.array([0.0125, 0.0625, 0.0875, 0.12])


def generate(s0_values):
    """Runs the FOM at every regional slope and collects the snapshots.

    Args:
        s0_values: Regional slopes to run, shape (n_mu,).

    Returns:
        A dict of arrays ready for np.savez_compressed, with the keys listed
        in the module docstring.
    """
    X, F, wall_time = [], [], []
    for s0 in s0_values:
        grid, tau, Y, seconds = run_fom(s0, N, TAU_MAX, N_TAU, rtol=RTOL, atol=ATOL)
        X.append(Y)
        F.append(np.column_stack([rhs(Y[:, k], grid, s0) for k in range(Y.shape[1])]))
        wall_time.append(seconds)
        print(f"s0 = {s0:.3f}   {seconds:5.1f} s   final depth = {crater_depth(Y[:, -1]):.4f}")
    return {
        "X": np.stack(X),
        "F": np.stack(F),
        "x0": initial_condition(grid),
        "tau": tau,
        "mu": np.asarray(s0_values, dtype=float),
        "wall_time": np.array(wall_time),
        "x_pts": grid.x,
        "y_pts": grid.x,
        "N": grid.N,
        "dx": grid.dx,
        "Sc": SC_DEG,
        "n_exp": N_EXP,
        "depth": DEPTH,
        "rim": RIM,
        "r_ejecta": R_EJECTA,
        "rtol": RTOL,
        "atol": ATOL,
    }


def save(name, data):
    """Saves one snapshot set to data/<name>.npz.

    Args:
        name: File name without extension.
        data: Dict of arrays from generate.

    Returns:
        Path of the saved file.
    """
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{name}.npz"
    np.savez_compressed(path, **data)
    print(f"saved {path}   X {data['X'].shape}   {path.stat().st_size / 1e6:.1f} MB")
    return path


if __name__ == "__main__":
    for name, s0_values in (("fom_snapshots_train", S0_TRAIN), ("fom_snapshots_test", S0_TEST)):
        save(name, generate(s0_values))
