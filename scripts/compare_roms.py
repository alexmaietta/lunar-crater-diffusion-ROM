"""Compares POD-Galerkin and POD-DEIM against the FOM on the test slopes.

Loads data/pod_basis.npz and data/fom_snapshots_test.npz and prints the
relative error, wall time and speedup of each ROM for a few (r, m).

Run from the repository root with
    uv run python scripts/compare_roms.py
"""

import time
from pathlib import Path

import numpy as np

from lunar_crater_rom.fom import Grid
from lunar_crater_rom.rom import DeimROM, GalerkinROM, relative_error

DATA = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    basis = np.load(DATA / "pod_basis.npz")
    test = np.load(DATA / "fom_snapshots_test.npz")
    grid = Grid.build(int(test["N"]))
    tau = test["tau"]
    V_all, U_all, x0 = basis["V"], basis["U"], basis["x0"]

    for r, m in ((10, 20), (20, 40), (40, 80)):
        roms = {"Galerkin": GalerkinROM(grid, V_all[:, :r], x0),
                "DEIM": DeimROM(grid, V_all[:, :r], x0, U_all[:, :m])}
        for name, rom in roms.items():
            for s0, X, t_fom in zip(test["mu"], test["X"], test["wall_time"]):
                t0 = time.perf_counter()
                Q = rom.solve(s0, tau)
                seconds = time.perf_counter() - t0
                err = relative_error(rom.lift(Q), X)
                print(f"r = {r:3d}  m = {m:3d}  {name:8s}  s0 = {s0:.3f}   error = {err:.2e}   "
                      f"{seconds:6.3f} s   speedup = {t_fom / seconds:6.1f}")
