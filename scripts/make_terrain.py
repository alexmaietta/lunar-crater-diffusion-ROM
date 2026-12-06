"""Stamps degraded craters into the 1 km demo DEM of the report.

Builds a POD-DEIM ROM with r = terrain.R from data/pod_basis.npz and saves the
result of terrain.generate to data/terrain.npz. With --fom the same craters
are also stamped with the FOM for comparison, which takes about 45 minutes.

Run from the repository root with
    uv run python scripts/make_terrain.py --n 1000 --fom
"""

import argparse
from pathlib import Path

import numpy as np

from lunar_crater_rom import terrain
from lunar_crater_rom.fom import Grid
from lunar_crater_rom.rom import DeimROM

DATA = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000, help="number of craters")
    parser.add_argument("--seed", type=int, default=601, help="random seed")
    parser.add_argument("--fom", action="store_true", help="also stamp the same craters with the FOM")
    args = parser.parse_args()

    basis = np.load(DATA / "pod_basis.npz")
    grid = Grid.build(int(np.sqrt(basis["x0"].size)) + 2)
    r = terrain.R
    rom = DeimROM(grid, basis["V"][:, :r], basis["x0"], basis["U"][:, :2 * r])
    out = terrain.generate(rom, grid, n=args.n, seed=args.seed, fom_compare=args.fom)
    np.savez_compressed(DATA / "terrain.npz", r=r, **out)
    print("saved", DATA / "terrain.npz")
