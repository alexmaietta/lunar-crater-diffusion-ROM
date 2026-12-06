"""Command line interface, installed as lunar-crater-rom.

    lunar-crater-rom degrade --s0 0.05 --tau 0.01 0.05 0.1 --out crater.npz
    lunar-crater-rom terrain --n 1000 --out terrain.npz --png terrain.png
"""

import argparse
from pathlib import Path

import numpy as np

from . import terrain
from .pretrained import degrade, load_rom


def save_png(path, image, cmap, extent):
    """Saves a 2D array as an image with matplotlib.

    Args:
        path: Output PNG path.
        image: Array indexed [iy, ix].
        cmap: Matplotlib colormap name.
        extent: Axis extent (x0, x1, y0, y1).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("--png needs matplotlib, install with pip install 'lunar-crater-rom[plot]'") from e
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, cmap=cmap, origin="lower", extent=extent)
    ax.set_axis_off()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def run_degrade(args):
    """Degrades one crater and saves its relief."""
    rom = load_rom(args.r)
    relief = degrade(args.s0, args.tau, rom=rom)
    np.savez_compressed(args.out, relief=relief, tau=np.array(args.tau), s0=args.s0, x=rom.grid.x)
    print(f"saved {args.out}, relief {relief.shape} in units of D, +x uphill")
    if args.png:
        save_png(args.png, relief[-1].T, "Greys_r", (-1, 1, -1, 1))


def run_terrain(args):
    """Builds the demo terrain and saves it."""
    rom = load_rom(args.r)
    out = terrain.generate(rom, rom.grid, n=args.n, seed=args.seed, fom_compare=args.fom)
    np.savez_compressed(args.out, r=args.r, **out)
    print("saved", args.out)
    if args.png:
        shade = terrain.hillshade(out["terrain"], terrain.DX)
        save_png(args.png, shade, "gray", (0, terrain.L, 0, terrain.L))


def main(argv=None):
    """Parses the command line and runs a subcommand.

    Args:
        argv: Arguments, defaulting to sys.argv[1:].
    """
    parser = argparse.ArgumentParser(prog="lunar-crater-rom", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("degrade", help="degrade one crater on a regional slope")
    p.add_argument("--s0", type=float, required=True, help="regional slope, trained on 0 to 0.1")
    p.add_argument("--tau", type=float, nargs="+", required=True, help="dimensionless ages")
    p.add_argument("--r", type=int, default=10, help="reduced dimension, at most 20")
    p.add_argument("--out", type=Path, default=Path("crater.npz"), help="output .npz")
    p.add_argument("--png", type=Path, help="also save the last relief as a PNG")
    p.set_defaults(func=run_degrade)

    p = sub.add_parser("terrain", help="stamp degraded craters into a 1 km synthetic DEM")
    p.add_argument("--n", type=int, default=1000, help="number of craters")
    p.add_argument("--seed", type=int, default=601, help="random seed")
    p.add_argument("--r", type=int, default=terrain.R, help="reduced dimension, at most 20")
    p.add_argument("--fom", action="store_true", help="also stamp with the FOM to compare, slow")
    p.add_argument("--out", type=Path, default=Path("terrain.npz"), help="output .npz")
    p.add_argument("--png", type=Path, help="also save a hillshade PNG")
    p.set_defaults(func=run_terrain)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
