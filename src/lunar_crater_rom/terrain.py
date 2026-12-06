"""Stamps degraded craters into a 1 km synthetic DEM with the POD-DEIM ROM.

The base DEM is a Gaussian hill with fractal roughness on top, so craters land
on regional slopes from near 0 on the flat ground and hilltop up to about 0.1
on the flanks. Each crater gets a diameter, position and dimensionless age
tau, its regional slope s0 and uphill direction theta are fitted from the base
DEM, and the ROM degrades it to its own tau at its own s0. The relief is then
rotated so +x points uphill, scaled by D and added to the terrain, oldest
crater first.

DEM arrays are indexed [iy, ix] with pixel centers at ((ix + 1/2) dx,
(iy + 1/2) dx), so the lower left corner of the DEM is the origin. generate
builds the 1 km demo terrain of the report, and make_terrain stamps a catalog
into any DEM on that kind of grid.
"""

import time

import numpy as np
from scipy.ndimage import map_coordinates

from . import fom
from .fom import Grid

L = 1000.0
DX = 1.0
HILL_A = 50.0
HILL_SIGMA = 310.0
KAPPA0 = 5.2
D_MIN = 10.0
D_MAX = 200.0
SFD_SLOPE = -3.0
TAU_MAX = 0.4
TAU_VIS = 0.1
HURST = 0.8
ROUGH_SLOPE_DEG = 2.0
S0_MAX = 0.1
R = 10


def fractal_roughness(n, rng):
    """Periodic fractal surface with Hurst exponent HURST.

    Builds random phases with spectral amplitude |k|^-(HURST + 1) and scales
    the result so its RMS slope at the pixel scale is ROUGH_SLOPE_DEG.

    Args:
        n: Pixels per side.
        rng: NumPy random generator.

    Returns:
        Elevation in meters, shape (n, n).
    """
    k = np.fft.fftfreq(n, DX)
    K = np.hypot(*np.meshgrid(k, k))
    K[0, 0] = np.inf
    z = np.real(np.fft.ifft2(K ** (-(HURST + 1)) * np.exp(2j * np.pi * rng.random((n, n)))))
    gy, gx = np.gradient(z, DX)
    return z * np.tan(np.radians(ROUGH_SLOPE_DEG)) / np.sqrt(np.mean(gx**2 + gy**2))


def base_dem(rng):
    """Gaussian hill centered on the DEM plus fractal roughness.

    Args:
        rng: NumPy random generator.

    Returns:
        A tuple (X, Y, z) of the x and y coordinates and the elevation in
        meters, each of shape (ny, nx), indexed [iy, ix].
    """
    x = np.arange(0.0, L, DX) + DX / 2
    X, Y = np.meshgrid(x, x, indexing="xy")
    r2 = (X - L / 2) ** 2 + (Y - L / 2) ** 2
    hill = HILL_A * np.exp(-r2 / (2 * HILL_SIGMA**2))
    return X, Y, hill + fractal_roughness(x.size, rng)


def sample_catalog(n, rng):
    """Samples a catalog of craters that are still visible.

    Diameters follow a production distribution with cumulative slope
    SFD_SLOPE, weighted by how long each size stays visible, which is
    proportional to D^2. Each crater's age is uniform over its visible life
    TAU_VIS D^2 / KAPPA0, so tau is uniform on [0, TAU_VIS].

    Args:
        n: Number of craters.
        rng: NumPy random generator.

    Returns:
        Dict with arrays D, xc, yc, tau and age, in meters, tau and Myr.
    """
    a = -SFD_SLOPE - 1.0
    lo, hi = D_MIN ** (-(a - 1)), D_MAX ** (-(a - 1))
    D = (lo - rng.uniform(size=n) * (lo - hi)) ** (-1.0 / (a - 1))
    tau = rng.uniform(0.0, TAU_VIS, size=n)
    return {
        "D": D,
        "xc": rng.uniform(0.0, L, size=n),
        "yc": rng.uniform(0.0, L, size=n),
        "tau": tau,
        "age": tau * D**2 / KAPPA0,
    }


def window(cx, cy, half, shape, dx=DX):
    """Index ranges of the DEM pixels within half of a point.

    Args:
        cx: x coordinate of the point in meters.
        cy: y coordinate of the point in meters.
        half: Half width of the window in meters.
        shape: Shape of the DEM.
        dx: Pixel size in meters.

    Returns:
        A tuple (i0, i1, j0, j1) of row and column ranges.
    """
    i0, i1 = int(max((cy - half) / dx, 0)), int(min(np.ceil((cy + half) / dx), shape[0]))
    j0, j1 = int(max((cx - half) / dx, 0)), int(min(np.ceil((cx + half) / dx), shape[1]))
    return i0, i1, j0, j1


def regional_slope(z, X, Y, cx, cy, radius, dx=DX):
    """Least-squares plane fitted to the DEM over a disk.

    Args:
        z: DEM elevation.
        X: x coordinates of the DEM.
        Y: y coordinates of the DEM.
        cx: x coordinate of the disk center.
        cy: y coordinate of the disk center.
        radius: Disk radius in meters.
        dx: Pixel size in meters.

    Returns:
        A tuple (s0, theta) of the plane slope and its uphill direction in
        radians from +x.
    """
    i0, i1, j0, j1 = window(cx, cy, radius, z.shape, dx)
    dx, dy = X[i0:i1, j0:j1] - cx, Y[i0:i1, j0:j1] - cy
    disk = dx**2 + dy**2 <= radius**2
    A = np.column_stack([dx[disk], dy[disk], np.ones(disk.sum())])
    a, b, _ = np.linalg.lstsq(A, z[i0:i1, j0:j1][disk], rcond=None)[0]
    return np.hypot(a, b), np.arctan2(b, a)


class FomModel:
    """Wraps the FOM with the solve and lift interface of the ROMs.

    Attributes:
        grid: The crater grid.
    """

    def __init__(self, grid):
        """Stores the grid.

        Args:
            grid: The crater grid.
        """
        self.grid = grid

    def solve(self, s0, tau):
        """Integrates the FOM from the fresh crater.

        Args:
            s0: Regional slope.
            tau: Increasing output times, starting at 0.

        Returns:
            Full states, shape (n, len(tau)).
        """
        return fom.solve(self.grid, s0, tau)

    def lift(self, X):
        """Returns the full states unchanged.

        Args:
            X: Full states, shape (n, k).

        Returns:
            X.
        """
        return X


def crater_relief(model, grid, s0, tau):
    """Relief of one crater degraded to tau on a regional slope s0.

    Args:
        model: DeimROM, GalerkinROM or FomModel.
        grid: The crater grid.
        s0: Regional slope.
        tau: Dimensionless age.

    Returns:
        Relief in units of D on every crater grid node, shape (N, N).
    """
    if tau <= 0.0:
        return grid.to_full(fom.initial_condition(grid))
    x = model.lift(model.solve(s0, np.array([0.0, tau])))[:, -1]
    return grid.to_full(x)


def stamp(z, X, Y, U, grid, D, cx, cy, theta, dx=DX):
    """Adds one crater relief to the DEM in place.

    The crater grid has +x pointing uphill, so each DEM offset is divided by
    D and rotated by -theta into the crater frame, where U is sampled by
    bilinear interpolation and scaled by D.

    Args:
        z: DEM elevation, changed in place.
        X: x coordinates of the DEM.
        Y: y coordinates of the DEM.
        U: Crater relief in units of D, shape (N, N).
        grid: The crater grid.
        D: Crater diameter in meters.
        cx: x coordinate of the crater center.
        cy: y coordinate of the crater center.
        theta: Uphill direction in radians from +x.
        dx: Pixel size in meters.
    """
    i0, i1, j0, j1 = window(cx, cy, np.sqrt(2.0) * D, z.shape, dx)
    dx, dy = (X[i0:i1, j0:j1] - cx) / D, (Y[i0:i1, j0:j1] - cy) / D
    xl = dx * np.cos(theta) + dy * np.sin(theta)
    yl = -dx * np.sin(theta) + dy * np.cos(theta)
    fi, fj = (xl + 1.0) / grid.dx, (yl + 1.0) / grid.dx
    z[i0:i1, j0:j1] += D * map_coordinates(U, [fi, fj], order=1, mode="constant", cval=0.0)


def make_terrain(X, Y, base, catalog, model, grid, which=None, dx=DX):
    """Stamps craters into a copy of the base DEM, oldest first.

    Args:
        X: x coordinates of the DEM.
        Y: y coordinates of the DEM.
        base: Base DEM elevation.
        catalog: Crater catalog from sample_catalog.
        model: DeimROM, GalerkinROM or FomModel.
        grid: The crater grid.
        which: Indices of the craters to stamp, or None for all of them.
        dx: Pixel size in meters.

    Returns:
        A tuple (z, info) of the terrain and a dict of per-crater arrays s0,
        s0_raw, theta and seconds, in catalog order, NaN for craters not
        stamped.
    """
    n = len(catalog["D"])
    which = np.arange(n) if which is None else np.asarray(which)
    info = {k: np.full(n, np.nan) for k in ("s0", "s0_raw", "theta", "seconds")}
    z = base.copy()
    for c in which[np.argsort(-catalog["age"][which])]:
        D, cx, cy = catalog["D"][c], catalog["xc"][c], catalog["yc"][c]
        s_raw, theta = regional_slope(base, X, Y, cx, cy, D, dx)
        s0 = min(s_raw, S0_MAX)
        t0 = time.perf_counter()
        U = crater_relief(model, grid, s0, catalog["tau"][c])
        info["seconds"][c] = time.perf_counter() - t0
        stamp(z, X, Y, U, grid, D, cx, cy, theta, dx)
        info["s0"][c], info["s0_raw"][c], info["theta"][c] = s0, s_raw, theta
    return z, info


def hillshade(z, dx, az=270.0, alt=20.0):
    """Lambertian hillshade of a DEM.

    Args:
        z: DEM elevation, indexed [iy, ix].
        dx: Pixel size in meters.
        az: Sun azimuth in degrees, clockwise from north (+y).
        alt: Sun altitude in degrees.

    Returns:
        Shading in [0, 1], same shape as z.
    """
    gy, gx = np.gradient(z, dx)
    az, alt = np.radians(az), np.radians(alt)
    sun = np.array([np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)])
    norm = np.sqrt(gx**2 + gy**2 + 1.0)
    return np.clip((-gx * sun[0] - gy * sun[1] + sun[2]) / norm, 0.0, 1.0)



def generate(model, grid, n=1000, seed=601, fom_compare=False, verbose=True):
    """Builds the demo terrain of the report, a cratered 1 km DEM.

    Args:
        model: ROM used to degrade the craters, a DeimROM or GalerkinROM.
        grid: The crater grid of the ROM.
        n: Number of craters.
        seed: Random seed for the base DEM and the catalog.
        fom_compare: If True, also stamps the same craters with the FOM.
        verbose: If True, prints timings.

    Returns:
        Dict with the DEM coordinates X and Y, the base and cratered DEMs base
        and terrain, the total stamping time total_seconds, the catalog under
        cat_<key>, the per-crater info of make_terrain under rom_<key>, and
        with fom_compare also terrain_fom, fom_total_seconds and fom_seconds.
    """
    rng = np.random.default_rng(seed)
    X, Y, base = base_dem(rng)
    catalog = sample_catalog(n, rng)
    if verbose:
        cover = np.sum(np.pi * catalog["D"] ** 2 / 4) / L**2
        print(f"{n} craters, D from {catalog['D'].min():.1f} to {catalog['D'].max():.1f} m, "
              f"median {np.median(catalog['D']):.1f} m, rim area {cover:.2f} times the DEM")

    t0 = time.perf_counter()
    terrain, info = make_terrain(X, Y, base, catalog, model, grid)
    total = time.perf_counter() - t0
    if verbose:
        clipped = int(np.sum(info["s0_raw"] > S0_MAX))
        print(f"ROM: {total:.1f} s total, {np.nansum(info['seconds']):.1f} s in solves, "
              f"{clipped} slopes clipped to {S0_MAX}")

    out = {"X": X, "Y": Y, "base": base, "terrain": terrain, "total_seconds": total,
           **{f"cat_{k}": v for k, v in catalog.items()}, **{f"rom_{k}": v for k, v in info.items()}}
    if fom_compare:
        t0 = time.perf_counter()
        terrain_fom, info_fom = make_terrain(X, Y, base, catalog, FomModel(grid), grid)
        total_fom = time.perf_counter() - t0
        if verbose:
            err = np.linalg.norm(terrain - terrain_fom) / np.linalg.norm(terrain_fom - base)
            print(f"FOM: {total_fom:.1f} s total, speedup {total_fom / total:.1f}, "
                  f"relative crater relief error {err:.2e}")
        out.update(terrain_fom=terrain_fom, fom_total_seconds=total_fom, fom_seconds=info_fom["seconds"])
    return out
