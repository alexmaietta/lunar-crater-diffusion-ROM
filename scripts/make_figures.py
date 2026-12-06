"""Makes the report figures from the FOM, POD and ROM results.

Reads data/fom_snapshots_train.npz, data/fom_snapshots_test.npz and
data/pod_basis.npz, runs the linear FOM and a sweep of the ROMs over r, and saves
PNGs to paper/figures. The terrain figures also need data/terrain.npz from
scripts/make_terrain.py run with --fom. Labels are typeset with LaTeX, so a TeX
installation is required.

    flux_law          flux multiplier g against slope angle
    fom_profiles      relief cross-sections through the crater center over tau
    depth_decay       crater depth against tau, nonlinear and linear models
    singular_values   POD singular value decay of the state and right side
    energy            snapshot energy left out by the first r state POD modes
    pod_modes         leading state POD modes
    deim_nodes        DEIM nodes over the fresh crater
    rom_error         projection, POD-Galerkin and POD-DEIM error against r
    rom_time          POD-Galerkin and POD-DEIM wall time against r
    rom_fields        FOM, POD-DEIM ROM and their difference at one time
    terrain           base and POD-DEIM cratered DEMs and the error against the FOM
    terrain_error     FOM and POD-DEIM cratered DEMs and their difference, for the slides

Run from the repository root with
    uv run python scripts/make_figures.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lunar_crater_rom.fom import DEPTH, REPOSE_DEG, SC_DEG, Grid, crater_depth, flux_multiplier, run_fom
from lunar_crater_rom.pod import projection_error
from lunar_crater_rom.rom import DeimROM, GalerkinROM, relative_error
from lunar_crater_rom.terrain import DX, L, hillshade

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "paper" / "figures"
COL = 3.4
WIDE = 7.0
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
R_VALUES = (2, 4, 6, 8, 10, 15, 20, 25, 30, 40)

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name, dpi=300):
    """Saves a figure as a PNG in the report figures directory.

    Args:
        fig: The figure.
        name: File name without extension.
        dpi: Resolution in dots per inch.
    """
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=dpi)
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def ramp(k, cmap="Blues", lo=0.35, hi=0.95):
    """Sequential colors from light to dark.

    Args:
        k: Number of colors.
        cmap: Matplotlib colormap name.
        lo: Lightest point of the colormap to use.
        hi: Darkest point of the colormap to use.

    Returns:
        List of k RGBA colors.
    """
    return list(plt.get_cmap(cmap)(np.linspace(lo, hi, k)))


def sci(v):
    """Formats a number in LaTeX scientific notation with two significant digits.

    Args:
        v: The number.

    Returns:
        LaTeX math string such as 2.6\\times10^{-4}, or 0 for zero.
    """
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10**e:.1f}\times10^{{{e}}}"


def center_section(grid, u):
    """Relief along the x axis through the crater center.

    Args:
        grid: The FOM grid.
        u: Interior state vector.

    Returns:
        Relief at every node of the row y = 0, shape (N,).
    """
    return grid.to_full(u)[:, grid.N // 2]


def plot_flux_law(size=(COL, 2.3)):
    """Slope-dependent flux relative to the linear flux against slope angle.

    Plots g, the ratio of the slope-dependent flux to the linear flux at the
    same slope. Shades the range of the steepest fresh wall,
    3 d/D + s0 for the training slopes, and the slopes steeper than the angle
    of repose of lunar regolith, and marks the critical slope Sc where g grows
    without bound.

    Args:
        size: Figure size in inches.
    """
    deg = np.linspace(0.0, SC_DEG - 0.05, 800)
    g = flux_multiplier(np.tan(np.radians(deg)) ** 2)
    wall = np.degrees(np.arctan(3.0 * DEPTH))
    top = 6.2
    fig, ax = plt.subplots(figsize=size)
    ax.axvspan(REPOSE_DEG, 50.0, color=GRID, alpha=0.6, lw=0)
    ax.axvspan(wall, REPOSE_DEG, color=BLUE, alpha=0.15, lw=0)
    ax.plot([0, 50], [1, 1], color=MUTED, ls="--", lw=1.0)
    ax.text(1.0, 1.08, "linear", ha="left", va="bottom", color=MUTED, fontsize="small")
    ax.plot(deg, g, color=BLUE)
    ax.text(18.0, 1.35, "slope-dependent", ha="center", va="bottom", color=INK, fontsize="small")
    ax.axvline(SC_DEG, color=MUTED, lw=0.8, ls=":")
    for a, dx, dy, ha, va in ((wall, -0.6, 0.12, "right", "bottom"), (REPOSE_DEG, 0.8, -0.1, "left", "top")):
        v = flux_multiplier(np.array(np.tan(np.radians(a)) ** 2))
        ax.plot(a, v, "o", color=BLUE, ms=4, mec="white", mew=0.8, zorder=3)
        ax.text(a + dx, v + dy, rf"{v:.2f}$\times$", ha=ha, va=va, color=INK, fontsize="small")
    ax.text(wall - 0.4, top - 0.25, "steepest\nfresh wall", ha="right", va="top", color=INK, fontsize="small")
    ax.text(REPOSE_DEG + 0.6, top - 0.25, "steeper than\nrepose", ha="left", va="top", color=MUTED, fontsize="small")
    ax.text(SC_DEG - 0.5, 1.12, r"$S_c$", ha="right", va="bottom", color=MUTED, fontsize="medium")
    ticks = [1, 2, 3, 4, 5, 6]
    ax.set_yticks(ticks, [rf"{t}$\times$" for t in ticks])
    ax.set(xlabel=r"slope angle $\alpha$ (deg)", ylabel=r"flux relative to linear, $g$",
           xlim=(0, 50), ylim=(0.5, top))
    save(fig, "flux_law")


def plot_fom_profiles(train):
    """Center cross-sections of the relief over tau on flat ground and on a slope.

    Args:
        train: Training snapshot data.
    """
    grid = Grid.build(int(train["N"]))
    tau, mu = train["tau"], train["mu"]
    ks = [0, 30, 45, 55, 65, 80]
    colors = ramp(len(ks), lo=0.95, hi=0.3)
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 2.3), sharey=True)
    for ax, s0 in zip(axs, (0.0, 0.1)):
        Y = train["X"][int(np.argmin(np.abs(mu - s0)))]
        for k, c in zip(ks, colors):
            ax.plot(grid.x, center_section(grid, Y[:, k]), color=c, label=rf"$\tau = {sci(tau[k])}$")
        ax.set(xlabel=r"$x$", title=rf"$s_0 = {s0:g}$", xlim=(-1, 1))
    axs[0].set_ylabel(r"relief $u$")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(ks), bbox_to_anchor=(0.5, -0.2))
    save(fig, "fom_profiles")


def plot_depth_decay(train):
    """Crater depth against tau for the nonlinear and linear models.

    Args:
        train: Training snapshot data.
    """
    tau, mu = train["tau"], train["mu"]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for s0, c in ((0.0, BLUE), (0.1, ORANGE)):
        Y = train["X"][int(np.argmin(np.abs(mu - s0)))]
        _, _, Ylin, _ = run_fom(s0, int(train["N"]), tau[-1], len(tau) - 1, linear=True)
        ax.semilogx(tau[1:], [crater_depth(Y[:, k]) for k in range(1, len(tau))], color=c,
                    label=rf"slope-dependent, $s_0 = {s0:g}$")
        ax.semilogx(tau[1:], [crater_depth(Ylin[:, k]) for k in range(1, len(tau))], color=c,
                    ls="--", label=rf"linear, $s_0 = {s0:g}$")
    ax.set(xlabel=r"$\tau = \kappa_0 t / D^2$", ylabel=r"depth $d/D$", ylim=(0, 0.21))
    ax.legend(loc="lower left")
    save(fig, "depth_decay")


def plot_singular_values(basis):
    """Normalized singular values of the state and right side snapshots.

    Args:
        basis: POD basis data.
    """
    S, SF = basis["S"], basis["SF"]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.semilogy(np.arange(1, len(S) + 1), S / S[0], color=BLUE, label=r"state $\mathbf u - \mathbf u_{\mathrm{ref}}$")
    ax.semilogy(np.arange(1, len(SF) + 1), SF / SF[0], color=ORANGE, label=r"right side $\mathbf f$")
    ax.set(xlabel=r"index $k$", ylabel=r"$\sigma_k / \sigma_1$", xlim=(0, 200), ylim=(1e-12, 2))
    ax.legend(loc="upper right")
    save(fig, "singular_values")


def plot_energy(basis, r_max=40):
    """Snapshot energy left out by the first r state POD modes.

    Plots 1 - E(r), where E(r) is the fraction of snapshot energy that the
    first r modes capture.

    Args:
        basis: POD basis data.
        r_max: Largest number of modes to plot.
    """
    S = basis["S"]
    E = np.cumsum(S**2) / np.sum(S**2)
    r = np.arange(1, r_max + 1)
    lost = 1.0 - E[:r_max]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.semilogy(r, lost, color=BLUE, marker="o", ms=2.5)
    ax.set(xlabel=r"number of modes $r$", ylabel=r"$1 - E(r)$", xlim=(0, r_max), ylim=(1e-14, 1))
    save(fig, "energy")


def plot_pod_modes(basis, N):
    """First four state POD modes on the grid.

    Args:
        basis: POD basis data.
        N: Nodes per side.
    """
    grid = Grid.build(N)
    fig, axs = plt.subplots(1, 4, figsize=(WIDE, 1.95))
    for i, ax in enumerate(axs):
        m = grid.to_full(basis["V"][:, i])
        v = np.abs(m).max()
        ax.imshow(m.T, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set(title=rf"mode {i + 1}", xticks=[], yticks=[])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True)
    save(fig, "pod_modes")


def plot_deim_nodes(basis, N, m=40):
    """DEIM nodes over the fresh crater relief.

    Args:
        basis: POD basis data.
        N: Nodes per side.
        m: Number of DEIM nodes.
    """
    grid = Grid.build(N)
    rom = DeimROM(grid, basis["V"][:, :1], basis["x0"], basis["U"][:, :m])
    i, j = np.divmod(rom.idx, N - 2)
    fig, ax = plt.subplots(figsize=(COL, COL * 0.8))
    U0 = grid.to_full(basis["x0"])
    im = ax.imshow(U0.T, origin="lower", extent=(-1, 1, -1, 1), cmap="Greys_r")
    fig.colorbar(im, ax=ax, shrink=0.85, label=r"relief $u$")
    ax.scatter(grid.x[i + 1], grid.x[j + 1], s=14, color=ORANGE, edgecolor="white", lw=0.6, zorder=3)
    ax.set(xlabel=r"$x$", ylabel=r"$y$")
    ax.grid(False)
    save(fig, "deim_nodes")


def rom_sweep(basis, test):
    """Projection, POD-Galerkin and POD-DEIM errors and times over r.

    Args:
        basis: POD basis data.
        test: Test snapshot data.

    Returns:
        Dict mapping "projection", "Galerkin" and "DEIM" to error arrays of
        shape (len(R_VALUES), n_test), and "t_Galerkin", "t_DEIM" to wall times
        of the same shape.
    """
    grid = Grid.build(int(test["N"]))
    tau, x0 = test["tau"], basis["x0"]
    out = {k: np.zeros((len(R_VALUES), len(test["mu"]))) for k in
           ("projection", "Galerkin", "DEIM", "t_Galerkin", "t_DEIM")}
    for a, r in enumerate(R_VALUES):
        V = basis["V"][:, :r]
        roms = {"Galerkin": GalerkinROM(grid, V, x0), "DEIM": DeimROM(grid, V, x0, basis["U"][:, :2 * r])}
        for b, (s0, X) in enumerate(zip(test["mu"], test["X"])):
            out["projection"][a, b] = projection_error(basis["V"], X, x0, r)
            for name, rom in roms.items():
                t0 = time.perf_counter()
                Q = rom.solve(s0, tau)
                out[f"t_{name}"][a, b] = time.perf_counter() - t0
                out[name][a, b] = relative_error(rom.lift(Q), X)
        print(f"r = {r} done", flush=True)
    return out


def plot_rom_error(sweep, test, s0_max):
    """Projection, POD-Galerkin and POD-DEIM error against the reduced dimension r.

    Solid lines are the mean over the interpolation slopes and dashed lines
    the extrapolation slope.

    Args:
        sweep: Results of rom_sweep.
        test: Test snapshot data.
        s0_max: Largest training slope, beyond which a test slope extrapolates.
    """
    mu = test["mu"]
    inside = mu <= s0_max + 1e-12
    r = np.array(R_VALUES)
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for key, c, label in (("projection", MUTED, "POD projection"), ("Galerkin", BLUE, "POD-Galerkin"),
                          ("DEIM", ORANGE, r"POD-DEIM, $m = 2r$")):
        ax.semilogy(r, sweep[key][:, inside].mean(axis=1), color=c, marker="o", ms=3, label=label)
        ax.semilogy(r, sweep[key][:, ~inside].mean(axis=1), color=c, ls="--", lw=1.0)
    ax.plot([], [], color=MUTED, ls="--", lw=1.0, label=rf"extrapolation $s_0 = {mu[~inside][0]:g}$")
    ax.set(xlabel=r"reduced dimension $r$", ylabel="relative error")
    ax.legend(loc="upper right")
    save(fig, "rom_error")


def plot_rom_time(sweep, test):
    """POD-Galerkin and POD-DEIM wall time against the reduced dimension r.

    Args:
        sweep: Results of rom_sweep.
        test: Test snapshot data.
    """
    r = np.array(R_VALUES)
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for key, c, label in (("t_Galerkin", BLUE, "POD-Galerkin"), ("t_DEIM", ORANGE, "POD-DEIM")):
        ax.semilogy(r, sweep[key].mean(axis=1), color=c, marker="o", ms=3, label=label)
    t_fom = np.median(test["wall_time"])
    ax.axhline(t_fom, color=MUTED, ls="--", lw=1.0)
    ax.text(r[-1], t_fom * 1.15, "FOM", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.set(xlabel=r"reduced dimension $r$", ylabel="wall time (s)")
    ax.legend(loc="center right")
    save(fig, "rom_time")


def load_sweep(basis, test, path=DATA / "rom_sweep.npz"):
    """Loads the ROM sweep from disk, or runs it and saves it if missing.

    Args:
        basis: POD basis data.
        test: Test snapshot data.
        path: File that caches the sweep.

    Returns:
        Results of rom_sweep.
    """
    if path.exists():
        return dict(np.load(path))
    sweep = rom_sweep(basis, test)
    np.savez(path, **sweep)
    return sweep


def plot_rom_fields(basis, test, r=10, s0=0.12, k=50):
    """FOM, POD-DEIM relief and their difference at one time for one test slope.

    Args:
        basis: POD basis data.
        test: Test snapshot data.
        r: Reduced dimension, with m = 2 r DEIM nodes.
        s0: Test regional slope.
        k: Index of the output time.
    """
    grid = Grid.build(int(test["N"]))
    tau = test["tau"]
    b = int(np.argmin(np.abs(test["mu"] - s0)))
    rom = DeimROM(grid, basis["V"][:, :r], basis["x0"], basis["U"][:, :2 * r])
    U_rom = grid.to_full(rom.lift(rom.solve(s0, tau[: k + 1]))[:, -1])
    U_fom = grid.to_full(test["X"][b][:, k])
    err = U_rom - U_fom
    p = int(np.floor(np.log10(np.abs(err).max())))
    err = err / 10.0**p
    e = np.abs(err).max()
    vmin, vmax = U_fom.min(), U_fom.max()
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.6), sharey=True, constrained_layout=True)
    for ax, U in ((axs[0], U_fom), (axs[1], U_rom)):
        im = ax.imshow(U.T, origin="lower", extent=(-1, 1, -1, 1), cmap="Greys_r", vmin=vmin, vmax=vmax)
    cb = fig.colorbar(im, ax=axs[:2], location="bottom", shrink=0.6, aspect=30, label=r"relief $u$")
    cb.locator = plt.MaxNLocator(4)
    cb.update_ticks()
    im = axs[2].imshow(err.T, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r", vmin=-e, vmax=e)
    fig.colorbar(im, ax=axs[2], location="bottom", shrink=0.9, aspect=15, label=rf"error ($\times10^{{{p}}}$)")
    for ax in axs:
        ax.grid(False)
        ax.set(xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.set_xlabel(r"$x$", labelpad=1)
    axs[0].set_ylabel(r"$y$")
    save(fig, "rom_fields")



def plot_terrain(data):
    """Base DEM, the POD-DEIM cratered DEM and its error against the FOM.

    The first two panels are hillshades with the default sun of
    terrain.hillshade, each stretched between its 1st and 99th percentiles,
    and the third is the POD-DEIM minus FOM elevation in millimeters.

    Args:
        data: Terrain data from scripts/make_terrain.py run with --fom.
    """
    ext = (0, L, 0, L)
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.75), sharey=True, constrained_layout=True)
    for ax, key in zip(axs, ("base", "terrain")):
        shade = hillshade(data[key], DX)
        lo, hi = np.percentile(shade, (1, 99))
        ax.imshow(shade, cmap="gray", origin="lower", extent=ext, vmin=lo, vmax=hi)
    diff = 1e3 * (data["terrain"] - data["terrain_fom"])
    e = np.abs(diff).max()
    im = axs[2].imshow(diff, cmap="RdBu_r", origin="lower", extent=ext, vmin=-e, vmax=e)
    cb = fig.colorbar(im, ax=axs[2], location="right", shrink=0.7, aspect=18, label="error (mm)")
    cb.locator = plt.MaxNLocator(5)
    cb.update_ticks()
    for ax in axs:
        ax.grid(False)
        ax.set(xlabel=r"$x$ (m)", xticks=[0, 500, 1000], yticks=[0, 500, 1000])
    axs[0].set_ylabel(r"$y$ (m)")
    save(fig, "terrain")


def plot_terrain_error(data):
    """Terrain stamped with the FOM and with POD-DEIM, and their difference.

    The first two panels are hillshades sharing the stretch of the FOM
    terrain, and the third is the elevation difference in millimeters.

    Args:
        data: Terrain data from scripts/make_terrain.py run with --fom.
    """
    ext = (0, L, 0, L)
    shades = [hillshade(data[k], DX) for k in ("terrain_fom", "terrain")]
    lo, hi = np.percentile(shades[0], (1, 99))
    diff = 1e3 * (data["terrain"] - data["terrain_fom"])
    e = np.abs(diff).max()
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.75), sharey=True, constrained_layout=True)
    titles = ("FOM", rf"POD-DEIM, $r = {int(data['r'])}$")
    for ax, shade, title in zip(axs, shades, titles):
        ax.imshow(shade, cmap="gray", origin="lower", extent=ext, vmin=lo, vmax=hi)
        ax.set_title(title)
    im = axs[2].imshow(diff, cmap="RdBu_r", origin="lower", extent=ext, vmin=-e, vmax=e)
    axs[2].set_title("POD-DEIM ROM Error")
    cb = fig.colorbar(im, ax=axs[2], location="right", shrink=0.7, aspect=18, label="error (mm)")
    cb.locator = plt.MaxNLocator(5)
    cb.update_ticks()
    for ax in axs:
        ax.grid(False)
        ax.set(xlabel=r"$x$ (m)", xticks=[0, 500, 1000], yticks=[0, 500, 1000])
    axs[0].set_ylabel(r"$y$ (m)")
    save(fig, "terrain_error")


def plot_terrain_compare(data):
    """Base DEM, FOM and POD-DEIM cratered DEMs, and their difference, in a 2 x 2 grid.

    The base DEM hillshade has its own stretch, the FOM and POD-DEIM
    hillshades share the stretch of the FOM terrain, and the last panel is the
    POD-DEIM minus FOM elevation in millimeters.

    Args:
        data: Terrain data from scripts/make_terrain.py run with --fom.
    """
    ext = (0, L, 0, L)
    base = hillshade(data["base"], DX)
    shades = [hillshade(data[k], DX) for k in ("terrain_fom", "terrain")]
    lo, hi = np.percentile(shades[0], (1, 99))
    diff = 1e3 * (data["terrain"] - data["terrain_fom"])
    e = np.abs(diff).max()
    fig, axs = plt.subplots(2, 2, figsize=(WIDE, 6.6), sharex=True, sharey=True, constrained_layout=True)
    axs[0, 0].imshow(base, cmap="gray", origin="lower", extent=ext, vmin=np.percentile(base, 1),
                     vmax=np.percentile(base, 99))
    axs[0, 0].set_title("Base DEM")
    titles = (f"FOM, {len(data['cat_D'])} craters", rf"POD-DEIM ROM, $r = {int(data['r'])}$")
    for ax, shade, title in zip((axs[0, 1], axs[1, 0]), shades, titles):
        ax.imshow(shade, cmap="gray", origin="lower", extent=ext, vmin=lo, vmax=hi)
        ax.set_title(title)
    im = axs[1, 1].imshow(diff, cmap="RdBu_r", origin="lower", extent=ext, vmin=-e, vmax=e)
    axs[1, 1].set_title("ROM $-$ FOM")
    cb = fig.colorbar(im, ax=axs[1, 1], location="right", shrink=0.9, aspect=18, label="elevation error (mm)")
    cb.locator = plt.MaxNLocator(5)
    cb.update_ticks()
    for ax in axs.flat:
        ax.grid(False)
        ax.set(xticks=[0, 500, 1000], yticks=[0, 500, 1000])
    for ax in axs[1]:
        ax.set_xlabel(r"$x$ (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$y$ (m)")
    save(fig, "terrain_compare")


if __name__ == "__main__":
    train = np.load(DATA / "fom_snapshots_train.npz")
    test = np.load(DATA / "fom_snapshots_test.npz")
    basis = np.load(DATA / "pod_basis.npz")
    N = int(train["N"])

    plot_flux_law()
    plot_fom_profiles(train)
    plot_depth_decay(train)
    plot_singular_values(basis)
    plot_energy(basis)
    plot_pod_modes(basis, N)
    plot_deim_nodes(basis, N)
    plot_rom_fields(basis, test)
    sweep = load_sweep(basis, test)
    plot_rom_error(sweep, test, basis["mu"].max())
    plot_rom_time(sweep, test)

    if (DATA / "terrain.npz").exists():
        terrain = np.load(DATA / "terrain.npz")
        if "terrain_fom" in terrain:
            plot_terrain(terrain)
            plot_terrain_error(terrain)
            plot_terrain_compare(terrain)
