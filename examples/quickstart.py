"""Degrades one crater on flat and sloped ground and stamps a small DEM.

Run from the repository root with
    uv run --extra plot python examples/quickstart.py
"""

import matplotlib.pyplot as plt
import numpy as np

from lunar_crater_rom import degrade, load_rom
from lunar_crater_rom import terrain

rom = load_rom(r=10)
grid = rom.grid
taus = [0.0, 0.01, 0.05, 0.2]

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, s0 in zip(axs, (0.0, 0.1)):
    relief = degrade(s0, taus, rom=rom)
    for tau, U in zip(taus, relief):
        ax.plot(grid.x, U[:, grid.N // 2], label=rf"$\tau = {tau}$")
    ax.set(title=f"s0 = {s0}, uphill to the right", xlabel="x / D")
axs[0].set_ylabel("relief / D")
axs[0].legend()
fig.savefig("quickstart_profiles.png", dpi=150, bbox_inches="tight")
print("saved quickstart_profiles.png")

# Stamp 200 craters into a tilted 300 m DEM at 0.5 m per pixel.
dx = 0.5
x = np.arange(0.0, 300.0, dx) + dx / 2
X, Y = np.meshgrid(x, x)
base = 0.05 * X
rng = np.random.default_rng(0)
catalog = {"D": rng.uniform(5.0, 40.0, 200), "xc": rng.uniform(0, 300, 200), "yc": rng.uniform(0, 300, 200),
           "tau": rng.uniform(0.0, 0.1, 200)}
catalog["age"] = catalog["tau"] * catalog["D"] ** 2
z, info = terrain.make_terrain(X, Y, base, catalog, rom, grid, dx=dx)
print(f"stamped 200 craters in {np.nansum(info['seconds']):.1f} s of ROM solves")

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(terrain.hillshade(z, dx), cmap="gray", origin="lower", extent=(0, 300, 0, 300))
ax.set(xlabel="x (m)", ylabel="y (m)")
fig.savefig("quickstart_dem.png", dpi=150, bbox_inches="tight")
print("saved quickstart_dem.png")
