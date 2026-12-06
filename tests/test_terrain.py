import numpy as np

from lunar_crater_rom import load_rom
from lunar_crater_rom import terrain


def test_stamp_adds_scaled_relief_at_center():
    rom = load_rom(r=4)
    U = rom.grid.to_full(rom.x0)
    x = np.arange(0.0, 200.0, 1.0) + 0.5
    X, Y = np.meshgrid(x, x)
    z = np.zeros_like(X)
    terrain.stamp(z, X, Y, U, rom.grid, D=50.0, cx=100.5, cy=100.5, theta=0.3)
    assert np.isclose(z[100, 100], 50.0 * U[rom.grid.N // 2, rom.grid.N // 2], rtol=0.05)
    assert z[0, 0] == 0.0


def test_regional_slope_recovers_plane():
    x = np.arange(0.0, 100.0, 2.0) + 1.0
    X, Y = np.meshgrid(x, x)
    z = 0.06 * (np.cos(1.0) * X + np.sin(1.0) * Y)
    s0, theta = terrain.regional_slope(z, X, Y, 50.0, 50.0, 20.0, dx=2.0)
    assert np.isclose(s0, 0.06) and np.isclose(theta, 1.0)


def test_generate_small_terrain():
    rom = load_rom(r=4)
    out = terrain.generate(rom, rom.grid, n=10, seed=1, verbose=False)
    assert out["terrain"].shape == out["base"].shape
    assert not np.allclose(out["terrain"], out["base"])
