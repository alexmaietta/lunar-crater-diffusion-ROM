import numpy as np
import pytest

from lunar_crater_rom import degrade, load_rom, relative_error
from lunar_crater_rom.fom import initial_condition, rhs, solve
from lunar_crater_rom.rom import stencil_rhs


def test_deim_stencil_matches_fom():
    rom = load_rom(r=10)
    q = np.random.default_rng(0).normal(scale=0.01, size=10)
    s0 = 0.06
    f = rhs(rom.x0 + rom.V @ q, rom.grid, s0)
    H = s0 * rom.Xs + rom.x0s + rom.Vs @ q
    assert np.allclose(stencil_rhs(H, rom.grid.dx), f[rom.idx])


def test_pretrained_rom_matches_fom():
    rom = load_rom(r=10)
    s0, tau = 0.05, np.array([0.0, 0.01, 0.05])
    X = solve(rom.grid, s0, tau)
    assert relative_error(rom.lift(rom.solve(s0, tau)), X) < 2e-3


def test_degrade_shapes_and_fresh_crater():
    rom = load_rom(r=6)
    N = rom.grid.N
    assert degrade(0.03, 0.02, rom=rom).shape == (N, N)
    relief = degrade(0.03, [0.05, 0.0, 0.01], rom=rom)
    assert relief.shape == (3, N, N)
    assert np.allclose(rom.grid.to_interior(relief[1]), initial_condition(rom.grid))


def test_degrade_rejects_bad_input():
    with pytest.raises(ValueError):
        degrade(0.03, -0.1, r=4)
    with pytest.raises(ValueError):
        load_rom(r=25)
    with pytest.warns(UserWarning):
        degrade(0.15, 0.01, r=4)
