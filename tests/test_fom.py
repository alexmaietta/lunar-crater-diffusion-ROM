import numpy as np

from lunar_crater_rom.fom import DEPTH, RIM, Grid, crater_depth, fresh_profile, initial_condition, rhs, run_fom


def test_grid_round_trip():
    grid = Grid.build(16)
    u = np.arange(grid.n, dtype=float)
    assert np.array_equal(grid.to_interior(grid.to_full(u)), u)
    assert np.all(grid.to_full(u)[[0, -1], :] == 0.0)


def test_fresh_profile_shape():
    r = np.array([0.0, 1.0, 1.5, 2.0])
    assert np.allclose(fresh_profile(r), [RIM - DEPTH, RIM, 0.0, 0.0])
    assert np.isclose(crater_depth(initial_condition(Grid.build(129))), DEPTH, atol=1e-3)


def test_flat_ground_is_steady():
    grid = Grid.build(32)
    assert np.allclose(rhs(np.zeros(grid.n), grid, s0=0.07), 0.0)


def test_crater_degrades():
    grid, tau, Y, _ = run_fom(s0=0.05, N=48, tau_max=0.05, n_tau=5)
    depths = [crater_depth(Y[:, k]) for k in range(len(tau))]
    assert np.all(np.diff(depths) < 0)
