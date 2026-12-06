"""Computes the POD bases of the training snapshots.

Loads data/fom_snapshots_train.npz from make_snapshots.py and saves the
leading R_MAX modes of both bases to data/pod_basis.npz with

    V, S       state basis and all its singular values
    U, SF      nonlinear basis and all its singular values
    x0         reference state used for the shift
    energy     retained energy of the state basis for r = 1, ..., n_snap
    r_tol      r needed to retain 1 - 1e-2, 1 - 1e-4, 1 - 1e-6 and 1 - 1e-8
    mu, tau    training slopes and output times

It also writes the truncated basis that ships with the package to
src/lunar_crater_rom/data/basis.npz, and prints the projection error of the
test snapshots for a few values of r.

Run from the repository root with
    uv run python scripts/make_basis.py
"""

from pathlib import Path

import numpy as np

from lunar_crater_rom.pod import R_MAX, TOLS, pod, projection_error, r_needed, retained_energy, snapshot_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SHIPPED = ROOT / "src" / "lunar_crater_rom" / "data" / "basis.npz"
R_SHIP = 20

if __name__ == "__main__":
    train = np.load(DATA / "fom_snapshots_train.npz")
    x0 = train["x0"]
    A = snapshot_matrix(train["X"]) - x0[:, None]
    V, S = pod(A)
    U, SF = pod(snapshot_matrix(train["F"]))
    energy = retained_energy(S)
    r_tol = np.array([r_needed(energy, tol) for tol in TOLS])

    np.savez_compressed(DATA / "pod_basis.npz", V=V, S=S, U=U, SF=SF, x0=x0, energy=energy, r_tol=r_tol,
                        mu=train["mu"], tau=train["tau"])
    print(f"snapshot matrix {A.shape}, saved {R_MAX} modes to {DATA / 'pod_basis.npz'}")
    for tol, r in zip(TOLS, r_tol):
        print(f"lost energy < {tol:.0e}   r = {r}")

    np.savez_compressed(SHIPPED, V=V[:, :R_SHIP], U=U[:, :2 * R_SHIP], x0=x0, S=S, SF=SF, N=train["N"],
                        mu=train["mu"], tau=train["tau"])
    print(f"saved r = {R_SHIP}, m = {2 * R_SHIP} to {SHIPPED}, {SHIPPED.stat().st_size / 1e6:.1f} MB")

    test = np.load(DATA / "fom_snapshots_test.npz")
    for s0, Xt in zip(test["mu"], test["X"]):
        errs = "   ".join(f"r={r}: {projection_error(V, Xt, x0, r):.1e}" for r in (10, 20, 40, 80))
        print(f"test s0 = {s0:.3f}   {errs}")
