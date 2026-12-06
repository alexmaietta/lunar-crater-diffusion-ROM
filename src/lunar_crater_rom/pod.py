"""Proper orthogonal decomposition of FOM snapshots.

The ROMs use two bases computed with a thin SVD.

    State basis V from the snapshots shifted by the fresh crater, X - x0, so
    the reduced state x = x0 + V q matches the initial condition exactly.
    Nonlinear basis U from the right side snapshots F, for DEIM.

scripts/make_basis.py builds both from the training snapshots.
"""

import numpy as np

R_MAX = 200
TOLS = (1e-2, 1e-4, 1e-6, 1e-8)


def snapshot_matrix(X):
    """Stacks the snapshots of every parameter side by side.

    Args:
        X: Snapshots per parameter, shape (n_mu, n, n_t).

    Returns:
        Snapshot matrix of shape (n, n_mu * n_t), with the runs in order.
    """
    n_mu, n, n_t = X.shape
    return X.transpose(1, 0, 2).reshape(n, n_mu * n_t)


def pod(A, r_max=R_MAX):
    """POD basis of a snapshot matrix from its thin SVD.

    Args:
        A: Snapshot matrix, shape (n, m).
        r_max: Number of leading modes to keep.

    Returns:
        A tuple (Phi, S) with the first r_max left singular vectors, shape
        (n, r_max), and all singular values, shape (min(n, m),).
    """
    Phi, S, _ = np.linalg.svd(A, full_matrices=False)
    return Phi[:, :r_max], S


def retained_energy(S):
    """Fraction of snapshot energy captured by the first r modes.

    Args:
        S: Singular values in decreasing order.

    Returns:
        Array whose entry r - 1 is sum(S[:r]^2) / sum(S^2).
    """
    E = S**2
    return np.cumsum(E) / E.sum()


def r_needed(energy, tol):
    """Smallest r whose lost energy is below a tolerance.

    Args:
        energy: Retained energy from retained_energy.
        tol: Allowed lost energy, 1 - retained.

    Returns:
        The smallest r with 1 - energy[r - 1] < tol.
    """
    return int(np.argmax(1.0 - energy < tol)) + 1


def projection_error(V, X, x0, r):
    """Relative error of projecting snapshots onto the first r modes.

    Args:
        V: State basis, shape (n, r_max).
        X: Snapshots, shape (n, m).
        x0: Reference state, shape (n,).
        r: Number of modes to use.

    Returns:
        ||X - x0 - V_r V_r^T (X - x0)||_F / ||X||_F.
    """
    D = X - x0[:, None]
    Vr = V[:, :r]
    return np.linalg.norm(D - Vr @ (Vr.T @ D)) / np.linalg.norm(X)

