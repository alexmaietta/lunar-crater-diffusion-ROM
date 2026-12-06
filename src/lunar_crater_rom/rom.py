"""POD-Galerkin and POD-DEIM reduced-order models of crater degradation.

Both ROMs approximate the FOM state as x = x0 + V q, with V the state basis
from pod and x0 the fresh crater, and project the FOM onto V,

    dq/dtau = V^T f(x0 + V q; s0),   q(0) = 0.

POD-Galerkin evaluates f on the full grid, so its cost still scales with n.
POD-DEIM replaces f with U (P^T U)^-1 P^T f, where U is the nonlinear basis
from pod and P picks m interpolation nodes. Each node's du/dtau depends
only on h in the 3 x 3 block around it, so P^T f needs h at no more than 9 m
nodes and the cost no longer depends on n.
"""

import numpy as np
from scipy.integrate import solve_ivp

from .fom import N_EXP, SC_DEG, flux_multiplier, rhs


def deim_indices(U):
    """Greedy DEIM interpolation indices.

    Args:
        U: Nonlinear basis, shape (n, m).

    Returns:
        Integer array of m distinct row indices into U.
    """
    idx = [int(np.argmax(np.abs(U[:, 0])))]
    for k in range(1, U.shape[1]):
        c = np.linalg.solve(U[idx, :k], U[idx, k])
        res = U[:, k] - U[:, :k] @ c
        idx.append(int(np.argmax(np.abs(res))))
    return np.array(idx)


def stencil_rhs(H, dx, Sc=SC_DEG, n=N_EXP):
    """FOM right side at the center of each 3 x 3 block of surface heights.

    Uses the same face fluxes as fom.face_fluxes, so the result equals the
    FOM right side at those nodes.

    Args:
        H: Surface heights, shape (m, 3, 3), with H[:, a, b] at node
            (i + a - 1, j + b - 1) around each center (i, j).
        dx: Node spacing.
        Sc: Critical slope angle in degrees.
        n: Flux exponent.

    Returns:
        du/dtau at the m centers, shape (m,).
    """
    cy = (H[:, :, 2] - H[:, :, 0]) / (2.0 * dx)
    cx = (H[:, 2, :] - H[:, 0, :]) / (2.0 * dx)

    def flux(normal, tangential):
        return -flux_multiplier(normal**2 + tangential**2, Sc, n) * normal

    q_east = flux((H[:, 2, 1] - H[:, 1, 1]) / dx, 0.5 * (cy[:, 1] + cy[:, 2]))
    q_west = flux((H[:, 1, 1] - H[:, 0, 1]) / dx, 0.5 * (cy[:, 0] + cy[:, 1]))
    q_north = flux((H[:, 1, 2] - H[:, 1, 1]) / dx, 0.5 * (cx[:, 1] + cx[:, 2]))
    q_south = flux((H[:, 1, 1] - H[:, 1, 0]) / dx, 0.5 * (cx[:, 0] + cx[:, 1]))
    return (q_west - q_east) / dx + (q_south - q_north) / dx


class GalerkinROM:
    """POD-Galerkin ROM that evaluates the full FOM right side.

    Attributes:
        grid: The FOM grid.
        V: State basis, shape (n, r).
        x0: Reference state, shape (n,).
    """

    def __init__(self, grid, V, x0):
        """Builds the ROM.

        Args:
            grid: The FOM grid.
            V: State basis with r columns, shape (n, r).
            x0: Reference state, shape (n,).
        """
        self.grid, self.V, self.x0 = grid, V, x0

    def rhs(self, q, s0):
        """Reduced right side V^T f(x0 + V q; s0).

        Args:
            q: Reduced state, shape (r,).
            s0: Regional slope.

        Returns:
            dq/dtau, shape (r,).
        """
        return self.V.T @ rhs(self.x0 + self.V @ q, self.grid, s0)

    def solve(self, s0, tau, rtol=1e-6, atol=1e-10):
        """Integrates the ROM from q = 0 with BDF.

        Args:
            s0: Regional slope.
            tau: Increasing output times, starting at 0.
            rtol: Relative tolerance of the solver.
            atol: Absolute tolerance of the solver.

        Returns:
            Reduced states, shape (r, len(tau)).

        Raises:
            RuntimeError: If the solver fails.
        """
        sol = solve_ivp(lambda t, q: self.rhs(q, s0), (tau[0], tau[-1]), np.zeros(self.V.shape[1]),
                        method="BDF", t_eval=tau, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y

    def lift(self, Q):
        """Maps reduced states back to the full state.

        Args:
            Q: Reduced states, shape (r, k).

        Returns:
            Full states x0 + V Q, shape (n, k).
        """
        return self.x0[:, None] + self.V @ Q


class DeimROM(GalerkinROM):
    """POD-DEIM ROM that evaluates the FOM right side at m nodes only.

    Attributes:
        idx: DEIM node indices into the interior state, shape (m,).
        M: Precomputed V^T U (P^T U)^-1, shape (r, m).
        Vs: Rows of V on the 3 x 3 block of each DEIM node, shape (m, 3, 3, r),
            zero on boundary nodes.
        x0s: x0 on the same blocks, shape (m, 3, 3).
        Xs: x coordinate on the same blocks, shape (m, 3, 3).
    """

    def __init__(self, grid, V, x0, U):
        """Builds the ROM and its DEIM interpolation.

        Args:
            grid: The FOM grid.
            V: State basis with r columns, shape (n, r).
            x0: Reference state, shape (n,).
            U: Nonlinear basis with m columns, shape (n, m).
        """
        super().__init__(grid, V, x0)
        self.idx = deim_indices(U)
        self.M = V.T @ U @ np.linalg.inv(U[self.idx])

        N = grid.N
        i, j = np.divmod(self.idx, N - 2)
        off = np.arange(-1, 2)
        I = (i + 1)[:, None, None] + off[None, :, None]
        J = (j + 1)[:, None, None] + off[None, None, :]
        I, J = np.broadcast_arrays(I, J)
        inside = (I > 0) & (I < N - 1) & (J > 0) & (J < N - 1)
        k = np.where(inside, (I - 1) * (N - 2) + (J - 1), 0)
        self.Vs = np.where(inside[..., None], V[k], 0.0)
        self.x0s = np.where(inside, x0[k], 0.0)
        self.Xs = grid.X[I, J]

    def rhs(self, q, s0):
        """Reduced right side M f_P(x0 + V q; s0) from the DEIM nodes.

        Args:
            q: Reduced state, shape (r,).
            s0: Regional slope.

        Returns:
            dq/dtau, shape (r,).
        """
        H = s0 * self.Xs + self.x0s + self.Vs @ q
        return self.M @ stencil_rhs(H, self.grid.dx)


def relative_error(X_rom, X):
    """Relative Frobenius error of a ROM trajectory.

    Args:
        X_rom: ROM states, shape (n, k).
        X: FOM states, shape (n, k).

    Returns:
        ||X_rom - X||_F / ||X||_F.
    """
    return np.linalg.norm(X_rom - X) / np.linalg.norm(X)

