"""Full-order model of lunar crater degradation by slope-dependent diffusion.

Solves the scaled relief model

    du/dtau = -div(q),   q = -g(|grad h|) grad h,   h = s0 x + u,

on the square [-1, 1]^2 with u = 0 on the boundary, using a finite-volume
discretization on N x N nodes. The flux multiplier follows O'Brien and Byrne
(2022) and the fresh crater is a two-piece cubic profile based on Pike (1977).
"""

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

SC_DEG = 47.66
N_EXP = 1.89
G_MAX = 50.0
DEPTH = 0.2
RIM = 0.036
R_EJECTA = 1.5
REPOSE_DEG = 35.0


@dataclass
class Grid:
    """Uniform node grid on the scaled domain [-1, 1]^2.

    Attributes:
        N: Number of nodes per side, including the boundary nodes.
        x: Node coordinates along one side, shape (N,).
        dx: Node spacing, 2 / (N - 1).
        X: x coordinate of every node, shape (N, N), indexed [i, j].
        Y: y coordinate of every node, shape (N, N), indexed [i, j].
    """

    N: int
    x: np.ndarray
    dx: float
    X: np.ndarray
    Y: np.ndarray

    @classmethod
    def build(cls, N=128):
        """Creates a grid with N nodes per side.

        Args:
            N: Number of nodes per side.

        Returns:
            The grid.
        """
        x = np.linspace(-1.0, 1.0, N)
        X, Y = np.meshgrid(x, x, indexing="ij")
        return cls(N, x, x[1] - x[0], X, Y)

    @property
    def n(self):
        """Number of interior unknowns, (N - 2)^2."""
        return (self.N - 2) ** 2

    def to_full(self, u):
        """Expands the interior state vector to the full node array.

        Args:
            u: Interior relief values, shape ((N - 2)^2,).

        Returns:
            Relief on every node, shape (N, N), with zeros on the boundary.
        """
        U = np.zeros((self.N, self.N))
        U[1:-1, 1:-1] = u.reshape(self.N - 2, self.N - 2)
        return U

    def to_interior(self, U):
        """Flattens the interior of a full node array into a state vector.

        Args:
            U: Values on every node, shape (N, N).

        Returns:
            Interior values, shape ((N - 2)^2,).
        """
        return U[1:-1, 1:-1].ravel()


def smoothstep(t):
    """Cubic that falls from 1 at t = 0 to 0 at t = 1 with zero end slopes.

    Args:
        t: Points in [0, 1].

    Returns:
        1 - 3 t^2 + 2 t^3 at each point.
    """
    return 1.0 - 3.0 * t**2 + 2.0 * t**3


def fresh_profile(r):
    """Fresh crater relief in units of D.

    Args:
        r: Radius fraction 2 sqrt(x^2 + y^2), with the rim at r = 1.

    Returns:
        Relief above the regional plane at each radius, same shape as r.
    """
    z = np.zeros_like(r)
    bowl = r <= 1.0
    ejecta = (r > 1.0) & (r <= R_EJECTA)
    z[bowl] = RIM - DEPTH * smoothstep(r[bowl])
    z[ejecta] = RIM * smoothstep((r[ejecta] - 1.0) / (R_EJECTA - 1.0))
    return z


def initial_condition(grid):
    """Fresh crater on the interior nodes.

    Args:
        grid: The node grid.

    Returns:
        Initial state vector u0, shape ((N - 2)^2,).
    """
    r = 2.0 * np.hypot(grid.X, grid.Y)
    return grid.to_interior(fresh_profile(r))


def flux_multiplier(S2, Sc=SC_DEG, n=N_EXP):
    """Slope-dependent multiplier g on the base diffusivity.

    Args:
        S2: Squared slope |grad h|^2.
        Sc: Critical slope angle in degrees. np.inf gives the linear model.
        n: Flux exponent.

    Returns:
        g(S) = 1 / (1 - (S / tan Sc)^n), capped at G_MAX.
    """
    if np.isinf(Sc):
        return np.ones_like(S2)
    ratio2 = S2 / np.tan(np.radians(Sc)) ** 2
    return 1.0 / np.maximum(1.0 - ratio2 ** (n / 2), 1.0 / G_MAX)


def surface(u, grid, s0):
    """Full scaled surface h = s0 x + u on every node.

    Args:
        u: Interior relief, shape ((N - 2)^2,).
        grid: The node grid.
        s0: Regional slope.

    Returns:
        Surface height on every node, shape (N, N).
    """
    return s0 * grid.X + grid.to_full(u)


def face_fluxes(h, dx, Sc=SC_DEG, n=N_EXP):
    """Regolith flux through the east and north face of every cell.

    The normal slope is a two-point difference across the face and the
    tangential slope is the average of the central differences at the two
    nodes that share the face.

    Args:
        h: Surface height on every node, shape (N, N).
        dx: Node spacing.
        Sc: Critical slope angle in degrees.
        n: Flux exponent.

    Returns:
        A tuple (qx, qy) where qx has shape (N - 1, N - 2) and holds the flux
        q^x at faces i + 1/2 for interior j, and qy has shape (N - 2, N - 1)
        and holds q^y at faces j + 1/2 for interior i.
    """
    hx = (h[1:, 1:-1] - h[:-1, 1:-1]) / dx
    cy = (h[:, 2:] - h[:, :-2]) / (2.0 * dx)
    hy = 0.5 * (cy[1:] + cy[:-1])
    qx = -flux_multiplier(hx**2 + hy**2, Sc, n) * hx

    hy = (h[1:-1, 1:] - h[1:-1, :-1]) / dx
    cx = (h[2:] - h[:-2]) / (2.0 * dx)
    hx = 0.5 * (cx[:, 1:] + cx[:, :-1])
    qy = -flux_multiplier(hx**2 + hy**2, Sc, n) * hy
    return qx, qy


def rhs(u, grid, s0, Sc=SC_DEG, n=N_EXP):
    """Right side f(u; s0) of the FOM, the cell flux balance at every node.

    Args:
        u: Interior relief, shape ((N - 2)^2,).
        grid: The node grid.
        s0: Regional slope.
        Sc: Critical slope angle in degrees.
        n: Flux exponent.

    Returns:
        du/dtau on the interior nodes, shape ((N - 2)^2,).
    """
    qx, qy = face_fluxes(surface(u, grid, s0), grid.dx, Sc, n)
    dudt = (qx[:-1] - qx[1:]) / grid.dx + (qy[:, :-1] - qy[:, 1:]) / grid.dx
    return dudt.ravel()


def jacobian_sparsity(grid):
    """Sparsity pattern of df/du for the implicit solver.

    Args:
        grid: The node grid.

    Returns:
        Sparse (n, n) matrix that is nonzero wherever node k can affect node l,
        the 3 x 3 block of neighbors around each node.
    """
    m = grid.N - 2
    T = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(m, m))
    return sp.kron(T, T, format="csr")


def solve(grid, s0, tau, Sc=SC_DEG, n=N_EXP, rtol=1e-6, atol=1e-8):
    """Integrates the FOM from the fresh crater with BDF.

    Args:
        grid: The node grid.
        s0: Regional slope.
        tau: Increasing output times, starting at 0.
        Sc: Critical slope angle in degrees. np.inf gives the linear model.
        n: Flux exponent.
        rtol: Relative tolerance of the solver.
        atol: Absolute tolerance of the solver.

    Returns:
        Snapshot matrix with one state per column, shape ((N - 2)^2, len(tau)).

    Raises:
        RuntimeError: If the solver fails.
    """
    sol = solve_ivp(
        lambda t, u: rhs(u, grid, s0, Sc, n),
        (tau[0], tau[-1]),
        initial_condition(grid),
        method="BDF",
        t_eval=tau,
        jac_sparsity=jacobian_sparsity(grid),
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def crater_depth(u):
    """Crater depth below the rim in units of D, measured above the plane.

    Args:
        u: Relief state vector.

    Returns:
        max(u) - min(u).
    """
    return u.max() - u.min()


def run_fom(s0=0.2, N=128, tau_max=0.4, n_tau=80, linear=False, rtol=1e-6, atol=1e-8):
    """Runs one FOM simulation from the fresh crater.

    The output times are tau = 0 followed by n_tau points spaced
    logarithmically from 1e-4 to tau_max, since the crater changes fastest
    when it is young.

    Args:
        s0: Regional slope.
        N: Number of nodes per side.
        tau_max: Final dimensionless time.
        n_tau: Number of output times after tau = 0.
        linear: If True, uses the linear model with g = 1.
        rtol: Relative tolerance of the solver.
        atol: Absolute tolerance of the solver.

    Returns:
        A tuple (grid, tau, Y, seconds) with the grid, the output times of
        shape (n_tau + 1,), the snapshot matrix of shape ((N - 2)^2, n_tau + 1)
        and the wall time of the solve in seconds.
    """
    grid = Grid.build(N)
    tau = np.concatenate([[0.0], np.geomspace(1e-4, tau_max, n_tau)])
    Sc = np.inf if linear else SC_DEG
    t0 = time.perf_counter()
    Y = solve(grid, s0, tau, Sc=Sc, rtol=rtol, atol=atol)
    return grid, tau, Y, time.perf_counter() - t0

