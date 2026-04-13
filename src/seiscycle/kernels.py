"""Boundary-element kernel calculations for SeisCycle.

Implements the ``D2dip2`` point-source stress kernel (edge-dislocation in a
2D half-space, image-source method) and parallel assembly of the four
interaction matrices K_ss, K_sn, K_ns, K_nn.

Physical convention
-------------------
- Coordinates: x horizontal, y depth (positive downward).
- Free surface at y = 0.
- Dip angle δ measured from horizontal.
- Shear modulus G, Poisson's ratio ν.

References
----------
Segall & Rice (1995); HBI Fortran code ``D2dip2``.
"""

from __future__ import annotations

import math
import time
from typing import Tuple

import numba
import numpy as np
from joblib import Parallel, cpu_count, delayed
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Numba kernel: point-source stress at (X, Y) due to dislocation tip at (xs, ys)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _point_stress(
    X: float,
    Y: float,
    xs: float,
    ys: float,
    delta: float,
    C: float,
) -> Tuple[float, float, float]:
    """Stress tensor at (X,Y) from an edge-dislocation tip at (xs,ys).

    Implements the half-space solution using the image-source method
    (real source at (xs, ys), image source at (xs, -ys)).

    Args:
        X: Receiver x-coordinate [m].
        Y: Receiver y-coordinate (depth, +down) [m].
        xs: Source x-coordinate [m].
        ys: Source y-coordinate (depth, +down) [m].
        delta: Dip angle of the source element [rad].
        C: Pre-factor G / (2π(1-ν)).

    Returns:
        (sigma_xx, sigma_yy, sigma_xy): Stress components [Pa / (unit slip)].
    """
    dx = X - xs
    dym = Y - ys    # Δy for real source
    dyp = Y + ys    # Δy for image source (reflected at y=0)

    r1sq = dx * dx + dym * dym
    r2sq = dx * dx + dyp * dyp

    # Guard against singularity at source point
    if r1sq < 1e-30:
        return 0.0, 0.0, 0.0

    r1_4 = r1sq * r1sq
    r2_4 = r2sq * r2sq
    r2_6 = r2_4 * r2sq

    cos_d = math.cos(delta)
    sin_d = math.sin(delta)

    # ---- sigma_xx ----
    # Shear-dislocation (cos δ) term
    s1_xx = cos_d * C * (
        dym * (dym * dym + 3.0 * dx * dx) / r1_4
        - dyp * (dyp * dyp + 3.0 * dx * dx) / r2_4
        + 2.0 * ys / r2_6 * (
            6.0 * Y * dyp * dx * dx - dym * dyp ** 3 - dx ** 4
        )
    )
    # Tensile-dislocation (sin δ) term
    s2_xx = sin_d * C * (
        dx * (dym * dym - dx * dx) / r1_4
        - dx * (dyp * dyp - dx * dx) / r2_4
        + 4.0 * ys * dx / r2_6 * (
            (2.0 * ys - Y) * dyp * dyp + (3.0 * Y + 2.0 * ys) * dx * dx
        )
    )
    sigma_xx = s1_xx + s2_xx

    # ---- sigma_yy ----
    s1_yy = cos_d * C * (
        - dym * (3.0 * dx * dx - dym * dym) / r1_4
        + dyp * (3.0 * dx * dx - dyp * dyp) / r2_4
        + 2.0 * ys / r2_6 * (
            6.0 * Y * dyp * dx * dx - dyp * (dyp * dyp + 3.0 * dx * dx)
        )
    )
    s2_yy = sin_d * C * (
        - dx * (dym * dym - dx * dx) / r1_4
        + dx * (dyp * dyp - dx * dx) / r2_4
        - 4.0 * ys * dx / r2_6 * (
            (2.0 * ys - Y) * dyp * dyp + (3.0 * Y + 2.0 * ys) * dx * dx
        )
    )
    sigma_yy = s1_yy + s2_yy

    # ---- sigma_xy ----
    s1_xy = cos_d * C * (
        dx * (dx * dx - dym * dym) / r1_4
        - dx * (dx * dx - dyp * dyp) / r2_4
        + 2.0 * ys * dx / r2_6 * (
            (3.0 * Y + 2.0 * ys) * dyp * dyp
            - Y * dx * dx
            - 2.0 * ys * (dyp * dyp - dx * dx)
        )
    )
    s2_xy = sin_d * C * (
        dym * (dym * dym - dx * dx) / r1_4
        - dyp * (dyp * dyp - dx * dx) / r2_4
        + 2.0 * ys / r2_6 * (
            dyp * (dyp * dyp - 3.0 * dx * dx)
            + Y * (3.0 * dx * dx - dyp * dyp)
            - 2.0 * ys * (dyp * dyp - dx * dx)
        )
    )
    sigma_xy = s1_xy + s2_xy

    return sigma_xx, sigma_yy, sigma_xy


@numba.njit(cache=True)
def _segment_stress(
    X: float,
    Y: float,
    x_left: float,
    y_left: float,
    x_right: float,
    y_right: float,
    delta: float,
    C: float,
) -> Tuple[float, float, float]:
    """Net stress at (X,Y) from a finite segment via endpoint difference.

    Σ_segment = Σ(right_tip) − Σ(left_tip).

    Args:
        X: Receiver x [m].
        Y: Receiver y (depth) [m].
        x_left, y_left: Shallow (left) tip coordinates [m].
        x_right, y_right: Deep (right) tip coordinates [m].
        delta: Dip angle [rad].
        C: Kernel pre-factor G/(2π(1-ν)).

    Returns:
        (dsxx, dsyy, dsxy): Net stress components [Pa / (unit slip)].
    """
    sxx_r, syy_r, sxy_r = _point_stress(X, Y, x_right, y_right, delta, C)
    sxx_l, syy_l, sxy_l = _point_stress(X, Y, x_left, y_left, delta, C)
    return sxx_r - sxx_l, syy_r - syy_l, sxy_r - sxy_l


@numba.njit(cache=True)
def _resolve_stress(
    sxx: float,
    syy: float,
    sxy: float,
    alpha: float,
) -> Tuple[float, float]:
    """Project stress tensor onto a fault plane with dip alpha [rad].

    Args:
        sxx, syy, sxy: Cartesian stress tensor components.
        alpha: Receiver element dip angle [rad].

    Returns:
        (tau_s, sigma_n): Shear stress and normal stress on the fault plane.
        Positive tau_s = right-lateral shear; positive sigma_n = compressive.
    """
    sin2a = math.sin(2.0 * alpha)
    cos2a = math.cos(2.0 * alpha)
    tau_s = -0.5 * (sxx - syy) * sin2a + sxy * cos2a
    sigma_n = -0.5 * (sxx + syy) + 0.5 * (sxx - syy) * cos2a + sxy * sin2a
    return tau_s, sigma_n


# ---------------------------------------------------------------------------
# Row-wise assembly (called by joblib workers)
# ---------------------------------------------------------------------------

def _build_row(
    i: int,
    xc: NDArray[np.float64],
    yc: NDArray[np.float64],
    xl: NDArray[np.float64],
    yl: NDArray[np.float64],
    xr: NDArray[np.float64],
    yr: NDArray[np.float64],
    delta: float,
    C: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute the i-th row of all four interaction matrices.

    Args:
        i: Receiver element index.
        xc, yc: Centre coordinates of all receiver elements.
        xl, yl, xr, yr: Endpoint arrays for all source elements.
        delta: Uniform dip angle [rad].
        C: Kernel pre-factor.

    Returns:
        (kss_row, ksn_row, kns_row, knn_row): 1-D arrays of length N.
    """
    n = len(xc)
    kss = np.empty(n)
    ksn = np.empty(n)
    kns = np.zeros(n)
    knn = np.zeros(n)
    xi, yi = xc[i], yc[i]
    for j in range(n):
        sxx, syy, sxy = _segment_stress(
            xi, yi, xl[j], yl[j], xr[j], yr[j], delta, C
        )
        tau, sn = _resolve_stress(sxx, syy, sxy, delta)
        kss[j] = tau
        ksn[j] = sn
    return kss, ksn, kns, knn


def build_matrices(
    fault: "seiscycle.geometry.Fault",  # type: ignore[name-defined]
    G: float = 30.0e9,
    nu: float = 0.25,
    n_jobs: int = -1,
    verbose: bool = True,
) -> Tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Assemble the four N×N interaction matrices in parallel.

    Args:
        fault: A :class:`~seiscycle.geometry.Fault` instance.
        G: Shear modulus [Pa] (default 30 GPa).
        nu: Poisson's ratio (default 0.25).
        n_jobs: Parallel workers for joblib (-1 = all CPUs).
        verbose: Print assembly info and timing (default True).

    Returns:
        (K_ss, K_sn, K_ns, K_nn): Four N×N arrays [Pa/m].
        K_ss[i,j] = shear stress on element i from unit slip on j.
        K_sn[i,j] = normal stress on element i from unit slip on j.
        K_ns and K_nn are zero for a purely shear-slip fault.
    """
    n = fault.n
    C = G / (2.0 * math.pi * (1.0 - nu))
    delta = fault.dip_rad
    n_workers = cpu_count() if n_jobs == -1 else n_jobs

    if verbose:
        depth_top = fault.z_top / 1e3
        depth_bot = (fault.z_top + fault.n * fault.ds * math.sin(delta)) / 1e3
        mem_mb = 4 * n * n * 8 / 1e6   # 4 matrices × N² × float64
        print(
            f"Elastic kernel assembly\n"
            f"  Elements   : {n}  (ds = {fault.ds/1e3:.3f} km,  dip = {fault.dip_angle:.1f}°)\n"
            f"  Depth range: {depth_top:.2f} – {depth_bot:.2f} km\n"
            f"  Rheology   : G = {G/1e9:.1f} GPa,  ν = {nu:.2f}\n"
            f"  Matrix size: {n}×{n}  ({mem_mb:.1f} MB total)\n"
            f"  Workers    : {n_workers}",
            flush=True,
        )

    xl, yl, xr, yr = fault.endpoints()
    xc, yc = fault.centers_x, fault.centers_y

    t0 = time.perf_counter()
    rows = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_build_row)(i, xc, yc, xl, yl, xr, yr, delta, C)
        for i in range(n)
    )
    elapsed = time.perf_counter() - t0

    K_ss = np.empty((n, n), dtype=np.float64)
    K_sn = np.empty((n, n), dtype=np.float64)
    K_ns = np.zeros((n, n), dtype=np.float64)
    K_nn = np.zeros((n, n), dtype=np.float64)

    for i, (kss_row, ksn_row, kns_row, knn_row) in enumerate(rows):
        K_ss[i] = kss_row
        K_sn[i] = ksn_row
        K_ns[i] = kns_row
        K_nn[i] = knn_row

    if verbose:
        # Stiffness scale: median |K_ss| off-diagonal gives the typical
        # elastic coupling between neighbouring elements.
        off_diag = K_ss[~np.eye(n, dtype=bool)]
        print(
            f"  Done in {elapsed:.2f} s\n"
            f"  K_ss  range : [{K_ss.min():.3e},  {K_ss.max():.3e}] Pa/m\n"
            f"  K_ss  median off-diag |K| : {np.median(np.abs(off_diag)):.3e} Pa/m\n"
            f"  K_sn  range : [{K_sn.min():.3e},  {K_sn.max():.3e}] Pa/m",
            flush=True,
        )

    return K_ss, K_sn, K_ns, K_nn
