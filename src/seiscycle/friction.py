"""Friction model hierarchy for SeisCycle.

Provides:
- :class:`FrictionModel`: Abstract base.
- :class:`RateStateAging`: Quasi-static rate-and-state with aging law.
- :class:`ThixotropicInertial`: Second-order inertial model with structure variable λ.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Union

import numba
import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Numba-compiled parallel velocity solver for Rate-and-State
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _illinois_rsf(
    tau_qs: float,
    psi: float,
    sn: float,
    V0: float,
    a: float,
    eta: float,
    tol: float = 1e-13,
) -> float:
    """Illinois root-finder for the RSF force-balance equation (single element).

    Solves f(V) = τ_qs − σ_n · a · arcsinh(V/(2V₀) · exp(ψ/a)) − η·V = 0.

    The Illinois algorithm is a superlinearly convergent bracketed method
    that avoids the slow convergence of bisection while remaining robust.
    It is equivalent to a modified Regula Falsi with a halving correction
    that prevents stagnation on one side of the bracket.

    Args:
        tau_qs: Quasi-static shear stress [Pa].
        psi: State variable ψ.
        sn: Effective normal stress [Pa].
        V0: Reference velocity [m/s].
        a: Direct-effect RSF parameter.
        eta: Radiation-damping coefficient [Pa·s/m].
        tol: Convergence tolerance on |f(V)| [Pa].

    Returns:
        Slip velocity V [m/s].
    """
    exp_psi_a = math.exp(psi / a)
    inv_2V0 = 0.5 / V0

    def f(V: float) -> float:
        return tau_qs - sn * a * math.asinh(V * inv_2V0 * exp_psi_a) - eta * V

    # Bracket: V=0 always gives f>0 for a loaded fault.
    # Upper bound chosen so f < 0.
    va = 0.0
    fa = f(va)

    vb = max(1e2, abs(tau_qs) / (eta if eta > 0.0 else 1.0))
    fb = f(vb)

    # If bracket is invalid (e.g. very low stress), return near-zero velocity
    if fa * fb > 0.0:
        return 1e-20

    vc = vb
    fc = fb

    for _ in range(64):
        # False position (Regula Falsi) step
        vc = va - fa * (vb - va) / (fb - fa)
        fc = f(vc)

        if abs(fc) < tol:
            return vc

        if fa * fc < 0.0:
            # Root in [va, vc]: b moves to c; retain a → halve fa (Illinois)
            vb, fb = vc, fc
            fa *= 0.5
        else:
            # Root in [vc, vb]: a moves to c; retain b → halve fb (Illinois)
            va, fa = vc, fc
            fb *= 0.5

    return vc


@numba.njit(parallel=True, cache=True)
def _slip_rate_parallel(
    tau_qs: NDArray[np.float64],
    psi: NDArray[np.float64],
    sn: NDArray[np.float64],
    V0: float,
    a: float,
    eta: float,
) -> NDArray[np.float64]:
    """Parallel velocity solve over all N elements.

    Each element's root-find is independent — this is the direct analogue
    of HBI's ``!$omp parallel do`` loop over local elements inside ``derivs``.

    Args:
        tau_qs: Quasi-static shear stress [Pa], shape (n,).
        psi: State variable ψ, shape (n,).
        sn: Effective normal stress [Pa], shape (n,).
        V0: Reference velocity [m/s].
        a: Direct-effect RSF parameter.
        eta: Radiation-damping coefficient [Pa·s/m].

    Returns:
        Slip velocity V [m/s], shape (n,).
    """
    n = len(tau_qs)
    V = np.empty(n, dtype=np.float64)
    for i in numba.prange(n):
        V[i] = _illinois_rsf(tau_qs[i], psi[i], sn[i], V0, a, eta)
    return V


@numba.njit(parallel=True, cache=True)
def _slip_rate_parallel_spatial(
    tau_qs: NDArray[np.float64],
    psi: NDArray[np.float64],
    sn: NDArray[np.float64],
    V0: float,
    a_arr: NDArray[np.float64],
    eta: float,
) -> NDArray[np.float64]:
    """Parallel velocity solve with per-element direct-effect parameter a.

    Used when ``a`` varies spatially along the fault (e.g., BP3 benchmark),
    passing the per-element value into each ``_illinois_rsf`` call.

    Args:
        tau_qs: Quasi-static shear stress [Pa], shape (n,).
        psi: State variable ψ, shape (n,).
        sn: Effective normal stress [Pa], shape (n,).
        V0: Reference velocity [m/s].
        a_arr: Per-element direct-effect parameter, shape (n,).
        eta: Radiation-damping coefficient [Pa·s/m].

    Returns:
        Slip velocity V [m/s], shape (n,).
    """
    n = len(tau_qs)
    V = np.empty(n, dtype=np.float64)
    for i in numba.prange(n):
        V[i] = _illinois_rsf(tau_qs[i], psi[i], sn[i], V0, a_arr[i], eta)
    return V


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class FrictionModel(ABC):
    """Abstract base class for all friction models.

    Subclasses must implement :meth:`state_size`, :meth:`initial_state`,
    :meth:`slip_rate`, and :meth:`state_rhs`.
    """

    @property
    @abstractmethod
    def state_size(self) -> int:
        """Number of state variables per element (excluding displacement D)."""
        ...

    @abstractmethod
    def initial_state(self, n: int) -> NDArray[np.float64]:
        """Return the initial state array of shape (state_size, n).

        Args:
            n: Number of fault elements.

        Returns:
            2-D array with shape (state_size, n).
        """
        ...

    @abstractmethod
    def slip_rate(
        self,
        tau_qs: NDArray[np.float64],
        state: NDArray[np.float64],
        sn: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute slip velocity V for each element.

        Args:
            tau_qs: Quasi-static shear stress [Pa], shape (n,).
            state: State variables, shape (state_size, n).
            sn: Effective normal stress [Pa], shape (n,).

        Returns:
            Slip velocity array [m/s], shape (n,).
        """
        ...

    @abstractmethod
    def state_rhs(
        self,
        V: NDArray[np.float64],
        state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Time derivative of state variables.

        Args:
            V: Slip velocity [m/s], shape (n,).
            state: State variables, shape (state_size, n).

        Returns:
            d(state)/dt, shape (state_size, n).
        """
        ...


# ---------------------------------------------------------------------------
# Rate-and-State (Aging law, quasi-static)
# ---------------------------------------------------------------------------

@dataclass
class RateStateAging(FrictionModel):
    """Rate-and-state friction with Dieterich–Ruina aging (slowness) law.

    The governing equations are:

    Force balance (radiation damping):
        τ_qs − η V = σ_n · a · arcsinh(V / (2 V₀) · exp(ψ / a))

    State evolution:
        dψ/dt = (b V₀ / L) · (exp((f₀ − ψ) / b) − V / V₀)

    The velocity solve is parallelised via a Numba-compiled Illinois
    root-finder (``numba.prange`` over all N elements) — the direct
    equivalent of HBI's ``!$omp parallel do`` inside ``derivs``.

    Args:
        V0: Reference velocity [m/s].
        f0: Reference friction coefficient.
        a: Direct-effect parameter.
        b: Evolution-effect parameter.
        L: Characteristic slip distance [m].
        eta: Radiation-damping coefficient [Pa·s/m].
        sigma_n: Effective normal stress [Pa] (scalar or array of length n).
        Vinit: Initial slip velocity [m/s].
    """

    V0: float
    f0: float
    a: Union[float, NDArray[np.float64]]
    b: float
    L: float
    eta: float
    sigma_n: Union[float, NDArray[np.float64]]
    Vinit: float = 1e-9

    @property
    def state_size(self) -> int:
        return 1  # ψ per element

    def initial_state(self, n: int) -> NDArray[np.float64]:
        """Initialise ψ at steady-state for V = Vinit.

        Returns:
            Array of shape (1, n).
        """
        psi0 = self.f0 - self.b * math.log(self.Vinit / self.V0)
        return np.full((1, n), psi0, dtype=np.float64)

    def slip_rate(
        self,
        tau_qs: NDArray[np.float64],
        state: NDArray[np.float64],
        sn: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Parallel velocity solve over all N elements.

        Dispatches to the scalar-a or per-element-a Numba kernel depending
        on whether ``self.a`` is a float or an array.  Both kernels use
        ``numba.prange`` to distribute the N independent Illinois root-finds
        across all available CPU cores.

        Args:
            tau_qs: Quasi-static shear stress [Pa], shape (n,).
            state: State array, shape (1, n) — ψ values.
            sn: Effective normal stress [Pa], shape (n,).

        Returns:
            Slip velocity [m/s], shape (n,).
        """
        if isinstance(self.a, np.ndarray):
            return _slip_rate_parallel_spatial(
                tau_qs, state[0], sn, self.V0, self.a, self.eta
            )
        return _slip_rate_parallel(
            tau_qs, state[0], sn, self.V0, self.a, self.eta
        )

    def state_rhs(
        self,
        V: NDArray[np.float64],
        state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Aging-law evolution for ψ.

        Args:
            V: Slip velocity [m/s], shape (n,).
            state: State array, shape (1, n).

        Returns:
            dψ/dt, shape (1, n).
        """
        psi = state[0]
        dpsi_dt = (self.b * self.V0 / self.L) * (
            np.exp((self.f0 - psi) / self.b) - V / self.V0
        )
        return dpsi_dt[np.newaxis, :]


# ---------------------------------------------------------------------------
# Thixotropic inertial model
# ---------------------------------------------------------------------------

@dataclass
class ThixotropicInertial(FrictionModel):
    """Second-order inertial thixotropic friction model.

    The governing equations are:

    Viscous stress:
        σ = (η₀ / w) · (1 + λⁿ) · V

    Equation of motion:
        m · dV/dt = τ_qs − σ

    Structure evolution:
        dλ/dt = 1/τ_c − α · λ · (V / w)

    The state vector per element is [V, λ] — velocity is a dynamic variable
    rather than being solved implicitly.

    Args:
        eta0: Limiting viscosity [Pa·s].
        tau_c: Characteristic aging time [s].
        alpha: Rejuvenation parameter.
        n_exp: Power-law exponent for viscosity structure.
        w: Fault-zone thickness [m].
        m: Mass per unit area [kg/m²].
        Vinit: Initial slip velocity [m/s].
        lam_init: Initial structure variable λ.
    """

    eta0: float
    tau_c: float
    alpha: float
    n_exp: float
    w: float
    m: float
    Vinit: float = 1e-9
    lam_init: float = 1.0

    @property
    def state_size(self) -> int:
        return 2  # [V, λ] per element

    def initial_state(self, n: int) -> NDArray[np.float64]:
        """Return initial [V, λ] state, shape (2, n).

        Args:
            n: Number of elements.

        Returns:
            Array of shape (2, n).
        """
        state = np.empty((2, n), dtype=np.float64)
        state[0] = self.Vinit
        state[1] = self.lam_init
        return state

    def slip_rate(
        self,
        tau_qs: NDArray[np.float64],
        state: NDArray[np.float64],
        sn: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return V directly from state (no implicit solve needed).

        Args:
            tau_qs: Not used (included for API compatibility).
            state: State array, shape (2, n). Row 0 is V.
            sn: Not used.

        Returns:
            Slip velocity [m/s], shape (n,).
        """
        return state[0].copy()

    def state_rhs(
        self,
        V: NDArray[np.float64],
        state: NDArray[np.float64],
        tau_qs: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute d[V, λ]/dt.

        Note: ``tau_qs`` is required for this model (unlike RSF) because
        the equation of motion needs it.

        Args:
            V: Slip velocity [m/s], shape (n,).
            state: State array [V, λ], shape (2, n).
            tau_qs: Quasi-static shear stress [Pa], shape (n,).

        Returns:
            d[V, λ]/dt, shape (2, n).
        """
        lam = state[1]
        if tau_qs is None:
            raise ValueError("ThixotropicInertial.state_rhs requires tau_qs")

        sigma = (self.eta0 / self.w) * (1.0 + lam ** self.n_exp) * V
        dV_dt = (tau_qs - sigma) / self.m
        dlam_dt = (1.0 / self.tau_c) - self.alpha * lam * (V / self.w)

        d_state = np.empty_like(state)
        d_state[0] = dV_dt
        d_state[1] = dlam_dt
        return d_state
