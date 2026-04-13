"""Main Simulation class for SeisCycle.

Ties together fault geometry, interaction matrices, friction physics, and
the ODE integrator.  Supports both :class:`~seiscycle.friction.RateStateAging`
and :class:`~seiscycle.friction.ThixotropicInertial` friction models via a
unified interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from seiscycle.friction import FrictionModel, RateStateAging, ThixotropicInertial
from seiscycle.geometry import Fault
from seiscycle.kernels import build_matrices


@dataclass
class SimulationResult:
    """Container for ODE integrator output.

    Attributes:
        t: Time array [s], shape (n_steps,).
        D: Slip array [m], shape (n_elements, n_steps).
        state: Friction state array, shape (state_size, n_elements, n_steps).
        V: Slip velocity [m/s], shape (n_elements, n_steps).
        tau: Shear stress [Pa], shape (n_elements, n_steps).
        sigma_n: Normal stress [Pa], shape (n_elements, n_steps).
        success: Whether the integrator converged.
        message: Integrator status message.
    """

    t: NDArray[np.float64]
    D: NDArray[np.float64]
    state: NDArray[np.float64]
    V: NDArray[np.float64]
    tau: NDArray[np.float64]
    sigma_n: NDArray[np.float64]
    success: bool
    message: str


class Simulation:
    """2D earthquake-sequence simulation on a planar fault in a half-space.

    Assembles the boundary-element stiffness matrices, sets up initial
    conditions, and drives the ODE integrator.

    Args:
        fault: A :class:`~seiscycle.geometry.Fault` describing the geometry.
        friction: A :class:`~seiscycle.friction.FrictionModel` instance.
        Vp: Plate (loading) velocity [m/s].
        sigma_n0: Background effective normal stress [Pa] (scalar or length-n array).
        tau0: Background shear stress [Pa] (scalar or length-n array).
        G: Shear modulus [Pa] (default 30 GPa).
        nu: Poisson's ratio (default 0.25).
        n_jobs: Workers for parallel matrix assembly (-1 = all CPUs).
        verbose: Print kernel assembly info and simulation progress by default.

    Example::

        fault = Fault(n_elements=100, ds=1000.0, dip_angle=30.0, z_top=0.0)
        friction = RateStateAging(V0=1e-6, f0=0.6, a=0.01, b=0.015,
                                  L=0.01, eta=1e6, sigma_n=50e6)
        sim = Simulation(fault, friction, Vp=1e-9)
        result = sim.run(t_span=(0, 3e9))
    """

    def __init__(
        self,
        fault: Fault,
        friction: FrictionModel,
        Vp: float,
        sigma_n0: Union[float, NDArray[np.float64]] = 50.0e6,
        tau0: Union[float, NDArray[np.float64]] = 30.0e6,
        G: float = 30.0e9,
        nu: float = 0.25,
        n_jobs: int = -1,
        verbose: bool = True,
    ) -> None:
        self.fault = fault
        self.friction = friction
        self.Vp = Vp
        self.n = fault.n
        self.G = G
        self.nu = nu

        # Background stresses (broadcast to length-n arrays)
        self.sigma_n0: NDArray[np.float64] = np.broadcast_to(
            np.asarray(sigma_n0, dtype=np.float64), (self.n,)
        ).copy()
        self.tau0: NDArray[np.float64] = np.broadcast_to(
            np.asarray(tau0, dtype=np.float64), (self.n,)
        ).copy()

        # Assemble stiffness matrices
        self.K_ss, self.K_sn, self.K_ns, self.K_nn = build_matrices(
            fault, G=G, nu=nu, n_jobs=n_jobs, verbose=verbose
        )

        # Initial conditions
        self._D0 = np.zeros(self.n, dtype=np.float64)
        self._state0 = friction.initial_state(self.n)

    # ------------------------------------------------------------------
    # Initial condition override
    # ------------------------------------------------------------------

    def set_initial_state(
        self,
        state: NDArray[np.float64],
        D0: Optional[NDArray[np.float64]] = None,
    ) -> None:
        """Override the default initial conditions before calling :meth:`run`.

        Args:
            state: Full friction state array of shape (state_size, n).
                   For RSF this is ψ; for Thixotropic this is [V, λ].
            D0: Initial slip array [m], shape (n,).  Defaults to zero.
        """
        if state.shape != self._state0.shape:
            raise ValueError(
                f"state shape {state.shape} does not match expected "
                f"{self._state0.shape}"
            )
        self._state0 = state.copy()
        if D0 is not None:
            if D0.shape != (self.n,):
                raise ValueError(f"D0 shape {D0.shape} must be ({self.n},)")
            self._D0 = D0.copy()

    # ------------------------------------------------------------------
    # State vector packing / unpacking
    # ------------------------------------------------------------------

    def _pack(
        self,
        D: NDArray[np.float64],
        state: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Flatten [D (n,), state (state_size, n)] → 1-D vector."""
        return np.concatenate([D, state.ravel()])

    def _unpack(
        self, y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Unpack 1-D integrator vector → (D, state)."""
        n = self.n
        s = self.friction.state_size
        D = y[:n]
        state = y[n:].reshape(s, n)
        return D, state

    # ------------------------------------------------------------------
    # RHS function for the ODE integrator
    # ------------------------------------------------------------------

    def _rhs(self, t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute dy/dt for scipy.integrate.solve_ivp.

        Args:
            t: Current time [s].
            y: Packed state vector.

        Returns:
            Time derivative of the packed state vector.
        """
        D, state = self._unpack(y)

        # ---- Cumulative tectonic loading + elastic interaction ----
        # τ_qs = τ₀ + K_ss · D_load − K_ss · D
        # where D_load = Vp * t * ones (uniform backslip loading)
        D_load = self.Vp * t  # scalar; broadcast in matmul
        tau_qs = self.tau0 + self.K_ss @ (D_load - D)
        sigma_n = self.sigma_n0 + self.K_sn @ (D_load - D)

        # ---- Friction physics ----
        if isinstance(self.friction, ThixotropicInertial):
            V = self.friction.slip_rate(tau_qs, state, sigma_n)
            d_state = self.friction.state_rhs(V, state, tau_qs=tau_qs)
        else:
            V = self.friction.slip_rate(tau_qs, state, sigma_n)
            d_state = self.friction.state_rhs(V, state)

        dD_dt = V
        return self._pack(dD_dt, d_state)

    # ------------------------------------------------------------------
    # Public run method
    # ------------------------------------------------------------------

    def run(
        self,
        t_span: tuple[float, float],
        method: str = "RK45",
        rtol: float = 1e-7,
        atol: float = 1e-10,
        max_step: float = np.inf,
        t_eval: Optional[NDArray[np.float64]] = None,
        verbose: bool = False,
        report_every: int = 500,
    ) -> SimulationResult:
        """Run the simulation over *t_span*.

        For stiff thixotropic systems, pass ``method='LSODA'`` or
        ``method='BDF'``.

        Args:
            t_span: (t_start, t_end) in seconds.
            method: ODE solver method (RK45, LSODA, BDF, …).
            rtol: Relative tolerance.
            atol: Absolute tolerance.
            max_step: Maximum time step [s].
            t_eval: Optional array of times at which to save the solution.
            verbose: Print progress to stdout as the simulation advances.
            report_every: Print a line every this many RHS evaluations
                (default 500).  Step-based reporting naturally clusters output
                during earthquakes (many small steps) without flooding the log
                during the slow interseismic phase (few large steps).
                Ignored when ``verbose`` is False.

        Returns:
            A :class:`SimulationResult` with all outputs.
        """
        y0 = self._pack(self._D0, self._state0)

        t_start, t_end = t_span
        t_total = t_end - t_start

        if verbose:
            _YEAR = 365.25 * 24 * 3600
            # [step_count, steps_since_last_report]
            _counters = [0, 0]

            def _rhs_verbose(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
                _counters[0] += 1
                _counters[1] += 1
                if _counters[1] >= report_every:
                    pct = 100.0 * (t - t_start) / t_total
                    print(
                        f"  t = {t/_YEAR:10.3f} yr"
                        f"  ({pct:5.1f} %)"
                        f"  [{_counters[1]} steps]",
                        flush=True,
                    )
                    _counters[1] = 0
                return self._rhs(t, y)

            rhs_fn = _rhs_verbose
        else:
            rhs_fn = self._rhs

        sol = solve_ivp(
            rhs_fn,
            t_span,
            y0,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            t_eval=t_eval,
            dense_output=False,
        )

        if verbose:
            _YEAR = 365.25 * 24 * 3600
            print(
                f"  Done — t = {sol.t[-1]/_YEAR:.3f} yr"
                f"  |  {_counters[0]} total RHS evals"
                f"  |  {len(sol.t)} accepted steps",
                flush=True,
            )

        n_steps = len(sol.t)
        n = self.n
        s = self.friction.state_size

        D_out = np.empty((n, n_steps), dtype=np.float64)
        state_out = np.empty((s, n, n_steps), dtype=np.float64)
        V_out = np.empty((n, n_steps), dtype=np.float64)
        tau_out = np.empty((n, n_steps), dtype=np.float64)
        sn_out = np.empty((n, n_steps), dtype=np.float64)

        for k in range(n_steps):
            D_k, state_k = self._unpack(sol.y[:, k])
            D_out[:, k] = D_k
            state_out[:, :, k] = state_k

            D_load = self.Vp * sol.t[k]
            tau_qs = self.tau0 + self.K_ss @ (D_load - D_k)
            sigma_n = self.sigma_n0 + self.K_sn @ (D_load - D_k)
            tau_out[:, k] = tau_qs
            sn_out[:, k] = sigma_n

            if isinstance(self.friction, ThixotropicInertial):
                V_out[:, k] = self.friction.slip_rate(tau_qs, state_k, sigma_n)
            else:
                V_out[:, k] = self.friction.slip_rate(tau_qs, state_k, sigma_n)

        return SimulationResult(
            t=sol.t,
            D=D_out,
            state=state_out,
            V=V_out,
            tau=tau_out,
            sigma_n=sn_out,
            success=sol.success,
            message=sol.message,
        )
