"""Unit tests for seiscycle.friction."""

import math

import numpy as np
import pytest

from seiscycle.friction import RateStateAging, ThixotropicInertial, _illinois_rsf, _slip_rate_parallel


# ---------------------------------------------------------------------------
# Shared parameters
# ---------------------------------------------------------------------------

RSF_PARAMS = dict(
    V0=1e-6, f0=0.6, a=0.010, b=0.015, L=0.01, eta=1e6, sigma_n=50e6, Vinit=1e-9
)

THIX_PARAMS = dict(
    eta0=1e12, tau_c=1e4, alpha=1e-3, n_exp=2.0, w=0.1, m=1e4,
    Vinit=1e-9, lam_init=1.0,
)


# ---------------------------------------------------------------------------
# RateStateAging
# ---------------------------------------------------------------------------

class TestIllinoisKernel:
    """Tests for the scalar Numba root-finder used by the parallel solver."""

    def test_steady_state_velocity(self):
        """At steady state, V should satisfy the force balance exactly."""
        V0, a, eta, sn = 1e-6, 0.010, 1e6, 50e6
        # At steady state: psi_ss = f0 - b*log(V/V0), and tau = sn*a*arcsinh(...)
        V_true = 1e-9
        f0, b = 0.6, 0.015
        psi_ss = f0 - b * math.log(V_true / V0)
        tau_qs = sn * a * math.asinh(V_true / (2 * V0) * math.exp(psi_ss / a)) + eta * V_true
        V_solved = _illinois_rsf(tau_qs, psi_ss, sn, V0, a, eta)
        assert abs(V_solved - V_true) / V_true < 1e-8

    def test_high_velocity_coseismic(self):
        """Solver should converge even at coseismic velocities (~1 m/s)."""
        V0, a, eta, sn = 1e-6, 0.010, 1e6, 50e6
        V_true = 0.5
        f0, b = 0.6, 0.015
        psi = f0 - b * math.log(V_true / V0)
        tau_qs = sn * a * math.asinh(V_true / (2 * V0) * math.exp(psi / a)) + eta * V_true
        V_solved = _illinois_rsf(tau_qs, psi, sn, V0, a, eta)
        assert abs(V_solved - V_true) / V_true < 1e-6

    def test_parallel_matches_scalar(self):
        """_slip_rate_parallel must agree with _illinois_rsf element-by-element."""
        V0, a, eta = 1e-6, 0.010, 1e6
        n = 50
        rng = np.random.default_rng(42)
        sn = np.full(n, 50e6)
        psi = np.full(n, 0.6)
        tau_qs = rng.uniform(25e6, 35e6, n)

        V_par = _slip_rate_parallel(tau_qs, psi, sn, V0, a, eta)
        V_scalar = np.array([_illinois_rsf(tau_qs[i], psi[i], sn[i], V0, a, eta)
                              for i in range(n)])
        np.testing.assert_allclose(V_par, V_scalar, rtol=1e-10)


class TestRateStateAging:
    def setup_method(self):
        self.rsf = RateStateAging(**RSF_PARAMS)

    def test_state_size(self):
        assert self.rsf.state_size == 1

    def test_initial_state_shape(self):
        n = 20
        s = self.rsf.initial_state(n)
        assert s.shape == (1, n)

    def test_initial_state_steady(self):
        """ψ₀ = f₀ − b·log(Vinit/V0): at steady state dψ/dt = 0."""
        rsf = self.rsf
        n = 5
        s = rsf.initial_state(n)
        psi0 = s[0, 0]
        V_ss = np.full(n, rsf.Vinit)
        dpsi = rsf.state_rhs(V_ss, s)
        # At steady state the aging law gives dψ/dt ≈ 0
        assert np.allclose(dpsi, 0.0, atol=1e-6)

    def test_slip_rate_positive(self):
        rsf = self.rsf
        n = 5
        state = rsf.initial_state(n)
        tau_qs = np.full(n, 30e6)
        sn = np.full(n, 50e6)
        V = rsf.slip_rate(tau_qs, state, sn)
        assert np.all(V >= 0)

    def test_state_rhs_shape(self):
        rsf = self.rsf
        n = 10
        state = rsf.initial_state(n)
        V = np.full(n, rsf.Vinit)
        drhs = rsf.state_rhs(V, state)
        assert drhs.shape == (1, n)

    def test_slip_rate_increases_with_stress(self):
        rsf = self.rsf
        n = 3
        state = rsf.initial_state(n)
        sn = np.full(n, 50e6)
        V_low = rsf.slip_rate(np.full(n, 28e6), state, sn)
        V_high = rsf.slip_rate(np.full(n, 32e6), state, sn)
        assert np.all(V_high > V_low)


# ---------------------------------------------------------------------------
# ThixotropicInertial
# ---------------------------------------------------------------------------

class TestThixotropicInertial:
    def setup_method(self):
        self.th = ThixotropicInertial(**THIX_PARAMS)

    def test_state_size(self):
        assert self.th.state_size == 2

    def test_initial_state_shape(self):
        n = 15
        s = self.th.initial_state(n)
        assert s.shape == (2, n)

    def test_initial_state_values(self):
        n = 5
        s = self.th.initial_state(n)
        assert np.allclose(s[0], self.th.Vinit)
        assert np.allclose(s[1], self.th.lam_init)

    def test_slip_rate_returns_V_row(self):
        th = self.th
        n = 8
        state = th.initial_state(n)
        tau_qs = np.zeros(n)
        sn = np.zeros(n)
        V = th.slip_rate(tau_qs, state, sn)
        assert np.allclose(V, th.Vinit)

    def test_state_rhs_shape(self):
        th = self.th
        n = 6
        state = th.initial_state(n)
        V = state[0].copy()
        tau_qs = np.full(n, 30e6)
        d_state = th.state_rhs(V, state, tau_qs=tau_qs)
        assert d_state.shape == (2, n)

    def test_state_rhs_requires_tau_qs(self):
        th = self.th
        n = 3
        state = th.initial_state(n)
        V = state[0].copy()
        with pytest.raises(ValueError, match="tau_qs"):
            th.state_rhs(V, state)  # missing tau_qs

    def test_structure_decay_under_slip(self):
        """λ should decrease when V is large (rejuvenation dominates aging)."""
        th = ThixotropicInertial(
            eta0=1e12, tau_c=1e10, alpha=1.0, n_exp=2.0,
            w=0.1, m=1e4, Vinit=1.0, lam_init=1.0,
        )
        n = 1
        state = th.initial_state(n)
        V = np.array([1.0])
        tau_qs = np.array([0.0])
        d_state = th.state_rhs(V, state, tau_qs=tau_qs)
        dlam = d_state[1, 0]
        # alpha * lam * V / w = 1.0*1.0*1.0/0.1 = 10 >> 1/tau_c
        assert dlam < 0.0
