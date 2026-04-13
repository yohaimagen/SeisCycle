"""Integration tests for seiscycle.simulation."""

import numpy as np
import pytest

from seiscycle.friction import RateStateAging, ThixotropicInertial
from seiscycle.geometry import Fault
from seiscycle.simulation import Simulation, SimulationResult


# Tiny fault for fast integration tests
N_ELEM = 4
DS = 1000.0
DIP = 30.0


@pytest.fixture(scope="module")
def small_fault():
    return Fault(n_elements=N_ELEM, ds=DS, dip_angle=DIP, z_top=1000.0)


@pytest.fixture(scope="module")
def rsf_model():
    return RateStateAging(
        V0=1e-6, f0=0.6, a=0.010, b=0.015,
        L=0.01, eta=1e6, sigma_n=50e6, Vinit=1e-9,
    )


@pytest.fixture(scope="module")
def thix_model():
    return ThixotropicInertial(
        eta0=1e12, tau_c=1e4, alpha=1e-3, n_exp=2.0,
        w=0.1, m=1e4, Vinit=1e-9, lam_init=1.0,
    )


class TestSimulationRSF:
    def test_run_returns_result(self, small_fault, rsf_model):
        sim = Simulation(small_fault, rsf_model, Vp=1e-9, n_jobs=1)
        result = sim.run(t_span=(0.0, 1e6), method="RK45")
        assert isinstance(result, SimulationResult)

    def test_output_shapes(self, small_fault, rsf_model):
        sim = Simulation(small_fault, rsf_model, Vp=1e-9, n_jobs=1)
        result = sim.run(t_span=(0.0, 1e6), method="RK45")
        n_steps = len(result.t)
        assert result.D.shape == (N_ELEM, n_steps)
        assert result.V.shape == (N_ELEM, n_steps)
        assert result.tau.shape == (N_ELEM, n_steps)
        assert result.state.shape == (rsf_model.state_size, N_ELEM, n_steps)

    def test_displacement_non_decreasing(self, small_fault, rsf_model):
        sim = Simulation(small_fault, rsf_model, Vp=1e-9, n_jobs=1)
        result = sim.run(t_span=(0.0, 1e6), method="RK45")
        # D should be non-decreasing (slip only accumulates)
        assert np.all(np.diff(result.D, axis=1) >= -1e-10)

    def test_velocities_positive(self, small_fault, rsf_model):
        sim = Simulation(small_fault, rsf_model, Vp=1e-9, n_jobs=1)
        result = sim.run(t_span=(0.0, 1e6), method="RK45")
        assert np.all(result.V >= -1e-20)


class TestSimulationThixotropic:
    def test_run_returns_result(self, small_fault, thix_model):
        sim = Simulation(small_fault, thix_model, Vp=1e-9, n_jobs=1)
        result = sim.run(t_span=(0.0, 1e5), method="LSODA")
        assert isinstance(result, SimulationResult)

    def test_output_shapes(self, small_fault, thix_model):
        sim = Simulation(small_fault, thix_model, Vp=1e-9, n_jobs=1)
        result = sim.run(t_span=(0.0, 1e5), method="LSODA")
        n_steps = len(result.t)
        assert result.state.shape == (thix_model.state_size, N_ELEM, n_steps)
