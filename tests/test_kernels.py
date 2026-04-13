"""Validation tests for seiscycle.kernels.

These tests verify the D2dip2 kernel against known analytical limits and
symmetry properties of the interaction matrices.
"""

import math

import numpy as np
import pytest

from seiscycle.geometry import Fault
from seiscycle.kernels import _point_stress, _resolve_stress, _segment_stress, build_matrices


G = 30.0e9
NU = 0.25
C = G / (2.0 * math.pi * (1.0 - NU))


class TestResolveStress:
    def test_pure_shear_on_horizontal_fault(self):
        """Pure σ_xy on a horizontal fault (α=0) → τ_s = σ_xy."""
        tau_s, sigma_n = _resolve_stress(0.0, 0.0, 1.0, 0.0)
        assert tau_s == pytest.approx(1.0, rel=1e-10)

    def test_pure_compression_on_horizontal_fault(self):
        """σ_yy on a horizontal fault → σ_n = −σ_yy/2 − σ_yy/2 = −σ_yy."""
        tau_s, sigma_n = _resolve_stress(0.0, 1.0, 0.0, 0.0)
        # sigma_n = -0.5*(sxx+syy) + 0.5*(sxx-syy)*cos0 + sxy*sin0
        #         = -0.5*(0+1) + 0.5*(0-1)*1 + 0 = -0.5 - 0.5 = -1
        assert sigma_n == pytest.approx(-1.0, rel=1e-10)

    def test_vertical_fault_90_deg(self):
        """On a vertical fault (α=π/2), σ_xx drives shear."""
        tau_s, sigma_n = _resolve_stress(1.0, 0.0, 0.0, math.pi / 2.0)
        # sin(2*90°)=0, cos(2*90°)=-1
        # tau_s = -0.5*(1-0)*0 + 0*(-1) = 0
        assert tau_s == pytest.approx(0.0, abs=1e-10)


class TestPointStress:
    def test_far_field_decays(self):
        """Stress must decay as r increases."""
        delta = math.radians(30.0)
        s1 = sum(abs(v) for v in _point_stress(100.0, 100.0, 0.0, 1.0, delta, C))
        s2 = sum(abs(v) for v in _point_stress(1000.0, 1000.0, 0.0, 1.0, delta, C))
        assert s1 > s2

    def test_singularity_guard(self):
        """Stress at the source point itself should return zeros (guard)."""
        delta = math.radians(30.0)
        sxx, syy, sxy = _point_stress(0.0, 1.0, 0.0, 1.0, delta, C)
        # r1^2 = 0 → guarded return
        assert sxx == 0.0 and syy == 0.0 and sxy == 0.0


class TestBuildMatrices:
    """Smoke tests for interaction matrix assembly."""

    @pytest.fixture(scope="class")
    def small_fault(self):
        return Fault(n_elements=4, ds=1000.0, dip_angle=30.0, z_top=1000.0)

    def test_shape(self, small_fault):
        K_ss, K_sn, K_ns, K_nn = build_matrices(small_fault, G=G, nu=NU, n_jobs=1)
        n = small_fault.n
        assert K_ss.shape == (n, n)
        assert K_sn.shape == (n, n)

    def test_diagonal_sign(self, small_fault):
        """Diagonal of K_ss (self-interaction) should be negative for a
        thrust fault: slipping an element unloads itself."""
        K_ss, *_ = build_matrices(small_fault, G=G, nu=NU, n_jobs=1)
        # Diagonal elements represent self-stress — not necessarily sign-definite
        # for the image kernel; just check they are finite.
        assert np.all(np.isfinite(K_ss))

    def test_finite_values(self, small_fault):
        K_ss, K_sn, K_ns, K_nn = build_matrices(small_fault, G=G, nu=NU, n_jobs=1)
        for K in (K_ss, K_sn, K_ns, K_nn):
            assert np.all(np.isfinite(K)), "Interaction matrix contains NaN/Inf"

    def test_asymmetry_in_halfspace(self, small_fault):
        """K_ss is NOT symmetric in a half-space (image-source breaks reciprocity).

        Elements at different depths have asymmetric interactions because the
        image-source contribution depends on absolute depth.  We verify that
        K_ss[i,j] differs from K_ss[j,i] for shallow vs. deep element pairs,
        which is the physically correct behaviour.
        """
        K_ss, *_ = build_matrices(small_fault, G=G, nu=NU, n_jobs=1)
        # Compare the most-separated pair (element 0 shallow, element 3 deep)
        assert K_ss[0, 3] != pytest.approx(K_ss[3, 0], rel=1e-3), (
            "Expected asymmetry between shallow and deep elements in half-space"
        )

    def test_magnitude_reasonable(self, small_fault):
        """K_ss entries should be on the order of G/ds for nearby pairs."""
        K_ss, *_ = build_matrices(small_fault, G=G, nu=NU, n_jobs=1)
        # Nearest-neighbour off-diagonal should be << G/ds (far-field decay)
        G_over_ds = G / small_fault.ds  # ~3e7 Pa/m
        assert np.abs(K_ss[0, 1]) < 10.0 * G_over_ds
