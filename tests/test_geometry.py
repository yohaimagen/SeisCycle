"""Unit tests for seiscycle.geometry."""

import math

import numpy as np
import pytest

from seiscycle.geometry import Element, Fault


class TestFaultBasic:
    def test_element_count(self):
        f = Fault(n_elements=10, ds=1000.0, dip_angle=30.0)
        assert len(f.elements) == 10
        assert f.n == 10

    def test_element_depth_increases(self):
        f = Fault(n_elements=5, ds=1000.0, dip_angle=30.0, z_top=0.0)
        depths = [e.y_center for e in f.elements]
        for i in range(len(depths) - 1):
            assert depths[i] < depths[i + 1]

    def test_vertical_fault_x_constant(self):
        f = Fault(n_elements=5, ds=500.0, dip_angle=90.0)
        xs = [e.x_center for e in f.elements]
        assert all(abs(x) < 1e-9 for x in xs)

    def test_horizontal_fault_y_constant(self):
        f = Fault(n_elements=5, ds=500.0, dip_angle=0.0, z_top=5000.0)
        ys = [e.y_center for e in f.elements]
        assert all(abs(y - 5000.0) < 1e-9 for y in ys)

    def test_element_spacing(self):
        ds = 1234.5
        f = Fault(n_elements=4, ds=ds, dip_angle=45.0)
        for e in f.elements:
            dx = e.x_right - e.x_left
            dy = e.y_right - e.y_left
            length = math.sqrt(dx**2 + dy**2)
            assert abs(length - ds) < 1e-6

    def test_centers_array_shape(self):
        f = Fault(n_elements=8, ds=1000.0, dip_angle=20.0)
        assert f.centers_x.shape == (8,)
        assert f.centers_y.shape == (8,)

    def test_endpoints_shape(self):
        f = Fault(n_elements=6, ds=1000.0, dip_angle=15.0)
        xl, yl, xr, yr = f.endpoints()
        for arr in (xl, yl, xr, yr):
            assert arr.shape == (6,)

    def test_z_top_offset(self):
        z_top = 3000.0
        f = Fault(n_elements=3, ds=1000.0, dip_angle=30.0, z_top=z_top)
        assert f.elements[0].y_left == pytest.approx(z_top, rel=1e-9)

    def test_repr(self):
        f = Fault(n_elements=10, ds=500.0, dip_angle=45.0)
        r = repr(f)
        assert "Fault" in r
        assert "n=10" in r
