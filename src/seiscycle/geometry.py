"""Fault geometry module for SeisCycle.

Defines the ``Fault`` and ``Element`` classes used to discretize a planar
fault in a 2D half-space.  The fault is represented as a collection of
constant-slip dislocation segments; geometry follows the convention used by
the HBI Fortran code (depth positive downward, free surface at y=0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass
class Element:
    """A single fault element (dislocation segment).

    Attributes:
        index: Zero-based element index along the fault.
        x_center: Horizontal position of element centre [m].
        y_center: Depth of element centre (positive down) [m].
        x_left: Horizontal position of the left/top endpoint [m].
        y_left: Depth of the left/top endpoint [m].
        x_right: Horizontal position of the right/bottom endpoint [m].
        y_right: Depth of the right/bottom endpoint [m].
        ds: Along-dip element length [m].
        dip_rad: Dip angle in radians (measured from horizontal).
        strike_normal: Unit normal vector in the fault plane (2-D: [nx, ny]).
        strike_tangent: Unit slip-direction vector (2-D: [tx, ty]).
    """

    index: int
    x_center: float
    y_center: float
    x_left: float
    y_left: float
    x_right: float
    y_right: float
    ds: float
    dip_rad: float
    strike_normal: NDArray[np.float64] = field(repr=False)
    strike_tangent: NDArray[np.float64] = field(repr=False)


class Fault:
    """A planar fault discretized into ``n_elements`` equal-length segments.

    The fault dips at ``dip_angle`` degrees from horizontal.  The top of the
    fault is at depth ``z_top`` (positive downward) and the bottom at
    ``z_top + n_elements * ds * sin(dip_rad)``.

    Args:
        n_elements: Number of fault elements.
        ds: Along-dip element length [m].
        dip_angle: Dip angle in degrees (0 = horizontal, 90 = vertical).
        z_top: Depth of the shallowest fault tip [m] (default 0 = free surface).

    Attributes:
        elements: Ordered list of :class:`Element` objects.
        n: Number of elements (alias for ``n_elements``).
        centers_x: Array of element centre x-coordinates [m].
        centers_y: Array of element centre y-coordinates (depth, +down) [m].
    """

    def __init__(
        self,
        n_elements: int,
        ds: float,
        dip_angle: float,
        z_top: float = 0.0,
    ) -> None:
        self.n = n_elements
        self.ds = ds
        self.dip_angle = dip_angle
        self.z_top = z_top

        dip_rad = math.radians(dip_angle)
        self.dip_rad = dip_rad

        # Unit vectors in the fault coordinate system.
        # Tangent (slip direction): points down-dip.
        # Normal: points into the hanging wall (for a thrust, rotated 90° CCW
        # from the tangent in the 2-D x-z plane).
        tangent = np.array([math.cos(dip_rad), -math.sin(dip_rad)], dtype=np.float64)
        normal = np.array([math.sin(dip_rad), math.cos(dip_rad)], dtype=np.float64)

        elements: list[Element] = []
        for i in range(n_elements):
            # Depth to element *top* tip (shallowest point of this segment)
            y_left = z_top + i * ds * math.sin(dip_rad)
            x_left = i * ds * math.cos(dip_rad)

            y_right = z_top + (i + 1) * ds * math.sin(dip_rad)
            x_right = (i + 1) * ds * math.cos(dip_rad)

            x_center = 0.5 * (x_left + x_right)
            y_center = 0.5 * (y_left + y_right)

            elements.append(
                Element(
                    index=i,
                    x_center=x_center,
                    y_center=y_center,
                    x_left=x_left,
                    y_left=y_left,
                    x_right=x_right,
                    y_right=y_right,
                    ds=ds,
                    dip_rad=dip_rad,
                    strike_normal=normal.copy(),
                    strike_tangent=tangent.copy(),
                )
            )

        self.elements = elements
        self.centers_x: NDArray[np.float64] = np.array(
            [e.x_center for e in elements], dtype=np.float64
        )
        self.centers_y: NDArray[np.float64] = np.array(
            [e.y_center for e in elements], dtype=np.float64
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def endpoints(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return (x_left, y_left, x_right, y_right) arrays for all elements."""
        xl = np.array([e.x_left for e in self.elements], dtype=np.float64)
        yl = np.array([e.y_left for e in self.elements], dtype=np.float64)
        xr = np.array([e.x_right for e in self.elements], dtype=np.float64)
        yr = np.array([e.y_right for e in self.elements], dtype=np.float64)
        return xl, yl, xr, yr

    def __repr__(self) -> str:
        return (
            f"Fault(n={self.n}, ds={self.ds} m, dip={self.dip_angle}°, "
            f"z_top={self.z_top} m)"
        )
