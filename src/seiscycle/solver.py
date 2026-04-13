"""Solver utilities and convenience wrappers for SeisCycle.

Provides helper functions for selecting the appropriate ODE method
based on the friction model, and a physics-aware adaptive step limiter.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from seiscycle.friction import FrictionModel, ThixotropicInertial


def recommended_method(friction: FrictionModel) -> str:
    """Return the recommended scipy solve_ivp method for a friction model.

    Thixotropic systems are stiff; rate-and-state systems are pseudo-stiff
    (quasi-static velocity solve handles stiffness) and work well with RK45.

    Args:
        friction: The friction model instance.

    Returns:
        Method string suitable for ``solve_ivp(method=...)``.
    """
    if isinstance(friction, ThixotropicInertial):
        return "LSODA"
    return "RK45"


def physics_max_step(
    V_max: float,
    dc: float,
    fraction: float = 0.1,
) -> float:
    """Compute an upper bound on the time step from physical scales.

    A heuristic maximum step is ``fraction * dc / V_max``, ensuring the
    integrator does not skip over rapid slip events.

    Args:
        V_max: Current maximum slip velocity across all elements [m/s].
        dc: Characteristic slip distance (L in RSF, or w in thixotropic) [m].
        fraction: Safety fraction (default 0.1 → 10% of dc/V_max).

    Returns:
        Maximum time step [s].
    """
    if V_max <= 0:
        return np.inf
    return fraction * dc / V_max
