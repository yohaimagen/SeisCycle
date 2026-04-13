"""SeisCycle: 2D Earthquake Sequence Simulation in a Planar Half-space.

This package provides tools for simulating earthquake sequences on planar faults
using boundary element methods with rate-and-state or thixotropic friction laws.
"""

from seiscycle.geometry import Element, Fault
from seiscycle.simulation import Simulation

__all__ = ["Element", "Fault", "Simulation"]
__version__ = "0.1.0"
