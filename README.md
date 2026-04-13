# SeisCycle: 2D Earthquake Sequence Simulation

`SeisCycle` is a Python package for simulating earthquake sequences in a **2D Planar Half-space (2D-PH)**, optimized for performance and scalability using Numba and parallel processing.

## Core Features

- **Geometry**: Define fault and element structures for 2D half-space simulations.
- **Friction Models**:
  - `RateStateAging`: Quasi-static rate-and-state friction.
  - `ThixotropicInertial`: Second-order inertial model with thixotropic properties.
- **Optimization**:
  - JIT compilation via **Numba**.
  - Parallel RHS calculation for performance.
  - Vectorized interaction using NumPy/Apple Accelerate (AMX).
- **IO**: Support for HDF5/NetCDF and legacy HBI formats.

## Development

The project uses `pytest` for testing and `black`, `isort`, and `mypy` for code quality.

## Documentation

See `plan.md` in the root for the detailed implementation plan and mathematical foundations.
