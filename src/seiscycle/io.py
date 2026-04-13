"""Input/output utilities for SeisCycle.

Supports:
- HDF5 output (recommended for large simulations).
- NetCDF4 output (CF-conventions compatible).
- Legacy HBI binary (``*.hbi``) file import.

All writers accept a :class:`~seiscycle.simulation.SimulationResult` and a
:class:`~seiscycle.geometry.Fault` and write metadata alongside the arrays.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Union

import numpy as np
from numpy.typing import NDArray

from seiscycle.geometry import Fault
from seiscycle.simulation import SimulationResult


# ---------------------------------------------------------------------------
# HDF5 output
# ---------------------------------------------------------------------------

def write_hdf5(
    path: Union[str, Path],
    result: SimulationResult,
    fault: Fault,
    compression: str = "gzip",
    compression_opts: int = 4,
) -> None:
    """Write a simulation result to an HDF5 file.

    Args:
        path: Output file path (``*.h5`` or ``*.hdf5``).
        result: Simulation result from :meth:`~seiscycle.simulation.Simulation.run`.
        fault: The fault geometry used in the simulation.
        compression: HDF5 compression filter (default ``gzip``).
        compression_opts: Compression level (1–9, default 4).
    """
    import h5py  # optional dependency

    path = Path(path)
    kw = dict(compression=compression, compression_opts=compression_opts)

    with h5py.File(path, "w") as f:
        # Metadata
        f.attrs["n_elements"] = fault.n
        f.attrs["ds"] = fault.ds
        f.attrs["dip_angle"] = fault.dip_angle
        f.attrs["z_top"] = fault.z_top

        # Time
        f.create_dataset("t", data=result.t, **kw)

        # Fields: (n_elements, n_steps)
        f.create_dataset("D", data=result.D, **kw)
        f.create_dataset("V", data=result.V, **kw)
        f.create_dataset("tau", data=result.tau, **kw)
        f.create_dataset("sigma_n", data=result.sigma_n, **kw)

        # State: (state_size, n_elements, n_steps)
        f.create_dataset("state", data=result.state, **kw)

        # Geometry
        geo = f.create_group("geometry")
        geo.create_dataset("x_center", data=fault.centers_x)
        geo.create_dataset("y_center", data=fault.centers_y)
        xl, yl, xr, yr = fault.endpoints()
        geo.create_dataset("x_left", data=xl)
        geo.create_dataset("y_left", data=yl)
        geo.create_dataset("x_right", data=xr)
        geo.create_dataset("y_right", data=yr)


def read_hdf5(path: Union[str, Path]) -> dict:
    """Read a SeisCycle HDF5 file into a dictionary of NumPy arrays.

    Args:
        path: Path to an HDF5 file written by :func:`write_hdf5`.

    Returns:
        Dict with keys ``t``, ``D``, ``V``, ``tau``, ``sigma_n``, ``state``,
        and ``geometry`` (sub-dict with fault coordinates).
    """
    import h5py

    path = Path(path)
    out: dict = {}
    with h5py.File(path, "r") as f:
        for key in ("t", "D", "V", "tau", "sigma_n", "state"):
            out[key] = f[key][:]
        geo = {}
        for key in f["geometry"]:
            geo[key] = f["geometry"][key][:]
        out["geometry"] = geo
        out["attrs"] = dict(f.attrs)
    return out


# ---------------------------------------------------------------------------
# NetCDF4 output
# ---------------------------------------------------------------------------

def write_netcdf(
    path: Union[str, Path],
    result: SimulationResult,
    fault: Fault,
) -> None:
    """Write a simulation result to a NetCDF4 file (CF conventions).

    Args:
        path: Output file path (``*.nc``).
        result: Simulation result.
        fault: The fault geometry.
    """
    import netCDF4 as nc  # optional dependency

    path = Path(path)
    with nc.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = "SeisCycle earthquake sequence simulation"

        # Dimensions
        ds.createDimension("time", len(result.t))
        ds.createDimension("element", fault.n)
        ds.createDimension("state", result.state.shape[0])

        # Variables
        t_var = ds.createVariable("time", "f8", ("time",), zlib=True)
        t_var.units = "seconds"
        t_var[:] = result.t

        for name, arr in [
            ("D", result.D),
            ("V", result.V),
            ("tau", result.tau),
            ("sigma_n", result.sigma_n),
        ]:
            v = ds.createVariable(name, "f8", ("element", "time"), zlib=True)
            v[:] = arr

        sv = ds.createVariable("state", "f8", ("state", "element", "time"), zlib=True)
        sv[:] = result.state

        for name, arr in [
            ("x_center", fault.centers_x),
            ("y_center", fault.centers_y),
        ]:
            v = ds.createVariable(name, "f8", ("element",))
            v[:] = arr


# ---------------------------------------------------------------------------
# Legacy HBI binary importer
# ---------------------------------------------------------------------------

def read_hbi(path: Union[str, Path]) -> dict:
    """Import a legacy HBI Fortran binary output file.

    HBI writes unformatted Fortran sequential binary records.  Each record
    is preceded and followed by a 4-byte integer giving the record byte
    length.  The file layout (per the HBI source) is:

    1. Header record: (n_elements : i4, n_steps : i4)
    2. For each time step:
       - time   : f8 (scalar)
       - D      : f8 × n_elements
       - psi    : f8 × n_elements
       - V      : f8 × n_elements

    Args:
        path: Path to the ``.hbi`` binary file.

    Returns:
        Dict with keys ``n``, ``t``, ``D``, ``psi``, ``V``.
    """
    path = Path(path)

    def _read_record(fh) -> bytes:
        """Read one Fortran unformatted record."""
        length_bytes = fh.read(4)
        if len(length_bytes) < 4:
            raise EOFError("Unexpected end of HBI file")
        (length,) = struct.unpack("=i", length_bytes)
        data = fh.read(length)
        fh.read(4)  # trailing length word
        return data

    with open(path, "rb") as fh:
        # Header
        hdr = _read_record(fh)
        n, n_steps = struct.unpack("=2i", hdr)

        t_arr = np.empty(n_steps, dtype=np.float64)
        D_arr = np.empty((n, n_steps), dtype=np.float64)
        psi_arr = np.empty((n, n_steps), dtype=np.float64)
        V_arr = np.empty((n, n_steps), dtype=np.float64)

        for k in range(n_steps):
            t_data = _read_record(fh)
            (t_arr[k],) = struct.unpack("=d", t_data)

            d_data = _read_record(fh)
            D_arr[:, k] = np.frombuffer(d_data, dtype=np.float64)

            psi_data = _read_record(fh)
            psi_arr[:, k] = np.frombuffer(psi_data, dtype=np.float64)

            v_data = _read_record(fh)
            V_arr[:, k] = np.frombuffer(v_data, dtype=np.float64)

    return {"n": n, "t": t_arr, "D": D_arr, "psi": psi_arr, "V": V_arr}
