#  PyTransit: fast and easy exoplanet transit modelling in Python.
#  Copyright (C) 2010-2026  Hannu Parviainen
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

from typing import List, Optional, Union
from warnings import catch_warnings, simplefilter

import pyopencl as cl
from meepmeep.backends.numba.point2d import bounding_box, solve2d
from numba import njit
from numpy import (ascontiguousarray, asarray, atleast_1d, empty, float32, float64, isfinite, nan,
                   ndarray, uint32, zeros)
from pyopencl import CompilerWarning

from .roadrunner.common import radius_ratio_array
from .transitmodel import TransitModel

__all__ = ['OpenCLTransitModel', 'build_program', 'dtype_for_precision', 'expansion_arrays', 'valid_orbits']


def valid_orbits(p, a, i, e, w) -> ndarray:
    """Whether each orbit can be evaluated: finite parameters, a non-zero period, a > 1, and 0 <= e < 1."""
    return (isfinite(p) & isfinite(a) & isfinite(i) & isfinite(e) & isfinite(w)
            & (p != 0.0) & (a > 1.0) & (e >= 0.0) & (e < 1.0))


@njit(cache=True)
def expansion_arrays(valid, p, a, i, e, w, kmax, exptimes):
    """Taylor series coefficients for the sky position, and the transit bounding boxes.

    A port of the orbit half of `model_full.rr_precompute`, so that both backends evaluate the
    same expansion. The orbits are solved on the host in double precision whatever the precision
    of the device, which then only evaluates the polynomials. Compiled because the loop over the
    parameter vectors is otherwise a Python loop over `solve2d`, whose dispatch overhead dominates
    the whole evaluation for a large population: ~6 ms for a thousand parameter vectors, against
    ~7 ms for everything else.

    Returns the ``(npv, 2, 5)`` coefficients and the ``(npv, nlc, 2)`` bounding boxes. The bounding
    boxes of an invalid parameter vector are NaN.
    """
    npv, nlc = p.size, exptimes.size
    xyc = zeros((npv, 2, 5))
    bbs = zeros((npv, nlc, 2))
    for ipv in range(npv):
        if not valid[ipv]:
            bbs[ipv] = nan
            continue
        xyc[ipv] = solve2d(0.0, p[ipv], a[ipv], i[ipv], e[ipv], w[ipv])
        bt1, bt4 = bounding_box(kmax[ipv], xyc[ipv])
        for ilc in range(nlc):
            bbs[ipv, ilc, 0] = bt1 - (0.003 + exptimes[ilc])
            bbs[ipv, ilc, 1] = bt4 + (0.003 + exptimes[ilc])
    return xyc, bbs


def dtype_for_precision(ctx, precision: str):
    """Map a precision name to a NumPy dtype, checking that the device supports it."""
    if precision == 'double':
        for device in ctx.devices:
            if not device.double_fp_config:
                raise RuntimeError(f"The OpenCL device '{device.name}' does not support double "
                                   f"precision (cl_khr_fp64). Use precision='single' instead.")
        return float64
    elif precision == 'single':
        return float32
    else:
        raise ValueError(f"Unknown precision '{precision}', expected 'single' or 'double'.")


def build_program(ctx, source: str, options: str = '', cache_dir=None) -> cl.Program:
    """Build an OpenCL program without leaving a warning filter behind.

    PyOpenCL raises a `CompilerWarning` whenever the driver writes anything at all while building
    a program, and some drivers write a banner for a perfectly clean build. Every OpenCL model
    used to silence that with a module-level `filterwarnings`, which switched the warning off for
    the whole process the moment the model was imported, including for any OpenCL code the caller
    builds itself. The filter is scoped to the build here instead, and the build logs of the
    models' own kernels are asserted to be empty in `tests/test_opencl_kernels.py`, so silencing
    the warning cannot hide a warning of ours. `cache_dir` is there for that test, which has to
    force a real compile to get a build log at all.
    """
    with catch_warnings():
        simplefilter('ignore', CompilerWarning)
        return cl.Program(ctx, source).build(options=options, cache_dir=cache_dir)


class OpenCLTransitModel(TransitModel):
    """Base class for the OpenCL transit models.

    Holds the data setup shared by every OpenCL model. `TransitModel.set_data` does the
    validation and the bookkeeping, and this class casts the arrays into the types the kernels
    index and uploads them.

    Each OpenCL model used to carry its own copy of `set_data`, which is how the four copies
    came to disagree with the base class about the default exposure time, and how none of them
    ended up validating the light curve and passband indices at all.
    """

    # The device floating point type and its name. The models set them per instance from their
    # `precision` argument.
    precision = 'single'
    dtype = float32

    # The buffers holding the data. Declared here so that `set_data` can release them on a
    # subsequent call whether or not the subclass has initialised them.
    _b_time = None
    _b_lcids = None
    _b_pbids = None
    _b_nsamples = None
    _b_etimes = None

    _data_buffers = ('_b_time', '_b_lcids', '_b_pbids', '_b_nsamples', '_b_etimes')

    def set_data(self, time: Union[ndarray, List],
                 lcids: Optional[Union[ndarray, List]] = None,
                 pbids: Optional[Union[ndarray, List]] = None,
                 nsamples: Optional[Union[ndarray, List]] = None,
                 exptimes: Optional[Union[ndarray, List]] = None,
                 epids: Optional[Union[ndarray, List]] = None) -> bool:
        """Set the data and upload it to the device.

        Takes the same arguments as `TransitModel.set_data`, which does the validation and stores
        the arrays. They are then cast to the types the kernels index -- the times and the exposure
        times to the device floating point type, the indices and the sample counts to `uint32` --
        and uploaded. Nothing happens if the base class reports the call a no-op.
        """
        if not super().set_data(time, lcids, pbids, nsamples, exptimes, epids):
            return False

        # The kernels index these, and take the counts as scalar arguments, so they have to carry
        # the device types rather than the host ones.
        self.time = asarray(self.time, self.dtype)
        self.lcids = asarray(self.lcids, uint32)
        self.pbids = asarray(self.pbids, uint32)
        self.nsamples = atleast_1d(asarray(self.nsamples, uint32))
        self.exptimes = atleast_1d(asarray(self.exptimes, self.dtype))
        self.nlc = uint32(self.nlc)
        self.npb = uint32(self.npb)
        self.nptb = self.npt

        for name in self._data_buffers:
            buffer = getattr(self, name)
            if buffer is not None:
                buffer.release()

        flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        self._b_time = cl.Buffer(self.ctx, flags, hostbuf=self.time)
        self._b_lcids = cl.Buffer(self.ctx, flags, hostbuf=self.lcids)
        self._b_pbids = cl.Buffer(self.ctx, flags, hostbuf=self.pbids)
        self._b_nsamples = cl.Buffer(self.ctx, flags, hostbuf=self.nsamples)
        self._b_etimes = cl.Buffer(self.ctx, flags, hostbuf=self.exptimes)

        self._on_data_set()
        return True

    def _on_data_set(self) -> None:
        """Invalidate whatever the model derives from the data. Does nothing by default."""

    @staticmethod
    def _parameter_vectors(k, t0, p, a, i, e, w) -> ndarray:
        """Pack the parameters into a double precision array with rows ``[k_0, ..., k_n, t0, p, a, i, e, w]``."""
        npv = max(atleast_1d(t0).size, atleast_1d(p).size)
        k = radius_ratio_array(k, npv)
        nk = k.shape[1]
        pvp = empty((npv, nk + 6))
        pvp[:, :nk] = k
        for j, x in enumerate((t0, p, a, i, 0.0 if e is None else e, 0.0 if w is None else w)):
            pvp[:, nk + j] = x
        return pvp

    def _limb_darkening_coefficients(self, ldc, npv: int) -> ndarray:
        """The limb darkening coefficients as a ``(npv, 2 * npb)`` array."""
        ldc = asarray(ldc, dtype=float64)
        shape = npv, 2 * int(self.npb)
        if ldc.size != shape[0] * shape[1]:
            raise ValueError(f"Expected {shape[1]} limb darkening coefficients for each of the {npv} parameter vectors, "
                             f"got an array with a shape {ldc.shape}.")
        return ldc.reshape(shape)

    def _upload(self, name: str, values: ndarray) -> None:
        """Copy an array to the buffer called `name` in the device precision, reallocating it if the size changes."""
        values = ascontiguousarray(values, self.dtype)
        buffer = getattr(self, name, None)
        if buffer is None or buffer.size != values.nbytes:
            if buffer is not None:
                buffer.release()
            flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
            setattr(self, name, cl.Buffer(self.ctx, flags, hostbuf=values))
        else:
            cl.enqueue_copy(self.queue, buffer, values)

    def _upload_orbits(self, pvp: ndarray) -> None:
        """Solve the orbits of a parameter vector array and upload the expansions and the transit windows."""
        ks, (p, a, i, e, w) = pvp[:, :-6], pvp[:, -5:].T.copy()
        valid = valid_orbits(p, a, i, e, w) & isfinite(ks).all(1)
        xyc, bbs = expansion_arrays(valid, p, a, i, e, w, ks.max(1), asarray(self.exptimes, dtype=float64))
        self._upload('_b_xyc', xyc)
        self._upload('_b_bbs', bbs)

    def _allocate_flux(self, flux: Optional[ndarray], buffer, npv: int):
        """The host array and the device buffer for the fluxes, reallocated if their shape has changed."""
        shape = npv, self.npt
        if flux is None or flux.shape != shape:
            if buffer is not None:
                buffer.release()
            flux = zeros(shape, self.dtype)
            buffer = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, flux.nbytes)
        return flux, buffer
