#  PyTransit: fast and easy exoplanet transit modelling in Python.
#  Copyright (C) 2010-2019  Hannu Parviainen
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
from importlib.resources import files
from typing import Optional, Union

import pyopencl as cl
from meepmeep.backends.opencl import build_options, read_kernel_source
from numpy import asarray, atleast_2d, float64, ndarray, squeeze, uint32

from ._deprecation import deprecated_evaluation_method
from .opencltransitmodel import OpenCLTransitModel, build_program, dtype_for_precision


class QPower2ModelCL(OpenCLTransitModel):
    """OpenCL implementation of the power-2 transit model (Maxted & Gill, A&A 622, A33, 2019).

    A GPU implementation of :class:`~pytransit.models.qpower2.QPower2Model`. See
    :class:`~pytransit.models.qpower2.QPower2Model` for the model itself, and the OpenCL section
    of the user guide for how the OpenCL models differ from their Numba counterparts.
    """

    def __init__(self, cl_ctx=None, cl_queue=None, precision: str = 'single') -> None:
        """Transit model with power-2 limb darkening.

        Parameters
        ----------
        cl_ctx: optional
            OpenCL context.
        cl_queue: optional
            OpenCL queue.
        precision : str, optional
            Device floating point type, ``'single'`` (the default) or ``'double'``. Double precision
            needs a device that supports `cl_khr_fp64`, and is considerably slower than single
            precision on most consumer GPUs. It also changes the dtype of the returned flux to
            float64. The precision is fixed for the lifetime of the model.
        """
        super().__init__()

        self.ctx = cl_ctx or cl.create_some_context()
        self.queue = cl_queue or cl.CommandQueue(self.ctx)

        # The kernel's floating point type is a build option, so the precision is fixed for the
        # lifetime of the model. It also sets the dtype of every host array and the returned flux.
        self.precision = precision
        self.dtype = dtype_for_precision(self.ctx, precision)

        self.nptb  = 0
        self.npb   = 0
        self.f     = None

        self.time  = None
        self.lcids = None
        self.pbids = None
        self.nsamples = None
        self.exptimes = None

        # Declare the buffers for the ld coefficients, time, and flux arrays. These will
        # be initialised when the model is first evaluated, and reinitialised if the
        # array sizes change.
        #
        self._b_u = None       # Limb darkening coefficient buffer
        self._b_time = None       # Time buffer
        self._b_f = None       # Flux buffer
        self._b_p = None       # Parameter vector buffer
        self._b_xyc = None     # Orbit expansion coefficients
        self._b_bbs = None     # Transit windows

        self._time_id = None   # Time array ID

        opencl_pkg = files('pytransit.models.opencl')
        orbits_src = opencl_pkg.joinpath('orbits.cl').read_text()
        model_src = opencl_pkg.joinpath('qpower2.cl').read_text()
        source = read_kernel_source('point2d.cl') + orbits_src + model_src
        self.prg = build_program(self.ctx, source, build_options(precision))
        self._k_flux = self.prg.qpower2_eccentric_pop

    def evaluate(self, k: Union[float, ndarray], ldc: ndarray, t0: Union[float, ndarray], p: Union[float, ndarray],
                 a: Union[float, ndarray], i: Union[float, ndarray], e: Optional[Union[float, ndarray]] = None,
                 w: Optional[Union[float, ndarray]] = None, copy: bool = True) -> ndarray:
        """Evaluate the transit model for a set of scalar or vector parameters.

        Parameters
        ----------
        k
            Radius ratio(s) either as a single float, 1D vector, or 2D array.
        ldc
            Limb darkening coefficients as a 1D or 2D array.
        t0
            Transit center(s) as a float or a 1D vector.
        p
            Orbital period(s) as a float or a 1D vector.
        a
            Orbital semi-major axis (axes) divided by the stellar radius as a float or a 1D vector.
        i
            Orbital inclination(s) as a float or a 1D vector.
        e : optional
            Orbital eccentricity as a float or a 1D vector.
        w : optional
            Argument of periastron as a float or a 1D vector.

        Notes
        -----
        The model can be evaluated either for one set of parameters or for many sets of parameters simultaneously. In
        the first case, the orbital parameters should all be given as floats. In the second case, the orbital parameters
        should be given as a 1D array-like.

        Returns
        -------
        ndarray
            Modelled flux either as a 1D or 2D ndarray.
        """
        return self._evaluate_pv(self._parameter_vectors(k, t0, p, a, i, e, w), ldc, copy)

    @deprecated_evaluation_method()
    def evaluate_ps(self, k, ldc, t0, p, a, i, e=0., w=0., copy=True) -> ndarray:
        """Evaluate the transit model for a set of scalar parameters.

           Parameters
           ----------
           k : array-like
               Radius ratio(s) either as a single float or an 1D array.
           ldc
             Limb darkening coefficients as a 1D or 2D array.
           t0 : float
               Transit center as a float.
           p : float
               Orbital period as a float.
           a : float
               Orbital semi-major axis divided by the stellar radius as a float.
           i : float
               Orbital inclination(s) as a float.
           e : float, optional
               Orbital eccentricity as a float.
           w : float, optional
               Argument of periastron as a float.

           Notes
           -----
           This version of the `evaluate` method is optimized for calculating a single transit model (such as when using a
           local optimizer). If you want to evaluate the model for a large number of parameters simultaneously, use either
           `evaluate` or `evaluate_pv`.

           Returns
           -------
           ndarray
               Modelled flux as a 1D ndarray.
           """
        return self._evaluate_pv(self._parameter_vectors(k, t0, p, a, i, e, w), ldc, copy)

    @deprecated_evaluation_method()
    def evaluate_pv(self, pvp: ndarray, ldc: ndarray, copy: bool = True) -> ndarray:
        """Evaluate the transit model for a 2D parameter array.

           Parameters
           ----------
           pvp
               Parameter array with a shape `(npv, npar)` where `npv` is the number of parameter vectors, and each row
               contains a set of parameters `[k, t0, p, a, i, e, w]`. The radius ratios can also be given per passband,
               in which case the row should be structured as `[k_0, k_1, k_2, ..., k_npb, t0, p, a, i, e, w]`.

           Notes
           -----
           This version of the `evaluate` method is optimized for calculating several models in parallel, such as when
           using *emcee* for MCMC sampling.

           Returns
           -------
           ndarray
               Modelled flux either as a 1D or 2D ndarray.
           """
        return self._evaluate_pv(pvp, ldc, copy)

    def _evaluate_pv(self, pvp: ndarray, ldc: ndarray, copy: bool = True) -> ndarray:
        # Implementation shared with the supported `evaluate` method, so that calling
        # `evaluate` does not raise the deprecation warning.
        pvp = atleast_2d(asarray(pvp, dtype=float64))
        ldc = self._limb_darkening_coefficients(ldc, pvp.shape[0])
        self.npv = uint32(pvp.shape[0])
        self.spv = uint32(pvp.shape[1])

        self._upload('_b_p', pvp)
        self._upload('_b_u', ldc)
        self._upload_orbits(pvp)
        self.f, self._b_f = self._allocate_flux(self.f, self._b_f, pvp.shape[0])

        self._k_flux(self.queue, self.f.shape, None, self._b_time, self._b_lcids, self._b_pbids, self._b_p, self._b_u,
                     self._b_nsamples, self._b_etimes, self._b_xyc, self._b_bbs,
                     self.spv, self.nlc, self.npb, self._b_f)

        if copy:
            cl.enqueue_copy(self.queue, self.f, self._b_f)
            return squeeze(self.f)
        else:
            return None
