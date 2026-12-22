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
from typing import Union, Optional

import numpy as np
import pyopencl as cl
from meepmeep.backends.opencl import build_options, read_kernel_source


from numpy import asarray, atleast_2d, empty, float64, int32, isfinite, ndarray, squeeze, uint32, zeros

from .numba.ma_quadratic_nb import calculate_interpolation_tables
from ._deprecation import deprecated_evaluation_method
from .opencltransitmodel import OpenCLTransitModel, build_program, dtype_for_precision, expansion_arrays, valid_orbits


class QuadraticModelCL(OpenCLTransitModel):
    """
    OpenCL implementation of the transit light curve model with quadratic limb darkening by Mandel and Agol (2002).

    This class implements the quadratic transit model by Mandel & Agol (ApJ 580, L171-L175, 2002) in OpenCL. The class
    can replace `pytransit.QuadraticModel` directly, and offers in most cases a significant performance boost with some
    drawbacks (see the notes below).

    Notes
    ----
    - The calculations are done in **single precision** by default. This can affect the results when modelling extremely
      shallow transits, and will certainly affect the model if the times are given in JD. The times should be given
      relative to some constant epoch that maximises the precision (see `pytransit.lpf.lpf.BaseLPF` for an example), or
      the model created with ``precision='double'``.
    - The model is interpolated from precomputed tables, which limits its accuracy to a few ppm with the default single
      precision table size and to about 0.5 ppm with the default double precision one.

    """

    def __init__(self, klims: tuple = (0.05, 0.25), nk: Optional[int] = None, nz: Optional[int] = None, cl_ctx=None, cl_queue=None,
                 precision: str = 'single') -> None:
        """Transit model with quadratic limb darkening (Mandel & Agol, ApJ 580, L171-L175, 2002).

        Parameters
        ----------
        klims : tuple, optional
            Radius ratio limits (kmin, kmax) for the interpolated model.
        nk : int, optional
            Radius ratio grid size for the interpolated model. Defaults to 256 in single and to 1024 in
            double precision, where the interpolation limits the accuracy of the model.
        nz : int, optional
            Normalized distance grid size for the interpolated model. Defaults as `nk`.
        cl_ctx: optional
            OpenCL context.
        cl_queue: optional
            OpenCL queue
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

        nk = nk or (1024 if precision == 'double' else 256)
        nz = nz or (1024 if precision == 'double' else 256)
        self.ed,self.le,self.ld,self.kt,self.zt = map(lambda a: np.array(a,dtype=self.dtype,order='C'),
                                                      calculate_interpolation_tables(klims[0],klims[1],nk,nz))
        self.klims = klims
        self.nk    = int32(nk)
        self.nz    = int32(nz)
        self.nptb  = 0
        self.npb   = 0
        self.f     = None
        self.k0, self.k1 = map(self.dtype, self.kt[[0,-1]])
        self.dk = self.dtype(self.kt[1]-self.kt[0])
        self.dz = self.dtype(self.zt[1]-self.zt[0])

        mf = cl.mem_flags

        # Create the buffers for the Mandel & Agol coefficient arrays
        self._b_ed = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self.ed)
        self._b_le = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self.le)
        self._b_ld = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self.ld)
        self._b_kt = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self.kt)
        self._b_zt = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self.zt)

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
        self._b_time = None    # Time buffer
        self._b_f = None       # Flux buffer
        self._b_p = None       # Parameter vector buffer
        self._b_epochs = None  # Transit centres and periods per light curve
        self._b_xyc = None     # Orbit expansion coefficients
        self._b_bbs = None     # Transit windows

        self._time_id = None   # Time array ID

        opencl_pkg = files('pytransit.models.opencl')
        orbits_src = opencl_pkg.joinpath('orbits.cl').read_text()
        model_src = opencl_pkg.joinpath('ma_quadratic.cl').read_text()
        source = read_kernel_source('point2d.cl') + orbits_src + model_src
        self.prg = build_program(self.ctx, source, build_options(precision))
        self._k_flux = self.prg.ma_eccentric_pop
        self._k_flux_ttv = self.prg.ma_eccentric_pop_ttv

    def evaluate(self, k: Union[float, ndarray], ldc: ndarray, t0: Union[float, ndarray], p: Union[float, ndarray],
                 a: Union[float, ndarray], i: Union[float, ndarray], e: Union[float, ndarray] = None,
                 w: Union[float, ndarray] = None, copy: bool = True) -> ndarray:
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
    def evaluate_ps(self, k: Union[float, ndarray], ldc: ndarray, t0: float, p: float, a: float, i: float,
                    e: float = 0.0, w: float = 0.0, copy: bool = True):
        """Evaluate the transit model for a set of scalar parameters.

        Parameters
        ----------
        k : array-like
            Radius ratio(s) either as a single float or an 1D array.
        ldc : array-like
            Limb darkening coefficients as a 1D array.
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

        Returns
        -------
        ndarray
            Modelled flux as a 1D ndarray.
        """
        return self._evaluate_pv(self._parameter_vectors(k, t0, p, a, i, e, w), ldc, copy)

    @deprecated_evaluation_method()
    def evaluate_pv(self, pvp: ndarray, ldc: ndarray, copy: bool = True):
        """Evaluate the transit model for 2D parameter array.

         Parameters
         ----------
         pvp
             Parameter array with a shape `(npv, npar)` where `npv` is the number of parameter vectors, and each row
             contains a set of parameters `[k, t0, p, a, i, e, w]`. The radius ratios can also be given per passband,
             in which case the row should be structured as `[k_0, k_1, k_2, ..., k_npb, t0, p, a, i, e, w]`.
         ldc
             Limb darkening coefficient array with shape `(npv, 2*npb)`, where `npv` is the number of parameter vectors
             and `npb` is the number of passbands.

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

    def _evaluate_pv(self, pvp: ndarray, ldc: ndarray, copy: bool = True):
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
                     self._b_ed, self._b_le, self._b_ld, self.k0, self.k1, self.nk, self.nz, self.dk, self.dz,
                     self._b_nsamples, self._b_etimes, self._b_xyc, self._b_bbs,
                     self.spv, self.nlc, self.npb, self._b_f)

        if copy:
            cl.enqueue_copy(self.queue, self.f, self._b_f)
            return squeeze(self.f)
        else:
            return None

    @deprecated_evaluation_method()
    def evaluate_pv_ttv(self, pvp: ndarray, ldc: ndarray, copy: bool = True, tdv: bool = False) -> ndarray:
        """Evaluate the model with a separate transit centre for each light curve.

        A transit timing variation (TTV) version of `evaluate_pv` in which every light curve gets
        its own mid-transit time instead of sharing a single zero epoch and period. This is the
        OpenCL equivalent of the `epids` mechanism the Numba models use, which the OpenCL
        `set_data` does not support.

        Parameters
        ----------
        pvp : ndarray
            Parameter vector population as a 2D array with one row per parameter vector. The
            parameters are packed as ``[k, tc_0, ..., tc_(nlc-1), p, a, i]`` when `tdv` is `False`,
            giving one transit centre per light curve, and as
            ``[k, tc_0, ..., tc_(nlc-1), p_0, ..., p_(nlc-1), a, i]`` when `tdv` is `True`, giving
            each light curve its own period as well.
        ldc : ndarray
            Limb darkening coefficients as a 2D array with a shape ``(npv, 2*npb)``.
        copy : bool, optional
            Copy the model from the GPU memory to a NumPy array. Set to `False` to leave the model
            on the device.
        tdv : bool, optional
            Also give each light curve its own orbital period, which changes the transit duration
            from one transit to the next (transit duration variations).

        Returns
        -------
        ndarray
            Modelled flux with a shape ``(npv, npt)``.
        """
        return self._evaluate_pv_ttv(pvp, ldc, copy, tdv)

    def _evaluate_pv_ttv(self, pvp: ndarray, ldc: ndarray, copy: bool = True, tdv: bool = False) -> ndarray:
        # The implementation of `evaluate_pv_ttv`, which the log posterior functions call directly to avoid the
        # deprecation warning.
        pvp = atleast_2d(asarray(pvp, dtype=float64))
        npv, nlc = pvp.shape[0], int(self.nlc)
        npar = 2 * nlc + 3 if tdv else nlc + 4
        if pvp.shape[1] != npar:
            raise ValueError(f"Expected {npar} parameters for {nlc} light curves, got {pvp.shape[1]}.")
        ldc = self._limb_darkening_coefficients(ldc, npv)

        k, a, i = pvp[:, 0].copy(), pvp[:, -2].copy(), pvp[:, -1].copy()
        epochs = empty((npv, nlc, 2))                 # Transit centres and periods
        epochs[:, :, 0] = pvp[:, 1:1 + nlc]
        epochs[:, :, 1] = pvp[:, 1 + nlc:-2]
        exptimes = asarray(self.exptimes, dtype=float64)
        xyc, bbs, ew = empty((npv, nlc, 2, 5)), empty((npv, nlc, 2)), zeros(npv)
        for ilc in range(nlc):
            p = epochs[:, ilc, 1].copy()
            valid = valid_orbits(p, a, i, ew, ew) & isfinite(k)
            xyc[:, ilc], bbs[:, ilc:ilc + 1] = expansion_arrays(valid, p, a, i, ew, ew, k, exptimes[ilc:ilc + 1])

        self._upload('_b_p', k)
        self._upload('_b_epochs', epochs)
        self._upload('_b_u', ldc)
        self._upload('_b_xyc', xyc)
        self._upload('_b_bbs', bbs)
        self.f, self._b_f = self._allocate_flux(self.f, self._b_f, npv)

        self._k_flux_ttv(self.queue, self.f.shape, None, self._b_time, self._b_lcids, self._b_pbids,
                         self._b_p, self._b_epochs, self._b_u,
                         self._b_ed, self._b_le, self._b_ld, self.k0, self.k1, self.nk, self.nz, self.dk, self.dz,
                         self._b_nsamples, self._b_etimes, self._b_xyc, self._b_bbs,
                         self.nlc, self.npb, self._b_f)

        if copy:
            cl.enqueue_copy(self.queue, self.f, self._b_f)
            return self.f
        else:
            return None
