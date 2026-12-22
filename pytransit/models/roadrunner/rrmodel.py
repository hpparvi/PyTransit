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
from typing import Tuple, Callable, Union, List, Optional
from warnings import warn

from numba import config as numba_config, get_num_threads, njit, set_num_threads
from numpy import (ndarray, linspace, isscalar, atleast_1d, squeeze, atleast_2d, sqrt, zeros, pi, asarray,
                   float64)
from scipy.integrate import trapezoid

from ..ldmodel import LDModel
from ..limb_darkening import (ld_uniform, ldi_uniform, ld_linear, ldi_linear, ld_quadratic, ldi_quadratic,
                              ld_quadratic_tri, ldi_quadratic_tri, ld_nonlinear, ldi_nonlinear, ld_general, ldi_general,
                              ld_square_root, ldi_square_root, ld_logarithmic, ldi_logarithmic,
                              ld_exponential, ldi_exponential, ld_power_2, ldi_power_2, ld_power_2_pm, ldi_power_2_pm,
                              evaluate_ld, evaluate_ldi, ld_evaluator, check_ld_function)
from ..transitmodel import TransitModel

from .common import population_arrays, quadrature_rules, profile_grid, radius_ratio_array
from .model_full import rr_full
from .model_simple import rr_simple

__all__ = ['RoadRunnerModel']


class RoadRunnerModel(TransitModel):
    """The RoadRunner transit model (Parviainen, MNRAS 499, 1633, 2020).

    RoadRunner is PyTransit's recommended general-purpose transit model. Unlike the classical
    models, which are analytic solutions derived for one specific limb darkening law,
    RoadRunner separates the *geometry* of the transit from the *stellar intensity profile*.
    The mean intensity under the planet is computed for every radius ratio by Gauss quadrature
    matched to the transit geometry, tabulated against the grazing parameter in coordinates that
    keep it smooth across the limb contacts, and read with a cubic lookup during the evaluation; the limb darkening enters only as a profile tabulated
    on a fixed grid of mu. This has two consequences:

    - **Any radially symmetric limb darkening model works.** Besides the eleven built-in
      profiles listed in `ldmodels`, the model accepts a plain Python callable, a pair of
      callables giving the profile and its disk integral, or an
      :class:`~pytransit.models.ldmodel.LDModel` instance backed by a stellar atmosphere
      grid. Switching from a quadratic law to a numerically tabulated one costs nothing in
      accuracy or, largely, in speed.
    - **The evaluation cost is nearly independent of the limb darkening law.** A four-parameter
      non-linear law is about as fast as a linear one.

    Accuracy is set by the number of quadrature nodes `nq` and the mean intensity table size
    `ng`, and the error grows with the radius ratio. See the initializer for the measured
    defaults.

    Attributes
    ----------
    ldmodels : dict
        The built-in limb darkening models, keyed by name: ``'uniform'``, ``'linear'``,
        ``'quadratic'``, ``'quadratic-tri'``, ``'nonlinear'``, ``'general'``, ``'square_root'``,
        ``'logarithmic'``, ``'exponential'``, ``'power-2'``, and ``'power-2-pm'``. Each value is
        a ``(profile, disk_integral)`` pair of Numba-compiled functions.

    Examples
    --------
    ::

        from pytransit import RoadRunnerModel

        tm = RoadRunnerModel('power-2')
        tm.set_data(time)
        flux = tm.evaluate(k=0.1, ldc=[0.6, 0.5], t0=0.0, p=1.0, a=3.0, i=0.5*pi)

    See Also
    --------
    TransmissionSpectroscopyModel : RoadRunner specialised for spectroscopic time series.
    OblatePlanetModel : RoadRunner for planets with an elliptical sky projection.
    """

    ldmodels = {'uniform': (ld_uniform, ldi_uniform),
                'linear': (ld_linear, ldi_linear),
                'quadratic': (ld_quadratic, ldi_quadratic),
                'quadratic-tri': (ld_quadratic_tri, ldi_quadratic_tri),
                'nonlinear': (ld_nonlinear, ldi_nonlinear),
                'general': (ld_general, ldi_general),
                'square_root': (ld_square_root, ldi_square_root),
                'logarithmic': (ld_logarithmic, ldi_logarithmic),
                'exponential': (ld_exponential, ldi_exponential),
                'power-2': (ld_power_2, ldi_power_2),
                'power-2-pm': (ld_power_2_pm, ldi_power_2_pm)}

    def __init__(self, ldmodel: Union[str, Callable, Tuple[Callable, Callable]] = 'quadratic',
                 precompute_weights: Optional[bool] = None, klims: Optional[tuple] = None, nk: Optional[int] = None,
                 nzin: Optional[int] = None, nzlimb: Optional[int] = None, zcut: Optional[float] = None,
                 ng: int = 39, nthreads: int = 1, small_planet_limit: float = 0.01, nz: Optional[int] = None,
                 nq: int = 8, **kwargs):
        """The RoadRunner transit model by Parviainen (2020).

        Parameters
        ----------
        nq : int, optional
            Number of quadrature nodes per segment used to integrate the intensity profile over
            the planet's footprint. The mean intensity under the planet is computed by
            Gauss quadrature matched to the geometry, so the profile is never discretised into
            annuli; eight nodes give sub-ppm to few-ppm accuracy for typical radius ratios.
        precompute_weights, klims, nk : optional
            Deprecated and ignored: the limb darkening weights are always computed exactly for
            the radius ratio being evaluated, so there is no weight table to precompute.
        nz, nzin, nzlimb, zcut : optional
            Deprecated and ignored: the stellar disk is no longer discretised into annuli.
        ng : int, optional
            Number of grazing parameter nodes in the mean intensity table. The table is divided
            into a full-transit piece and two ingress pieces of about ``ng / 3`` nodes each, laid
            out uniformly in coordinates that grow like the square root of the distance to the
            limb contacts, and interpolated with cubics. Must be at least 12, defaults to 39.
        nthreads: int, optional
            Number of threads to use for the model computation. Values above one enable the
            parallel model version and set the numba thread count. Note that the numba thread
            count is process-global, so the model created last defines the thread count for all
            models, and the value cannot exceed numba's launch-time maximum (NUMBA_NUM_THREADS).
        small_planet_limit: float, optional
            The radius ratio limit at and below which the single-light-curve model uses a small
            planet approximation: the mean stellar intensity blocked by the planet is
            approximated by the intensity at the planet's center, and the limb darkening
            weighting is skipped. The approximation error grows roughly quadratically with the
            radius ratio (below 1 ppm at the default limit of 0.01, but ~100 ppm at k = 0.05),
            so raise the limit only if speed matters more than ppm-level accuracy. Set to None
            or 0.0 to disable.

        Notes
        -----
        Measured against a direct high-order quadrature of the blocked flux for the quadratic,
        power-2 and non-linear laws, over impact parameters from zero to grazing, the defaults
        (``nq=8``, ``ng=39``) are accurate to better than 0.5 ppm for radius ratios up to 0.2 and
        to about 1.4 ppm at k = 0.3. ``ng=60`` is accurate to 0.5 ppm and ``nq=12, ng=200`` to
        0.05 ppm for radius ratios up to 0.3. For larger objects, up to k = 1, the defaults stay
        within about 10 ppm and ``nq=16, ng=200`` within 0.05 ppm (measured for the quadratic law).
        """
        super().__init__()

        if 'parallel' in kwargs:
            warn("The 'parallel' argument has been replaced by 'nthreads' and will be removed in the future.", FutureWarning)
            self.nthreads: int = get_num_threads()
            self.parallel: bool = True
        else:
            self.nthreads: int = min(nthreads, numba_config.NUMBA_NUM_THREADS)
            self.parallel = self.nthreads > 1
            if self.parallel:
                set_num_threads(self.nthreads)

        self.splimit: float | None = small_planet_limit

        if precompute_weights is not None or klims is not None or nk is not None or 'interpolate' in kwargs:
            warn("The 'precompute_weights', 'klims' and 'nk' arguments are no longer used and will be removed "
                 "in the future: the limb darkening weights are always computed exactly for the radius "
                 "ratio being evaluated.", FutureWarning)
            kwargs.pop('interpolate', None)
        if nz is not None or nzin is not None or nzlimb is not None or zcut is not None:
            warn("The 'nz', 'nzin', 'nzlimb' and 'zcut' arguments are no longer used and will be removed in "
                 "the future: the stellar disk is no longer discretised into annuli. The quadrature "
                 "resolution is set by 'nq'.", FutureWarning)

        # Set up the limb darkening model
        # --------------------------------
        if isinstance(ldmodel, str):
            try:
                if isinstance(self.ldmodels[ldmodel], tuple):
                    self.ldmodel = self.ldmodels[ldmodel][0]
                    self.ldmmean = self.ldmodels[ldmodel][1]
                else:
                    self.ldmodel = self.ldmodels[ldmodel]
                    self.ldmmean = None
            except KeyError:
                print(
                    f"Unknown limb darkening model: {ldmodel}. Choose from [{', '.join(self.ldmodels.keys())}] or supply a callable function.")
                raise
        elif isinstance(ldmodel, LDModel):
            self.ldmodel = ldmodel
            self.ldmmean = ldmodel._integrate
        elif callable(ldmodel):
            check_ld_function(ldmodel)
            self.ldmodel = ldmodel
            self.ldmmean = None
        elif isinstance(ldmodel, tuple) and callable(ldmodel[0]) and callable(ldmodel[1]):
            check_ld_function(ldmodel[0])
            check_ld_function(ldmodel[1], 'limb darkening disk integral function')
            self.ldmodel = ldmodel[0]
            self.ldmmean = ldmodel[1]
        else:
            raise NotImplementedError

        # Discretisation
        # --------------
        self.nq: int = nq
        self.ng: int = ng
        self._rules = None
        self.mu = None            # The mu grid the intensity profile is tabulated on
        self._t0 = 0.0
        self._dt = 0.0

        # Numerical disk integration of a profile without an analytic integral
        self._ldmu = linspace(1, 0, 200)
        self._ldz = sqrt(1 - self._ldmu ** 2)

        self.init_integration(nq, ng)

        # The profile and its disk integral evaluated by a single compiled function with the law
        # bound into it, when both are Numba-compiled; None otherwise.
        self._ld_evaluator = None if self.ldmmean is None else ld_evaluator(self.ldmodel, self.ldmmean)

    def set_data(self, time: Union[ndarray, List],
                 lcids: Optional[Union[ndarray, List]] = None,
                 pbids: Optional[Union[ndarray, List]] = None,
                 nsamples: Optional[Union[ndarray, List]] = None,
                 exptimes: Optional[Union[ndarray, List]] = None,
                 epids: Optional[Union[ndarray, List]] = None) -> None:
        super().set_data(time, lcids, pbids, nsamples, exptimes, epids)
        self.nep = int(max(self.epids)) + 1

    def init_integration(self, nq: int, ng: int) -> None:
        """Set the quadrature resolution and the mean intensity table size.

        Called by the initialiser, and useful afterwards for changing the model's accuracy without
        creating a new model. The arguments have the same meaning as in the initialiser.

        Parameters
        ----------
        nq : int
            Number of quadrature nodes per segment.
        ng : int
            Number of grazing parameter nodes in the mean intensity table.
        """
        if ng < 12:
            raise ValueError(f"The mean intensity table needs at least 12 nodes, got ng={ng}.")
        self.nq = int(nq)
        self.ng = int(ng)
        self._rules = quadrature_rules(nq)
        self.mu, self._t0, self._dt = profile_grid()

    def evaluate(self, k: Union[float, ndarray], ldc: Union[ndarray, List],
                 t0: Union[float, ndarray], p: Union[float, ndarray], a: Union[float, ndarray],
                 i: Union[float, ndarray], e: Union[float, ndarray] = 0.0, w: Union[float, ndarray] = 0.0,
                 copy: bool = True) -> ndarray:
        """Evaluate the transit model for a set of scalar or vector parameters.

        Parameters
        ----------
        k
            Radius ratio(s) either as a single float, 1D vector, or 2D array. A 1D vector is
            read as the radius ratios per passband when evaluating a single parameter vector,
            and as one radius ratio per parameter vector when evaluating a population. Give a
            population several radius ratios per parameter vector as an ``(npv, nk)`` array.
        ldc
            Limb darkening coefficients as a 1D or 2D array.
        t0
            Transit center(s) as a float, a 1D vector, or a 2D ``(npv, nep)`` array with one column per
            epoch index given in `set_data`. A float is shared by all the epochs, as is a 1D vector with
            one value per parameter vector.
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
            Modelled flux either as a 1D or 2D ndarray. The fluxes of a parameter vector with a non-finite
            parameter, an invalid orbit (``a <= 1``, or `e` outside [0, 1)), or a radius ratio outside
            (0, 1], are NaN.
        """

        # A single light curve evaluated for scalar parameters is the most common case, and for a
        # short light curve the argument normalisation below would cost as much as the model.
        if (self.nlc == 1 and self._ld_evaluator is not None and isscalar(k) and isscalar(p) and isscalar(t0)
                and isscalar(a) and isscalar(i) and isscalar(e) and isscalar(w)):
            ldp, istar = self._ld_evaluator(self.mu, asarray(ldc, dtype=float64).reshape((1, 1, -1)))
            splimit = self.splimit if self.splimit is not None else 0.0
            return rr_simple(self.time, float(k), float(t0), float(p), float(a), float(i), float(e), float(w),
                             self.parallel, splimit, self.nsamples[0], self.exptimes[0], ldp[0, 0], self._t0,
                             self._dt, istar[0, 0], self._rules, self.ng)

        npv = 1 if isscalar(p) else p.size
        ldc = atleast_2d(ldc)
        if ldc.ndim == 2:
            # Normalize the limb darkening coefficients to a 3D array with a shape
            # (npv, npb, nldc). A 2D array is interpreted either as (npb, nldc) for
            # a single parameter vector or as (npv, npb*nldc) when npv > 1.
            ldc = ldc.reshape((npv, self.npb, -1))

        if isinstance(self.ldmodel, LDModel):
            ldp, istar = self.ldmodel(self.mu, ldc)
        elif self._ld_evaluator is not None and ldc.ndim == 3:
            ldp, istar = self._ld_evaluator(self.mu, ldc)
        else:
            ldp = evaluate_ld(self.ldmodel, self.mu, ldc)

            if self.ldmmean is not None:
                istar = evaluate_ldi(self.ldmmean, ldc)
            else:
                istar = zeros((npv, self.npb))
                ldpi = evaluate_ld(self.ldmodel, self._ldmu, ldc)
                for ipv in range(npv):
                    for ipb in range(self.npb):
                        istar[ipv, ipb] = 2 * pi * trapezoid(self._ldz * ldpi[ipv, ipb], self._ldz)

        k = radius_ratio_array(k, npv)
        t0, p, a, i, e, w = population_arrays(t0, p, a, i, e, w, nep=self.nep)

        if self.nlc > 1 or k.shape[0] > 1:
            return squeeze(rr_full(self.time, k, t0, p, a, i, e, w, self.parallel, self.nlc, self.npb, self.nep,
                                   self.lcids, self.pbids, self.epids, self.nsamples, self.exptimes,
                                   ldp, istar, self._t0, self._dt, self._rules, self.ng))
        else:
            splimit = self.splimit if self.splimit is not None else 0.0
            return rr_simple(self.time, k[0, 0], t0[0, 0], p[0], a[0], i[0], e[0], w[0], self.parallel, splimit,
                             self.nsamples[0], self.exptimes[0], ldp[0, 0, :], self._t0, self._dt, istar[0, 0],
                             self._rules, self.ng)
