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
from typing import Union

from numba import set_num_threads, config as numba_config
from numpy import ndarray, squeeze, asarray, atleast_1d, isscalar

from .numba.ma_chromosphere_nb import chromosphere_model_v, chromosphere_model_s, chromosphere_model_s_parallel
from ._deprecation import deprecated_evaluation_method
from .roadrunner.common import population_arrays, radius_ratio_array
from .transitmodel import TransitModel

__all__ = ['ChromosphereModel']

class ChromosphereModel(TransitModel):
    """Transit over an optically thin shell (Schlawin et al., ApJL 722, L75, 2010).

    A transit model for an optically thin, spherically symmetric emitting shell such as a
    stellar chromosphere observed in a chromospheric emission line. The surface brightness of
    such a shell is *limb brightened* rather than limb darkened: the line of sight near the
    limb passes through a longer path of emitting material, so the projected disk is brightest
    at its edge and faintest at its centre. This inverts the usual transit shape, and a model
    built for a limb-darkened photosphere cannot reproduce it.

    The profile is fixed by the geometry of the shell, so the model takes no limb darkening
    coefficients.

    Examples
    --------
    ::

        from pytransit import ChromosphereModel

        tm = ChromosphereModel()
        tm.set_data(time)
        flux = tm.evaluate(k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi)
    """

    def __init__(self, nthreads: int = 1) -> None:
        """Transit over an optically thin shell (Schlawin et al., ApJL 722, L75, 2010).

        Parameters
        ----------
        nthreads : int, optional
            Number of threads to use when evaluating the model for a single parameter set. Values
            above one distribute the light curve over the numba threads and set the numba thread
            count. Note that the numba thread count is process-global, so the model created last
            defines the thread count for all models, and the value cannot exceed numba's
            launch-time maximum (NUMBA_NUM_THREADS). A parameter population is always evaluated
            in parallel over the parameter sets.
        """
        super().__init__()
        self.nthreads: int = min(nthreads, numba_config.NUMBA_NUM_THREADS)
        self.parallel: bool = self.nthreads > 1
        if self.parallel:
            set_num_threads(self.nthreads)

    def _evaluate_s(self, k, t0, p, a, i, e, w) -> ndarray:
        model = chromosphere_model_s_parallel if self.parallel else chromosphere_model_s
        return model(self.time, asarray(k, dtype='d'), self._light_curve_zero_epochs(t0), p, a, i, e, w, self.lcids,
                     self.pbids, self.nsamples, self.exptimes)

    def evaluate(self, k: Union[float, ndarray], t0: Union[float, ndarray], p: Union[float, ndarray],
                 a: Union[float, ndarray], i: Union[float, ndarray], e: Union[float, ndarray] = None, w: Union[float, ndarray] = None,
                 copy: bool = True) -> ndarray:
        """Evaluates the transit model for a set of scalar or vector parameters.

        Parameters
        ----------
        k
            Radius ratio(s) either as a single float, 1D vector, or 2D array.
        t0
            Transit center(s) as a float, a 1D vector, or a 2D ``(npv, nep)`` array with one column per
            epoch index given in `set_data`. A float is shared by all the epochs, as is a 1D vector with
            one value per parameter vector. For a single parameter vector, a 1D vector gives the transit
            center for each epoch.
        p
            Orbital period(s) as a float or a 1D vector.
        a
            Orbital semi-major axis (axes) divided by the stellar radius as a float or a 1D vector.
        i
            Orbital inclination(s) as a float or a 1D vector.
        e
            Orbital eccentricity as a float or a 1D vector.
        w
            Argument of periastron as a float or a 1D vector.
        copy

        Notes
        -----
        The model can be evaluated either for one set of parameters or for many sets of parameters simultaneously.
        The orbital parameters can be given either as a float or a 1D array-like (preferably ndarray for optimal speed.)

        Returns
        -------
        Transit model
        """

        # Scalar parameters branch
        # ------------------------
        if isscalar(p):
            e = 0. if e is None else e
            w = 0. if w is None else w
            flux = self._evaluate_s(k, t0, p, a, i, e, w)

        # Parameter population branch
        # ---------------------------
        else:
            npv = atleast_1d(p).size
            k = radius_ratio_array(k, npv)
            t0, p, a, i, e, w = population_arrays(t0, p, a, i, 0.0 if e is None else e, 0.0 if w is None else w, nep=self.nep)
            flux = chromosphere_model_v(self.time, k, t0[:, self.epids], p, a, i, e, w, self.lcids, self.pbids, self.nsamples,
                                        self.exptimes)
        return squeeze(flux)

    @deprecated_evaluation_method()
    def evaluate_ps(self, k: float, t0: float, p: float, a: float, i: float, e: float = 0., w: float = 0.) -> ndarray:
        """Evaluate the transit model for a set of scalar parameters.

         Parameters
         ----------
         k : array-like
             Radius ratio(s) either as a single float or an 1D array.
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
        if self.time is None:
            raise ValueError("Need to set the data before calling the transit model.")

        return squeeze(self._evaluate_s(k, t0, p, a, i, e, w))

