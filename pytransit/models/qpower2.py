# -*- coding: utf-8 -*-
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

"""QPower2 transit model.

This module offers the QPower2 class implementing the transit model by Maxted & Gill (A&A, 622, A33, 2019).
"""
from typing import Union, Optional

from numpy import squeeze, ndarray, asarray, atleast_1d, isscalar

from .numba.qpower2_nb import qpower2_model_s, qpower2_model_v
from ._deprecation import deprecated_evaluation_method
from .roadrunner.common import population_arrays, radius_ratio_array
from .transitmodel import TransitModel

__all__ = ['QPower2Model']

class QPower2Model(TransitModel):
    """QPower2 transit model by Maxted & Gill (A&A, 622, A33, 2019).
    """

    def _evaluate_s(self, k, ldc, t0, p, a, i, e, w) -> ndarray:
        return qpower2_model_s(self.time, asarray(k), self._population_ldc(ldc, 1)[0], self._light_curve_zero_epochs(t0),
                               p, a, i, e, w, self.lcids, self.pbids, self.nsamples, self.exptimes)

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

        # Scalar parameters branch
        # ------------------------
        if isscalar(p):
            flux = self._evaluate_s(k, ldc, t0, p, a, i, 0.0 if e is None else e, 0.0 if w is None else w)

        # Parameter population branch
        # ---------------------------
        else:
            npv = atleast_1d(p).size
            k = radius_ratio_array(k, npv)
            t0, p, a, i, e, w = population_arrays(t0, p, a, i, 0.0 if e is None else e, 0.0 if w is None else w, nep=self.nep)
            flux = qpower2_model_v(self.time, k, self._population_ldc(ldc, npv), t0[:, self.epids], p, a, i, e, w, self.lcids, self.pbids, self.nsamples, self.exptimes)
        return squeeze(flux)

    @deprecated_evaluation_method()
    def evaluate_ps(self, k: float, ldc: ndarray, t0: float, p: float, a: float, i: float, e: float = 0., w: float = 0.) -> ndarray:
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
        assert self.time is not None, "Need to set the data before calling the transit model."
        return squeeze(self._evaluate_s(k, ldc, t0, p, a, i, e, w))
