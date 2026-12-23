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
"""Checks for the parameter vectors the models cannot be evaluated for.

A NaN passes silently through a transit model: every comparison with a NaN is false, so an exposure at a NaN time from
the transit centre falls outside the transit window and gets the out-of-transit flux. The models need to check their
parameters explicitly.

The checks set ``fastmath=False`` for a reason. A Numba function that does not set the flag inherits it from the first
function that calls it, and is then used as compiled for all of its callers. With ``fastmath`` the compiler assumes that
there are no NaNs or infinities, and removes the checks. For the same reason, a kernel compiled with ``fastmath`` should
call these functions rather than use `isnan` or `isfinite` itself.
"""
from math import isfinite

from numba import njit
from numpy import bool_, empty, ndarray

__all__ = ['all_finite', 'finite_values', 'valid_epochs', 'valid_orbit', 'valid_parameters']


@njit(fastmath=False)
def all_finite(values: ndarray) -> bool:
    """Whether every value of a 1D array is finite."""
    for i in range(values.size):
        if not isfinite(values[i]):
            return False
    return True


@njit(fastmath=False)
def finite_values(values: ndarray) -> ndarray:
    """Whether each value of a 1D array is finite. Used for the zero epochs, which are checked for each light curve."""
    good = empty(values.size, bool_)
    for i in range(values.size):
        good[i] = isfinite(values[i])
    return good


@njit(fastmath=False)
def valid_orbit(p: float, a: float, i: float, e: float, w: float) -> bool:
    """Whether the orbit can be evaluated: finite parameters, a non-zero period, a > 1, and 0 <= e < 1.

    The OpenCL models use the same limits, see `opencltransitmodel.valid_orbits`. The zero epochs are checked
    separately, since a parameter vector can have several.
    """
    return (isfinite(p) and p != 0.0 and isfinite(a) and a > 1.0 and isfinite(i)
            and isfinite(e) and 0.0 <= e < 1.0 and isfinite(w))


@njit(fastmath=False)
def valid_parameters(k: ndarray, t0: float, p: float, a: float, i: float, e: float, w: float) -> bool:
    """Whether a model with a single zero epoch can be evaluated: a valid orbit, and a finite `t0` and radius ratios."""
    return valid_orbit(p, a, i, e, w) and isfinite(t0) and all_finite(k)


@njit(fastmath=False)
def valid_epochs(pv_is_good: ndarray, t0: ndarray) -> ndarray:
    """Whether each epoch of each parameter vector can be evaluated, as an array with the shape of `t0`."""
    good = empty(t0.shape, bool_)
    for ipv in range(t0.shape[0]):
        for iep in range(t0.shape[1]):
            good[ipv, iep] = pv_is_good[ipv] and isfinite(t0[ipv, iep])
    return good
