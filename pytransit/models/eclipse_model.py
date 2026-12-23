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

from typing import Union, Optional

from meepmeep.backends.numba.newton import eclipse_light_travel_time
from numba import njit
from numpy import ndarray, squeeze, zeros, asarray, atleast_1d, isscalar, ones, any as npany
from .numba.ma_uniform_nb import uniform_model_v, uniform_model_s
from .numba.validity import valid_orbit
from ._deprecation import deprecated_evaluation_method
from .roadrunner.common import population_arrays, radius_ratio_array
from .transitmodel import TransitModel

__all__ = ['EclipseModel']

npfloat = Union[float, ndarray]


@njit
def _eclipse_light_travel_times(p, a, i, e, w, rstar):
    """Light travel time delays between the transit and the eclipse for a set of parameter vectors [d]."""
    npv = p.size
    ltt = zeros(npv)
    for ipv in range(npv):
        # Invalid orbits are left to the model kernel, which returns NaN for them.
        if valid_orbit(p[ipv], a[ipv], i[ipv], e[ipv], w[ipv]):
            ltt[ipv] = eclipse_light_travel_time(p[ipv], a[ipv], i[ipv], e[ipv], w[ipv], rstar[ipv])
    return ltt


class EclipseModel(TransitModel):
    """Secondary eclipse (occultation) model with an explicit planet-star surface brightness ratio.

    Models the occultation of the planet by the star. The planet is treated as a uniform disk,
    which is a good approximation for the dayside emission of most planets, and the eclipse
    geometry is the transit geometry with the sign of the projected distance reversed.

    The depth of the event is set by the radius ratio `k` and the `fr` argument of `evaluate`.
    Despite its name, `fr` is the planet-star *surface brightness* ratio, the ratio of the fluxes
    per unit disk area, and not the ratio of the disk-integrated fluxes: the eclipse depth is
    ``k**2 * fr``. With `fr` given, the model returns a light curve normalised to unity out of
    eclipse and dipping to ``1 - k**2 * fr`` at its bottom, so it can be multiplied straight into
    a transit model. For a disk-integrated planet-star flux ratio ``f``, use ``fr = f / k**2``.
    Without `fr`, the model returns the raw uniform-disk occultation profile with a depth of
    ``k**2``, which is useful when the brightness ratio is applied later or fitted separately per
    passband.

    The eclipse is observed later than the orbit alone predicts, because the light from the planet
    travels the diameter of the orbit farther at eclipse than at transit: roughly
    ``2 a R_star / c``, some tens of seconds for a hot Jupiter. The model applies this light travel
    time correction when the stellar radius `rstar` is given to `evaluate`. The correction is off
    by default (``rstar=0``).

    Examples
    --------
    ::

        from pytransit import EclipseModel

        em = EclipseModel()
        em.set_data(time)
        flux = em.evaluate(k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi, fr=0.1)  # Eclipse depth k**2 * fr = 1e-3

    See Also
    --------
    UniformModel : the same geometry without the brightness ratio, via ``eclipse=True``.
    EclipseSpectroscopyModel : eclipse model for spectroscopic time series.
    """

    def __init__(self) -> None:
        super().__init__()

    def evaluate(self, k: npfloat, t0: npfloat, p: npfloat, a: npfloat, i: npfloat, e: npfloat = None, w: npfloat = None,
                 fr: npfloat = None, multiplicative: bool = False, copy: bool = True, rstar: npfloat = 0.0) -> ndarray:
        """Evaluates a secondary eclipse model for a set of scalar or vector parameters.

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
        fr
            Planet-star surface brightness ratio. With scalar orbital parameters, a float or a 1D
            vector with a value for each passband. With vector orbital parameters, a float, a 1D
            vector with a value for each parameter vector, or a 2D array with shape (npv, npb).
            The eclipse depth is ``k**2 * fr``, so a disk-integrated flux ratio ``f`` corresponds
            to ``fr = f / k**2``.
        multiplicative
            If True, will return the fraction of the visible planet disk area to the total planet disk area
        copy
        rstar
            Stellar radius in solar radii as a float or a 1D vector, used to delay the eclipse by the
            light travel time between the transit and the eclipse. The default, 0, applies no delay.

        Notes
        -----
        The model can be evaluated either for one set of parameters or for many sets of parameters simultaneously.
        The orbital parameters can be given either as a float or a 1D array-like (preferably ndarray for optimal speed.)

        Returns
        -------
        Transit model
        """

        e = 0.0 if e is None else e
        w = 0.0 if w is None else w

        # Scalar parameters branch
        # ------------------------
        if isscalar(p):
            k = asarray(k)
            t0 = self._light_curve_zero_epochs(t0)
            rstar = float(squeeze(rstar))
            if rstar != 0.0 and valid_orbit(p, a, i, e, w):
                t0 = t0 + eclipse_light_travel_time(p, a, i, e, w, rstar)

            flux = uniform_model_s(self.time, k, t0, p, a, i, e, w, self.lcids, self.pbids, self.nsamples,
                                   self.exptimes, zsign=-1.0)

        # Parameter population branch
        # ---------------------------
        else:
            npv = atleast_1d(p).size
            k = radius_ratio_array(k, npv)
            t0, p, a, i, e, w = population_arrays(t0, p, a, i, e, w, nep=self.nep)

            if npany(asarray(rstar) != 0.0):
                t0 = t0 + _eclipse_light_travel_times(p, a, i, e, w, asarray(rstar, dtype='d') * ones(npv))[:, None]

            flux = uniform_model_v(self.time, k, t0[:, self.epids], p, a, i, e, w, self.lcids, self.pbids, self.nsamples, self.exptimes,
                                   zsign=-1.0)

        if fr is not None:
            flux = 1.0 + (flux - 1.0) * self._per_point(fr, flux, 'fr')
        elif multiplicative:
            flux = 1.0 + (flux - 1.0) / self._per_point(k, flux, 'k')**2

        return squeeze(flux)

    def _per_point(self, v, flux: ndarray, name: str):
        """Expands a per-parameter-vector or per-passband quantity so that it broadcasts with the flux array.

        The flux is either a 1D array with shape (npt) from a scalar evaluation, where a 1D `v` holds a value
        for each passband, or a 2D array with shape (npv, npt), where a 1D `v` holds a value for each parameter
        vector and a 2D `v` with shape (npv, npb) a value for each parameter vector and passband.
        """
        v = asarray(v, dtype='d')
        if v.ndim == 0:
            return v
        pbids = self.pbids[self.lcids]  # Passband index for each time
        if flux.ndim == 1:
            if v.ndim != 1:
                raise ValueError(f"`{name}` must be a float or a 1D vector with a value for each passband "
                                 f"when evaluating the model for scalar orbital parameters.")
            return v[0] if v.size == 1 else self._take_passbands(v, pbids, name)
        npv = flux.shape[0]
        if v.ndim == 1:
            v = v.reshape((-1, 1))
        if v.ndim != 2 or v.shape[0] not in (1, npv):
            raise ValueError(f"`{name}` must be a float, a 1D vector with shape (npv), or a 2D array with shape "
                             f"(npv, npb) when evaluating the model for {npv} parameter vectors.")
        return v if v.shape[1] == 1 else self._take_passbands(v, pbids, name)

    @staticmethod
    def _take_passbands(v: ndarray, pbids: ndarray, name: str):
        if pbids.max() >= v.shape[-1]:
            raise ValueError(f"`{name}` has {v.shape[-1]} passband values, but the data has {pbids.max() + 1} passbands.")
        return v[..., pbids]

    @deprecated_evaluation_method()
    def evaluate_ps(self, k: float, t0: float, p: float, a: float, i: float, e: float = 0., w: float = 0., fr: Optional[float] = None) -> ndarray:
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
         fr : float, optional
             Planet-star surface brightness ratio as a float. The eclipse depth is ``k**2 * fr``.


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

        k = asarray(k)
        flux = uniform_model_s(self.time, k, self._light_curve_zero_epochs(t0), p, a, i, e, w, self.lcids, self.pbids,
                               self.nsamples, self.exptimes, zsign=-1.0)
        if fr is not None:
            flux = 1.0 + (flux - 1.0) * fr
        return squeeze(flux)
