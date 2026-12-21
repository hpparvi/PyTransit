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

from numpy import squeeze, asarray, atleast_1d, broadcast_to, ascontiguousarray
from numpy.typing import NDArray
from .roadrunner.model_eclipse import eclipse_model
from .transitmodel import TransitModel

__all__ = ['EclipseAreaModel']

npfloat = Union[float, NDArray]


class EclipseAreaModel(TransitModel):
    r"""Secondary eclipse model that returns the visible area of the planet disk.

    Models the occultation of the planet by the star, but instead of a normalised light curve
    returns the sky-projected area of the planet disk that is not hidden behind the star, in units
    of the squared stellar radius: :math:`\pi k^2` out of eclipse, and zero when the planet is
    fully behind the star.

    The area is returned, rather than a flux, because it is the purely geometric part of the
    planet's signal. The stellar disk has an area of :math:`\pi` in the same units, so the flux
    from the planet relative to the flux from the star is the visible area multiplied by the
    planet-star surface brightness ratio :math:`S_\mathrm{p}/S_\star`

    .. math::

        \frac{F_\mathrm{p}(t)}{F_\star} = \frac{S_\mathrm{p}(t)}{S_\star} \frac{A(t)}{\pi},

    where :math:`A` is the value returned by `evaluate`. The eclipse depth,
    :math:`k^2 S_\mathrm{p}/S_\star`, follows from the radius ratio and the brightness ratio and
    needs no separate flux ratio parameter. The brightness ratio can be a constant, a value per
    passband, or a function of time such as a phase curve, which makes the model a multiplicative
    building block for planetary emission and reflection models. The light curve normalised to
    the stellar flux is ``1 + s * area / pi``.

    The eclipse is observed later than the orbit alone predicts, because the light from the planet
    travels the diameter of the orbit farther at eclipse than at transit: roughly
    :math:`2 a R_\star / c`. The model applies this light travel time correction when the stellar
    radius `rstar` is given to `evaluate` in solar radii. The correction is off by default
    (``rstar=0``).

    Examples
    --------
    ::

        from numpy import pi
        from pytransit import EclipseAreaModel

        em = EclipseAreaModel()
        em.set_data(time)
        area = em.evaluate(k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi, rstar=1.2)

        sbratio = 0.05                      # Planet-star surface brightness ratio
        flux = 1.0 + sbratio * area / pi    # Light curve normalised to the stellar flux

    See Also
    --------
    EclipseModel : eclipse model that returns a normalised light curve for a given flux ratio.
    EclipseSpectroscopyModel : eclipse model for spectroscopic time series.
    """

    def __init__(self) -> None:
        super().__init__()

    def evaluate(self, k: npfloat, t0: npfloat, p: npfloat, a: npfloat, i: npfloat, e: npfloat = None, w: npfloat = None,
                 rstar: float = 0.0, copy: bool = True) -> NDArray:
        r"""Evaluates the visible planet disk area for a set of scalar or vector parameters.

        Parameters
        ----------
        k
            Radius ratio(s) either as a single float or a 1D vector.
        t0
            Transit center(s) as a float, a 1D vector with a value for each parameter vector, or a
            2D array with shape (npv, nep) when the transit centers differ between the epochs set
            with the `epids` argument of `set_data`. For a single parameter vector, a 1D vector
            gives the transit center for each epoch.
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
        rstar
            Stellar radius in solar radii as a float, used to delay the eclipse by the light
            travel time between the transit and the eclipse. The default, 0, applies no delay.

        Returns
        -------
        Visible area of the planet disk in units of the squared stellar radius, with shape (npt) or
        (npv, npt): :math:`\pi k^2` out of eclipse, and zero when the planet is fully behind the
        star.

        Notes
        -----
        The returned area is meant to be multiplied by the planet-star surface brightness ratio.
        The stellar disk area is :math:`\pi` in the same units, so ``s * area / pi`` is the planet
        flux relative to the stellar flux for a surface brightness ratio ``s``, and
        ``1 + s * area / pi`` is the light curve normalised to the stellar flux.
        """

        e = 0.0 if e is None else e
        w = 0.0 if w is None else w
        k, p, a, i, e, w = [atleast_1d(asarray(v, dtype='d')) for v in (k, p, a, i, e, w)]
        t0 = asarray(t0, dtype='d')

        # Scalar parameters are shared by all the parameter vectors. The kernel does not check the
        # array bounds, so every parameter needs to have a value for every parameter vector.
        npv = max(v.size for v in (k, p, a, i, e, w))
        if t0.ndim == 2:
            npv = max(npv, t0.shape[0])
        elif npv == 1:
            t0 = t0.reshape((1, -1))    # One parameter vector: a 1D t0 gives the centre for each epoch
        else:
            t0 = t0.reshape((-1, 1))    # Many parameter vectors: a 1D t0 gives the centre for each vector
        k, p, a, i, e, w = [ascontiguousarray(broadcast_to(v, (npv,))) for v in (k, p, a, i, e, w)]
        t0 = ascontiguousarray(broadcast_to(t0, (npv, t0.shape[1])))
        if self.epids.max() >= t0.shape[1]:
            raise ValueError("The transit centers must be given for every epoch set with `epids`.")

        return squeeze(eclipse_model(self.time, k, t0, p, a, i, e, w, rstar, self.nlc, self.lcids, self.epids, self.nsamples, self.exptimes))
