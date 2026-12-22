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

from typing import Callable, List, Tuple, Union

from numpy import array, atleast_1d, atleast_2d, broadcast_to, float64, full, isscalar, ndarray, pi
from scipy.integrate import trapezoid

from ..ldmodel import LDModel
from ..limb_darkening import evaluate_ld, evaluate_ldi

from .almodel_full import al_full, gauss_rule, harmonic_rule
from .common import population_arrays, radius_ratio_array
from .rrmodel import RoadRunnerModel

__all__ = ['AsymmetricLimbModel']


class AsymmetricLimbModel(RoadRunnerModel):
    """Transit model for a planet with different morning and evening limbs.

    A RoadRunner-type transit model (Parviainen, 2020) for a planet whose sky projection consists of
    two half-disks with different radii that share a centre and a straight dividing line (von Paris et
    al., 2016; Espinoza & Jones, 2021).

    The planet is modelled as a circle with the smaller radius, which is calculated as in
    :class:`~pytransit.models.roadrunner.rrmodel.RoadRunnerModel`, plus the half-ring that the larger
    half-disk adds to it. The flux behind the half-ring is read from a table while the planet is fully
    on the stellar disk, and integrated by quadrature when it crosses the limb.

    Notes
    -----
    The asymmetry is nearly degenerate with the transit centre: a symmetric planet transiting some
    seconds earlier or later gives almost the same light curve. The limb radii are well constrained
    only if the transit centre is known independently or shared between light curves with different
    asymmetries.
    """

    def __init__(self, ldmodel: Union[str, Callable, Tuple[Callable, Callable]] = 'quadratic',
                 ng: int = 39, nq: int = 8, nthreads: int = 1, nrad: int = 3, nang: int = 4, nz_ring: int = 16):
        """Initialize the asymmetric limb transit model.

        Parameters
        ----------
        ldmodel
            Limb darkening model, see :class:`~pytransit.models.roadrunner.rrmodel.RoadRunnerModel`.
        ng, nq
            Resolution of the mean intensity table of the circular part of the planet, see
            :class:`~pytransit.models.roadrunner.rrmodel.RoadRunnerModel`.
        nthreads
            Number of threads to use for the model computation. The numba thread count is
            process-global, so the model created last defines the thread count for all models.
        nrad
            Number of radial quadrature nodes per segment of the half-ring between the two limb radii.
            The default is sufficient for radius ratio differences up to about 0.05.
        nang
            Number of angular quadrature nodes per segment of the half-ring when it crosses the limb.
        nz_ring
            Number of nodes in the table used for the half-ring when the planet is fully on the
            stellar disk. Must be at least four.
        """
        super().__init__(ldmodel, ng=ng, nq=nq, nthreads=nthreads, small_planet_limit=None)
        if nz_ring < 4:
            raise ValueError(f"The half-ring table needs at least 4 nodes, got nz_ring={nz_ring}.")
        self.nz_ring: int = int(nz_ring)
        self._rrad = gauss_rule(nrad)
        self._rang = gauss_rule(nang)
        self._hrule = harmonic_rule(max(16, 2 * nang))

    def evaluate(self, k1: Union[float, ndarray], k2: Union[float, ndarray], phi: Union[float, ndarray],
                 ldc: Union[ndarray, List],
                 t0: Union[float, ndarray], p: Union[float, ndarray], a: Union[float, ndarray],
                 i: Union[float, ndarray], e: Union[float, ndarray] = 0.0, w: Union[float, ndarray] = 0.0,
                 copy: bool = True) -> ndarray:
        """Evaluate the transit model for a set of scalar or vector parameters.

        Parameters
        ----------
        k1
            Radius ratio(s) of the limb facing `phi`, as a float, a 1D vector, or a 2D array. A 1D
            vector is read as the radius ratios per passband when evaluating a single parameter
            vector, and as one radius ratio per parameter vector when evaluating a population. Give
            a population passband-dependent radius ratios as an ``(npv, npb)`` array.
        k2
            Radius ratio(s) of the opposite limb, given as `k1`.
        phi
            The direction the `k1` limb faces on the sky, in radians, as a float or a 1D vector with
            one value per parameter vector. The angle is measured from the x-axis of the sky plane
            (the direction of orbital motion at mid-transit) towards the y-axis, and stays fixed on
            the sky. With ``phi = 0``, `k1` is the leading limb and `k2` the trailing limb, which are
            the morning and evening limbs of a tidally locked planet on a prograde orbit. For
            inclinations below 90 degrees the planet crosses the star at negative y, so the y-axis
            points from the planet towards the star's centre at mid-transit.
        ldc
            Limb darkening coefficients as a 1D or 2D array. For multiple parameter vectors with
            multiple passbands, the coefficients should be given as a 3D array with a shape
            [npv, npb, ncoef].
        t0
            Transit center(s) as a float or a 1D vector.
        p
            Orbital period(s) as a float or a 1D vector. Sets the number of parameter vectors.
        a
            Orbital semi-major axis (axes) divided by the stellar radius as a float or a 1D vector.
        i
            Orbital inclination(s) as a float or a 1D vector.
        e : optional
            Orbital eccentricity as a float or a 1D vector.
        w : optional
            Argument of periastron as a float or a 1D vector.
        copy : optional
            Kept for compatibility with the PyTransit transit model API; currently unused.

        Returns
        -------
        ndarray
            Modelled flux either as a 1D or 2D ndarray with a shape [npt] or [npv, npt]. The fluxes
            of a parameter vector with a non-finite parameter, an invalid orbit (``a <= 1``, or `e`
            outside [0, 1)), or a radius ratio outside (0, 1], are NaN.

        Notes
        -----
        The parameters ``(k1, k2, phi)`` and ``(k2, k1, phi + pi)`` describe the same planet, so `phi`
        should be restricted to a half circle when it is a free parameter. The limbs contribute
        ``k1**2 / 2`` and ``k2**2 / 2`` to the transit depth.
        """
        npv = 1 if isscalar(p) else atleast_1d(p).size
        k1 = self._limb_radii(k1, npv, 'k1')
        k2 = self._limb_radii(k2, npv, 'k2')
        phi = atleast_1d(phi).astype(float)
        if phi.shape not in ((1,), (npv,)):
            raise ValueError(f"The angle phi should be a scalar or have a shape ({npv},), got {phi.shape}.")
        if phi.size != npv:
            phi = full(npv, phi[0])
        if all(isscalar(x) for x in (t0, p, a, i, e, w)):
            # The most common case, for which the general argument normalisation is relatively slow.
            t0 = full((npv, self.nep), t0, dtype=float64)
            p, a, i, e, w = (array([x], dtype=float64) for x in (p, a, i, e, w))
        else:
            t0, p, a, i, e, w = population_arrays(t0, p, a, i, e, w, nep=self.nep)
        ldp, istar = self._intensity_profiles(ldc, npv)
        flux = al_full(self.time, k1, k2, phi, t0, p, a, i, e, w, self.parallel,
                       self.lcids, self.pbids, self.epids, self.nsamples, self.exptimes,
                       ldp, istar, self._t0, self._dt, self._rules, self.ng,
                       self._rrad, self._rang, self._hrule, self.nz_ring)
        return flux[0] if npv == 1 else flux

    def _limb_radii(self, k: Union[float, ndarray], npv: int, name: str) -> ndarray:
        """The radius ratios of one limb as a contiguous ``(npv, npb)`` array."""
        if isscalar(k):
            return full((npv, self.npb), k, dtype=float64)
        k = radius_ratio_array(k, npv)
        if k.shape[1] not in (1, self.npb):
            raise ValueError(f"The radius ratios {name} should be given either as an [npv, 1] or [npv, npb] array, "
                             f"got {k.shape[1]} radius ratios for {self.npb} passbands.")
        return broadcast_to(k, (npv, self.npb)).copy()

    def _intensity_profiles(self, ldc: Union[ndarray, List], npv: int) -> Tuple[ndarray, ndarray]:
        """The tabulated intensity profiles and their integrals over the stellar disk."""
        ldc = atleast_2d(ldc)
        if ldc.ndim == 2:
            ldc = ldc.reshape((npv, self.npb, -1))
        if isinstance(self.ldmodel, LDModel):
            return self.ldmodel(self.mu, ldc)
        if self._ld_evaluator is not None:
            return self._ld_evaluator(self.mu, ldc.astype(float64))
        ldp = evaluate_ld(self.ldmodel, self.mu, ldc)
        if self.ldmmean is not None:
            return ldp, evaluate_ldi(self.ldmmean, ldc)
        ldpi = evaluate_ld(self.ldmodel, self._ldmu, ldc)
        return ldp, 2 * pi * trapezoid(self._ldz * ldpi, self._ldz, axis=-1)
