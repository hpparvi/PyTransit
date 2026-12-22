#  PyTransit: fast and easy exoplanet transit modelling in Python.
#  Copyright (C) 2010-2021  Hannu Parviainen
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
from typing import Iterable, Tuple, Union

from astropy import units as u
from astropy.constants import R_sun, M_sun
from matplotlib.patches import Circle
from matplotlib.pyplot import subplots, setp
from numpy import linspace, sin, cos, array, ndarray, asarray, squeeze, cross, newaxis, pi, where, nan, full, degrees, \
    zeros, polyfit, atleast_1d, nansum, zeros_like, isfinite, inf
from numpy.linalg import norm
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from ._deprecation import deprecated_evaluation_method
from .transitmodel import TransitModel
from .numba.gdmodel import create_star_xy, create_planet_xy, map_osm, xy_taylor_vt, oblate_model_s, \
    luminosity_v2, planck, create_star_luminosity
from .numba.validity import valid_parameters
from ..contamination.filter import Filter, DeltaFilter
from ..stars import read_bt_settl_table, read_husser2013_table
from meepmeep.backends.numba.point2d import solve2d, find_contact_point

from ..orbits import as_from_rhop, i_from_baew
from ..utils.octasphere import octasphere


def bt_settl_table(filters, tmin: float = 1200., tmax: float = 7000., nt: int = 200):
    """Calculates an interpolation table for passband-integrated flux as a function of temperature.
    """
    if tmax > 7000:
        raise ValueError('tmax for BT-SETTL model has to be smaller or equal to 7000 K.')
    if tmin < 1200:
        raise ValueError('tmax for BT-SETTL model has to be larger or equal to 1200 K.')

    temperatures = linspace(tmin, tmax, nt)
    npb = len(filters)

    spectra = read_bt_settl_table()
    wl_table = spectra.columns.values.astype('d')
    t_table = spectra.index.values
    spectra = interp1d(wl_table, spectra, bounds_error=False, fill_value=0.0)
    fluxes = zeros((npb, t_table.size))
    for i, f in enumerate(filters):
        wl, tr = f.sample()
        if wl.ndim == 0:
            fluxes[i] = spectra(wl) * tr
        else:
            fluxes[i] = (spectra(wl) * tr).mean(1)
    fluxes = interp1d(t_table, fluxes)(temperatures)
    fluxes /= fluxes.max(1)[:, newaxis]

    return fluxes, tmin, temperatures[1] - temperatures[0]


def husser2013_table(filters, tmin: float = 2500, tmax: float = 12000, nt: int = 200):
    """Calculates an interpolation table for passband-integrated flux as a function of temperature.
    """
    if tmax > 12000:
        raise ValueError('tmax for the Husser2013 model has to be smaller or equal to 12000 K.')
    if tmin < 2500:
        raise ValueError('tmax for the Husser2013 model has to be larger or equal to 2500 K.')

    temperatures = linspace(tmin, tmax, nt)
    npb = len(filters)

    spectra = read_husser2013_table()
    wl_table = spectra.columns.values.astype('d')
    t_table = spectra.index.values
    spectra = interp1d(wl_table, spectra, bounds_error=False, fill_value=0.0)
    fluxes = zeros((npb, t_table.size))
    for i, f in enumerate(filters):
        wl, tr = f.sample()
        if wl.ndim == 0:
            fluxes[i] = spectra(wl) * tr
        else:
            fluxes[i] = (spectra(wl) * tr).mean(1)
    fluxes = interp1d(t_table, fluxes)(temperatures)
    fluxes /= fluxes.max(1)[:, newaxis]
    return fluxes, tmin, temperatures[1] - temperatures[0]


def blackbody_table(filters, tmin: float = 1200, tmax: float = 12000, nt: int = 200):
    """Calculates an interpolation table for passband-integrated flux as a function of temperature.
    """
    temperatures = linspace(tmin, tmax, nt)
    npb = len(filters)

    fluxes = zeros((npb, nt))
    for i, f in enumerate(filters):
        wl, tr = f.sample()
        wl *= 1e-9
        for j, t in enumerate(temperatures):
            fluxes[i, j] = (planck(wl, t) * tr).mean()
    fluxes /= fluxes.max(1)[:,newaxis]
    return fluxes, tmin, temperatures[1] - temperatures[0]


class GravityDarkenedModel(TransitModel):
    """Transit model for a gravity-darkened fast-rotating oblate star.

    Transit model for a gravity-darkened fast-rotating oblate star following Barnes (ApJ, 2009, 705).
    """

    def __init__(self, filters: Union[float, Filter, Iterable[Filter]], rstar: float = 1.0,
                 sres: int = 160, pres: int = 20, tres: int = 60, model: str = 'blackbody',
                 tmin: float = 5000, tmax: float = 7000, accurate_mu: bool = True):
        """

        Parameters
        ----------
        filters
            Either the effective wavelength [nm], a Filter object, or a list of Filter objects.
        rstar
            Stellar radius [R_Sun]
        sres
            Stellar discretization resolution. Sets the accuracy of the normalising stellar flux.
        pres
            Planet discretization resolution. Sets the accuracy of the mean stellar intensity
            behind the planet, mostly at ingress and egress.
        tres
            Orbit discretization resolution.
        model
            The stellar model to use. Can be either 'blackbody', 'husser2013', or 'bt-settl'.
        tmin
            Minimum allowed temperature [K].
        tmax
            Maximum allowed temperature [K].

        Notes
        -----
        With the default resolution the model error is 30 to 50 ppm for a radius ratio of 0.1.
        ``sres=160, pres=40, tres=240`` brings it to 10 to 25 ppm at roughly eight times the cost.
        """
        super().__init__()

        assert model in ('blackbody', 'husser2013', 'bt-settl')
        self.model = model
        self.accurate_mu = accurate_mu

        if isinstance(filters, (float, int)):
            self.filters = (DeltaFilter('default', float(filters)),)
        elif isinstance(filters, Filter):
            self.filters = (filters,)
        else:
            self.filters = filters

        self.rstar = (rstar*u.R_sun).to(u.m).value     # Stellar equator radius  [m]
        self.sres = sres                   # Integration resolution for the star
        self.pres = pres                   # Integration resolution for the planet
        self.tres = tres
        self.tmin = tmin                   # Minimum temperature [K]
        self.tmax = tmax                   # Maximum temperature [K]

        if self.model == 'blackbody':
            self._flux_table, self._teff0, self._dteff = blackbody_table(self.filters, tmin, tmax)
        elif self.model == 'husser2013':
            self._flux_table, self._teff0, self._dteff = husser2013_table(self.filters, tmin, tmax)
        else:
            self._flux_table, self._teff0, self._dteff = bt_settl_table(self.filters, tmin, tmax)

        self._ts, self._xs, self._ys = create_star_xy(sres)
        self._xp, self._yp = create_planet_xy(pres)

    def visualize(self, k, p, rho, b, e, w, alpha, rperiod, tpole, istar, beta, ldc, figsize=(5, 5), ax=None,
                  ntheta=18, vmin: float = 0.0, vmax: float = 1.0, passband: int = 0):
        """Plot the gravity-darkened stellar disk with the planet's path across it.

        The quickest way to check that a parameter set means what you think it does: the plot shows
        the oblateness of the star, the temperature gradient from the hot poles to the cool
        equator, and where the planet crosses.

        Parameters
        ----------
        k, p, rho, rperiod, tpole, beta, ldc, e, w
            Physical parameters, as in `evaluate_ps`.
        b : float
            Impact parameter, used in place of the inclination.
        alpha : float
            Projected spin-orbit angle in radians.
        istar : float
            Stellar inclination in radians.
        figsize : tuple, optional
            Figure size in inches, used only when `ax` is not given.
        ax : matplotlib.axes.Axes, optional
            Axes to draw into. A new figure is created if this is `None`.
        ntheta : int, optional
            Number of azimuthal samples used to draw the stellar surface.
        vmin, vmax : float, optional
            Colour scale limits for the surface brightness.
        passband : int, optional
            Index of the passband to draw.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, or `None` when drawing into supplied axes.
        """
        if ax is None:
            fig, ax = subplots(figsize=figsize)
            ax.set_aspect(1.)
        else:
            fig, ax = None, ax

        ldc = asarray(ldc, dtype=float).reshape((-1, 2))
        if ldc.shape[0] == 1:
            ldc = ldc.repeat(passband + 1, axis=0)
        a = as_from_rhop(rho, p)
        inc = i_from_baew(b, a, e, w)
        mstar, ostar, gpole, f, _ = map_osm(rstar=self.rstar, dstar=rho, rperiod=rperiod, phi=0.0)

        # Plot the star
        # -------------
        vertices_original, faces = octasphere(4)
        vertices = vertices_original.copy()
        vertices[:, 1] *= (1.0 - f)

        triangles = vertices[faces]
        centers = triangles.mean(1)
        normals = cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        nlength = norm(normals, axis=1)
        normals /= nlength[:, newaxis]

        rotation = Rotation.from_rotvec((0.5 * pi - istar) * array([1, 0, 0]))
        rn = rotation.apply(normals)
        rc = rotation.apply(centers)

        mask = rn[:, 2] < 0.0
        l = luminosity_v2(centers[mask], normals[mask], istar, mstar, self.rstar, ostar, tpole, gpole, beta,
                         ldc, passband, self._flux_table, self._teff0, self._dteff)
        l /= l.max()
        ax.tripcolor(rc[mask, 0], rc[mask, 1], l, shading='gouraud', vmin=vmin, vmax=vmax)

        nphi = 180
        theta = linspace(0 + 0.1, pi - 0.1, ntheta)
        phi = linspace(0, 2 * pi, nphi)
        for i in range(theta.size):
            y = (1.0 - f) * cos(theta[i])
            x = cos(phi) * sin(theta[i])
            z = sin(phi) * sin(theta[i])
            v = rotation.apply(array([x, full(nphi, y), z]).T)
            m = v[:, 2] < 0.0
            ax.plot(where(m, v[:, 0], nan), v[:, 1], 'k--', lw=1.5, alpha=0.25)

        # Plot the orbit
        # --------------
        cf = solve2d(0.0, p, a, inc, e, w)
        c1 = find_contact_point(k, 1, cf)
        c4 = find_contact_point(k, 4, cf)
        time = linspace(2 * c1, 2 * c4, 100)

        ox, oy = xy_taylor_vt(time, alpha, cf)
        ax.plot(ox, oy, 'k')

        pxy = xy_taylor_vt(array([0.0]), alpha, cf)
        ax.add_artist(Circle(pxy, k, zorder=10, fc='k'))

        # Plot the info
        # -------------
        ax.text(0.025, 0.95, f"i$_\\star$ = {degrees(istar):.1f}$^\\circ$", transform=ax.transAxes)
        ax.text(0.025, 0.90, f"i$_\\mathrm{{p}}$ = {degrees(inc):.1f}$^\\circ$", transform=ax.transAxes)
        ax.text(1 - 0.025, 0.95, fr"$\alpha$ = {degrees(alpha):.1f}$^\circ$", transform=ax.transAxes, ha='right')
        ax.text(0.025, 0.05, f"f = {f:.1f}", transform=ax.transAxes)

        setp(ax, xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), xticks=[], yticks=[])
        if fig is not None:
            fig.tight_layout()
        return ax

    def evaluate(self, k: Union[float, ndarray], rho: float, rperiod: float, tpole: float, phi: float,
                 beta: float, ldc: Union[ndarray, Iterable[float]], t0: float, p: float, a: float, i: float,
                 l: float = 0.0, e: float = 0.0, w: float = 0.0, copy: bool = True) -> ndarray:
        """Evaluate the transit model for a single set of parameters.

        Parameters
        ----------
        k : float or array-like
            Radius ratio as a float, or one radius ratio per passband as a 1D array.
        rho : float
            Stellar density [g/cm^3].
        rperiod : float
            Stellar rotation period [d].
        tpole : float
            Temperature at the pole [K].
        phi : float
            Star's obliquity to the plane of the sky [rad].
        beta : float
            Gravity darkening exponent.
        ldc : array-like
            Quadratic limb darkening coefficients, two per passband, as a flat list or array, or as a 2D
            array with one row per passband.
        t0 : float
            Zero epoch.
        p : float
            Orbital period [d].
        a : float
            Scaled orbital semi-major axis [R_star].
        i : float
            Orbital inclination [rad].
        l : float, optional
            Orbital azimuth angle, the projected spin-orbit angle [rad].
        e : float, optional
            Orbital eccentricity.
        w : float, optional
            Argument of periastron [rad].
        copy : bool, optional
            Kept for compatibility with the transit model API; currently unused.

        Returns
        -------
        ndarray
            Modelled flux as a 1D ndarray.

        Notes
        -----
        Unlike the other transit models, this model evaluates one parameter vector per call.
        """
        return self._evaluate(atleast_1d(asarray(k, dtype=float)), rho, rperiod, tpole, phi, beta,
                              asarray(ldc, dtype=float), t0, p, a, i, l, e, w)

    @deprecated_evaluation_method()
    def evaluate_ps(self, k: Union[float, ndarray], rho: float, rperiod: float, tpole: float, phi: float,
                    beta: float, ldc: ndarray, t0: float, p: float, a: float, i: float, l: float = 0.0,
                    e: float = 0.0, w: float = 0.0, copy: bool = True) -> ndarray:
        """Evaluate the transit model for a set of scalar parameters.

        Parameters
        ----------
        k : array-like
            Radius ratio(s) either as a single float or an 1D array
        rho : float
            Stellar density [g/cm^3]
        rperiod : float
            Stellar rotation period [d]
        tpole : float
            Temperature at the pole [K]
        phi : float
            Star's obliquity to the plane of the sky [rad]
        beta: float
            Gravity darkening parameter
        ldc : array-like
            Limb darkening coefficients as a 1D array
        t0 : float
            Zero epoch
        p : float
            Orbital period [d]
        a : float
            Scaled orbital semi-major axis [R_star]
        i : float
            Orbital inclination [rad]
        l : float
            Orbital azimuth angle [rad]
        e : float, optional
            Orbital eccentricity
        w : float, optional
            Argument of periastron

        Returns
        -------
        ndarray
            Modelled flux as a 1D ndarray.
        """
        return self._evaluate(asarray(k), rho, rperiod, tpole, phi, beta, asarray(ldc), t0, p, a, i, l, e, w)

    def _passband_arrays(self, ldc: Union[ndarray, Iterable[float]]) -> Tuple[ndarray, ndarray]:
        """The limb darkening coefficients and flux tables with one row for each passband of the data.

        The kernels index both by the passband, and loop over the passbands of the flux table, so the two
        arrays must have the same number of rows.
        """
        if self.time is None:
            raise ValueError("Need to set the data before calling the transit model.")
        if self.npb > self._flux_table.shape[0]:
            raise ValueError(f"The data has {self.npb} passbands, but the model was created with "
                             f"{self._flux_table.shape[0]} filters.")
        ldc = asarray(ldc, dtype=float)
        if ldc.size != 2 * self.npb:
            raise ValueError("The quadratic model needs two limb darkening coefficients per passband")
        return ldc.reshape((self.npb, 2)), self._flux_table[:self.npb]

    def _radius_ratios(self, k: Union[float, ndarray]) -> ndarray:
        """The radius ratio for each passband of the data."""
        k = atleast_1d(asarray(k, dtype=float))
        if k.size not in (1, self.npb):
            raise ValueError(f"Give either one radius ratio or one per passband ({self.npb}).")
        return full(self.npb, k[0]) if k.size == 1 else k

    def _evaluate(self, k: Union[float, ndarray], rho: float, rperiod: float, tpole: float, phi: float, beta: float,
                  ldc: ndarray, t0: float, p: float, a: float, i: float, l: float, e: float, w: float) -> ndarray:
        """The model evaluation shared by `evaluate` and the deprecated `evaluate_ps`."""
        ldc, flux_table = self._passband_arrays(ldc)
        k = self._radius_ratios(k)
        if not (valid_parameters(k, t0, p, a, i, e, w) and isfinite([rho, rperiod, tpole, phi, beta, l]).all()):
            return full(self.npt, inf)

        mstar, ostar, gpole, f, feff = map_osm(self.rstar, rho, rperiod, phi)
        sphi, cphi = sin(phi), cos(phi)

        flux = oblate_model_s(self.time, k, t0, p, a, l, i, e, w, ldc, mstar, self.rstar, ostar, tpole, gpole, f, feff,
                              sphi, cphi, beta, flux_table, self._teff0, self._dteff,
                              self.tres, self._ts, self._xs, self._ys,
                              self._xp, self._yp, self.lcids, self.pbids, self.nsamples, self.exptimes, self.npb, self.accurate_mu)

        return squeeze(flux)


    def evaluate_brute(self, k: Union[float, ndarray], rho: float, rperiod: float, tpole: float, phi: float,
                       beta: float, ldc: ndarray, t0: float, p: float, a: float, i: float, l: float = 0.0,
                       e: float = 0.0, w: float = 0.0, copy: bool = True, plot: bool = False, res: int = 300) -> ndarray:
        """Evaluate the model by brute-force integration over a rendered stellar image.

        Renders the gravity-darkened stellar disk onto a ``res`` x ``res`` image and sums the
        pixels the planet covers at each time. This is far slower than `evaluate_ps` but makes no
        approximations beyond the image resolution, which makes it the reference for checking the
        fast model.

        The physical parameters are the same as in `evaluate_ps`.

        Parameters
        ----------
        res : int, optional
            Side length of the rendered stellar image in pixels. Higher is more accurate and
            slower.
        plot : bool, optional
            Draw the rendered star with the planet's path across it.
        copy : bool, optional
            Kept for compatibility with the transit model API; currently unused.

        Returns
        -------
        ndarray
            Modelled flux as a 1D array.

        See Also
        --------
        evaluate_ps : the fast model this one validates.
        """
        mstar, ostar, gpole, f, feff = map_osm(self.rstar, rho, rperiod, phi)
        sphi, cphi = sin(phi), cos(phi)
        ldc, flux_table = self._passband_arrays(ldc)
        k = self._radius_ratios(k)

        st, sx, sy = create_star_xy(res)
        fstar = create_star_luminosity(res, sx, sy, mstar, self.rstar, ostar, tpole, gpole, f,
                                       sphi, cphi, beta, ldc, flux_table, self._teff0, self._dteff, self.accurate_mu)
        px, py = xy_taylor_vt(self.time - t0, l, solve2d(0.0, p, a, i, e, w))

        if plot:
            fig, ax = subplots()
            ax.imshow(fstar[0], extent=(-1, 1, -1, 1), origin='lower')
            ax.plot(px, py)
            fig.tight_layout()

        fnorm = [nansum(fstar[ipb]) for ipb in range(self.npb)]
        rflux = zeros_like(px)
        for j in range(px.size):
            ilc = self.lcids[j]
            ipb = self.pbids[ilc]
            m = ~((sx - px[j]) ** 2 + (sy - py[j]) ** 2 < k[ipb] ** 2).reshape((res, res))
            rflux[j] = nansum(fstar[ipb] * m) / fnorm[ipb]
        return rflux