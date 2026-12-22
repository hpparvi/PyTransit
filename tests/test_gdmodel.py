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

"""`GravityDarkenedModel.evaluate` is the supported replacement for the deprecated `evaluate_ps`."""

import warnings
from math import sqrt

import pytest
from astropy.utils.exceptions import AstropyDeprecationWarning
from meepmeep.backends.numba.point2d import solve2d
from numpy import pi, linspace, arange, array, isfinite, arccos, tile
from scipy.integrate import quad

from pytransit import GravityDarkenedModel
from pytransit.contamination import BoxcarFilter
from pytransit.models.numba.gdmodel import calculate_luminosity_interpolation_table, map_osm, star_planet_overlap

TIMES = linspace(-0.12, 0.12, 300)
PV = dict(rho=0.5, rperiod=0.5, tpole=8000.0, phi=0.3, beta=0.25, t0=0.0, p=2.0, a=5.0, i=0.5 * pi, l=0.4)


@pytest.fixture(scope='module')
def model():
    tm = GravityDarkenedModel(filters=BoxcarFilter('TESS', 600, 1000), model='blackbody', tmin=6000, tmax=9000)
    tm.set_data(TIMES)
    return tm


def test_evaluate_does_not_warn(model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.evaluate(k=array([0.1]), ldc=array([0.2, 0.1]), **PV)
    assert not [w for w in caught if issubclass(w.category, AstropyDeprecationWarning)]


def test_evaluate_matches_evaluate_ps(model):
    flux = model.evaluate(k=array([0.1]), ldc=array([0.2, 0.1]), **PV)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AstropyDeprecationWarning)
        legacy = model.evaluate_ps(k=array([0.1]), ldc=array([0.2, 0.1]), **PV)
    assert isfinite(flux).all() and flux.min() < 0.99
    assert (flux == legacy).all()


def test_evaluate_accepts_a_scalar_radius_ratio_and_list_coefficients(model):
    """`evaluate_ps` needs `k` as a 1D array and `ldc` as an ndarray; `evaluate` converts them."""
    reference = model.evaluate(k=array([0.1]), ldc=array([0.2, 0.1]), **PV)
    assert (model.evaluate(k=0.1, ldc=[0.2, 0.1], **PV) == reference).all()


def test_evaluate_ps_still_warns(model):
    with pytest.warns(AstropyDeprecationWarning):
        model.evaluate_ps(k=array([0.1]), ldc=array([0.2, 0.1]), **PV)


@pytest.mark.parametrize('b', [0.0, 0.3, 0.7, 0.9])
def test_default_resolution_reproduces_a_non_rotating_star(b):
    """Without rotation the star is a limb-darkened sphere, and Mandel & Agol is exact.

    The default resolution reaches about 30 ppm; the earlier defaults (sres=80, pres=5) gave 165 ppm.
    """
    from pytransit import QuadraticModel
    time = linspace(-0.13, 0.13, 300)
    tm = GravityDarkenedModel(filters=BoxcarFilter('blue', 400, 500), model='blackbody', tmin=5000, tmax=9500)
    tm.set_data(time)
    qm = QuadraticModel(interpolate=False)
    qm.set_data(time)
    inc = arccos(b / 6.0)
    flux = tm.evaluate(0.1, 0.3, 1e4, 8500.0, 0.0, 0.22, [0.3, 0.2], 0.0, 3.0, 6.0, inc, 0.0)
    assert abs(flux - qm.evaluate(0.1, [0.3, 0.2], 0.0, 3.0, 6.0, inc)).max() < 4e-5


def _reference_overlap(x, y, k, f):
    """The area of a planet disk inside the projected stellar ellipse, by scanline quadrature."""
    b = 1.0 - f

    def chord(yy):
        dc = k * k - (yy - y) ** 2
        de = 1.0 - (yy / b) ** 2
        if dc <= 0.0 or de <= 0.0:
            return 0.0
        lo, hi = max(x - sqrt(dc), -sqrt(de)), min(x + sqrt(dc), sqrt(de))
        return max(hi - lo, 0.0)

    lo, hi = max(y - k, -b), min(y + k, b)
    return quad(chord, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=200)[0] if hi > lo else 0.0


@pytest.mark.parametrize('x,y', [(0.0, 0.88), (0.0, 0.95), (0.97, 0.0), (0.6, 0.65), (0.2, 0.1), (0.0, 1.2)],
                         ids=['polar-edge', 'polar-limb', 'equatorial-limb', 'diagonal', 'inside', 'outside'])
def test_star_planet_overlap(x, y):
    """The planet must be clipped by the stellar ellipse itself, not by a stretched circle."""
    k, f = 0.1, 0.09
    assert abs(star_planet_overlap(x, y, k, f) - _reference_overlap(x, y, k, f)) < 1e-12


def test_misaligned_transit_over_a_flattened_star_matches_brute_force():
    """A path crossing the stellar poles must make contact where the flattened limb really is.

    Both models carry their own resolution error (tens of ppm); the stretched-circle overlap the
    fast model used before missed by about 300 ppm.
    """
    tm = GravityDarkenedModel(filters=BoxcarFilter('blue', 400, 500), model='blackbody', tmin=5000, tmax=9500)
    tm.set_data(linspace(-0.13, 0.13, 300))
    args = (0.1, 0.3, 0.6, 8500.0, 0.0, 0.22, [0.3, 0.2], 0.0, 3.0, 6.0, arccos(0.3 / 6.0), 0.5 * pi)
    assert abs(tm.evaluate(*args) - tm.evaluate_brute(*args, res=800)).max() < 6e-5


class TestPassbands:
    """Every passband has its own limb darkening coefficients, given as a flat list or as one row per passband."""
    blue, red = BoxcarFilter('blue', 400, 500), BoxcarFilter('red', 700, 900)
    ldc = [0.4, 0.3, 0.2, 0.1]

    @staticmethod
    def _model(filters, npb):
        tm = GravityDarkenedModel(filters=filters, model='blackbody', tmin=6000, tmax=9000)
        tm.set_data(tile(TIMES, npb), lcids=arange(npb).repeat(TIMES.size), pbids=arange(npb))
        return tm

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    def test_passbands_match_single_passband_models(self, method):
        flux = getattr(self._model([self.blue, self.red], 2), method)(k=0.1, ldc=self.ldc, **PV).reshape((2, -1))
        for ipb, band in enumerate((self.blue, self.red)):
            single = getattr(self._model([band], 1), method)(k=0.1, ldc=self.ldc[2 * ipb:2 * ipb + 2], **PV)
            assert abs(flux[ipb] - single).max() < 1e-12

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    def test_flat_and_two_dimensional_coefficients_agree(self, method):
        evaluate = getattr(self._model([self.blue, self.red], 2), method)
        assert (evaluate(k=0.1, ldc=self.ldc, **PV) == evaluate(k=0.1, ldc=array(self.ldc).reshape((2, 2)), **PV)).all()

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    def test_more_filters_than_passbands(self, method):
        """The filters the data does not use need no coefficients, and must not be evaluated."""
        flux = getattr(self._model([self.blue, self.red], 1), method)(k=0.1, ldc=self.ldc[:2], **PV)
        assert (flux == getattr(self._model([self.blue], 1), method)(k=0.1, ldc=self.ldc[:2], **PV)).all()

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    def test_more_passbands_than_filters_raises(self, method):
        with pytest.raises(ValueError, match='filter'):
            getattr(self._model([self.blue], 2), method)(k=0.1, ldc=self.ldc, **PV)

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    def test_wrong_number_of_coefficients_raises(self, method):
        with pytest.raises(ValueError, match='two limb darkening coefficients'):
            getattr(self._model([self.blue, self.red], 2), method)(k=0.1, ldc=self.ldc[:2], **PV)

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    @pytest.mark.parametrize('ks', [[0.1, 0.11], [0.2, 0.1], [0.05, 0.1]])
    @pytest.mark.parametrize('b', [0.0, 0.9])
    def test_passband_dependent_radius_ratios(self, method, ks, b):
        """The brightness behind the planet must be averaged over the planet's own disk in each passband."""
        pars = dict(PV, i=arccos(b / PV['a']))
        flux = getattr(self._model([self.blue, self.red], 2), method)(k=array(ks), ldc=self.ldc, **pars).reshape((2, -1))
        for ipb, band in enumerate((self.blue, self.red)):
            single = getattr(self._model([band], 1), method)(k=ks[ipb], ldc=self.ldc[2 * ipb:2 * ipb + 2], **pars)
            assert abs(flux[ipb] - single).max() < 1e-12

    @pytest.mark.parametrize('ks', [[0.05, 0.2], [0.2, 0.05]])
    def test_planet_that_transits_in_only_one_passband(self, ks):
        pars = dict(PV, i=arccos(1.1 / PV['a']))
        flux = self._model([self.blue, self.red], 2).evaluate(k=array(ks), ldc=self.ldc, **pars).reshape((2, -1))
        for k, f in zip(ks, flux):
            assert (f == 1.0).all() if k == 0.05 else (isfinite(f).all() and f.min() < 0.9999)

    @pytest.mark.parametrize('method', ['evaluate', 'evaluate_brute'])
    def test_wrong_number_of_radius_ratios_raises(self, method):
        with pytest.raises(ValueError, match='radius ratio'):
            getattr(self._model([self.blue, self.red], 2), method)(k=array([0.1, 0.1, 0.1]), ldc=self.ldc, **PV)

    def test_visualize_uses_the_coefficients_of_the_passband(self):
        """A single pair of coefficients is used for whichever passband is drawn."""
        pytest.importorskip('pyrr')
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.pyplot import close
        tm = self._model([self.blue, self.red], 2)
        args = dict(k=0.1, p=2.0, rho=0.5, b=0.0, e=0.0, w=0.0, alpha=0.4, rperiod=0.5, tpole=8000.0, istar=0.3,
                    beta=0.25, passband=1)

        def image(ldc):
            ax = tm.visualize(ldc=ldc, **args)
            values = ax.collections[0].get_array()
            close(ax.figure)
            return array(values)

        flat = image(self.ldc)
        assert (flat == image([self.ldc[:2], self.ldc[2:]])).all()
        assert (flat == image(self.ldc[2:])).all()
        assert (flat != image(self.ldc[:2])).any()


@pytest.mark.parametrize('b', [1.05, 1.11, 1.5])
def test_luminosity_table_of_a_planet_that_misses_the_star(b):
    """The table has no valid values, which the loops that fill its ends must not search for past the array.

    The function is run without compiling it, because a compiled function does not check the array bounds.
    """
    tm = GravityDarkenedModel(filters=BoxcarFilter('blue', 400, 500), model='blackbody', tmin=6000, tmax=9000)
    mstar, ostar, gpole, f, feff = map_osm(tm.rstar, PV['rho'], PV['rperiod'], 0.0)
    c = solve2d(0.0, PV['p'], PV['a'], arccos(b / PV['a']), 0.0, 0.0)
    times, table = calculate_luminosity_interpolation_table.py_func(
        tm.tres, array([0.1]), tm._xp, tm._yp, 0.0, 1.0, c, mstar, tm.rstar, ostar, PV['tpole'], gpole, f, 0.0, 1.0,
        PV['beta'], array([[0.2, 0.1]]), tm._flux_table, tm._teff0, tm._dteff, True)
    assert isfinite(times).all() and (times[:, 1:] > times[:, :-1]).all()
    assert (table == 0.0).all()
