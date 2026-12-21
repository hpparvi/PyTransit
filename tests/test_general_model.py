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

import pytest
from numpy import pi, linspace, isfinite, isinf, array, abs, tile, nan, full, ones

from pytransit import GeneralModel, RoadRunnerModel
from pytransit.models.numba.general_nb import init_arrays, general_model_z, general_model_vz
from pytransit.orbits.orbits_py import z_newton_s


class TestGeneralModel:
    """Basic behaviour of the Giménez (A&A 450, 1231, 2006) general limb darkening model.

    The projected star-planet distance comes from MeepMeep's expansion of the orbit around the
    transit centre, which the kernels evaluate only inside a window around the transit.
    """
    k, t0, p, a, i = 0.1, 0.0, 2.0, 6.0, 0.5 * pi
    ldc = [0.4, 0.3]
    times = linspace(-0.15, 0.15, 200)

    def _model(self, **kwargs):
        tm = GeneralModel(**kwargs)
        tm.set_data(self.times)
        return tm

    def test_evaluate_returns_finite_flux(self):
        flux = self._model().evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)
        assert flux.shape == self.times.shape
        assert isfinite(flux).all()

    def test_evaluate_ps_returns_finite_flux(self):
        flux = self._model().evaluate_ps(self.k, array(self.ldc), self.t0, self.p, self.a, self.i)
        assert flux.shape == self.times.shape
        assert isfinite(flux).all()

    def test_out_of_transit_flux_is_unity(self):
        flux = self._model().evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)
        assert abs(flux[0] - 1.0) < 1e-8
        assert abs(flux[-1] - 1.0) < 1e-8

    def test_transit_depth_is_close_to_the_radius_ratio_squared(self):
        flux = self._model().evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)
        depth = 1.0 - flux.min()
        assert 0.5 * self.k ** 2 < depth < 2.0 * self.k ** 2

    def test_matches_roadrunner_with_the_general_limb_darkening_law(self):
        """Both implement I(mu) = 1 - sum u_n (1 - mu^n), so they must agree."""
        flux = self._model(npol=100).evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)

        rr = RoadRunnerModel('general')
        rr.set_data(self.times)
        reference = rr.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)

        assert abs(flux - reference).max() < 1e-5

    def test_evaluate_pv_evaluates_a_parameter_population(self):
        tm = self._model()
        pvp = tile([self.k, self.t0, self.p, self.a, self.i, 0.0, 0.0], (3, 1))
        pvp[:, 0] = [0.09, 0.10, 0.11]
        flux = tm.evaluate_pv(pvp, tile(self.ldc, (3, 1)))
        assert flux.shape == (3, self.times.size)
        assert isfinite(flux).all()
        depths = 1.0 - flux.min(1)
        assert depths[0] < depths[1] < depths[2]

    def test_eccentric_orbit_evaluates(self):
        flux = self._model().evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i,
                                      e=0.3, w=0.4 * pi)
        assert isfinite(flux).all()
        assert flux.min() < 1.0

    def test_supersampling_evaluates(self):
        tm = GeneralModel()
        tm.set_data(self.times, nsamples=10, exptimes=0.01)
        flux = tm.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)
        assert isfinite(flux).all()
        assert flux.min() < 1.0

    # Whole orbit
    # -----------
    # The model must give unit flux everywhere outside the transit, also where the planet is
    # behind the star: at secondary eclipse and on the rest of the far side of the orbit.

    orbit_times = linspace(-3.0, 3.0, 3001)   # Three orbits, with eclipses at -3, -1, 1 and 3

    @pytest.mark.parametrize("e, w", [(0.0, 0.0), (0.3, 0.4 * pi), (0.3, 1.4 * pi)])
    def test_whole_orbit_matches_roadrunner(self, e, w):
        tm = GeneralModel(npol=100)
        tm.set_data(self.orbit_times)
        flux = tm.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i, e, w)

        rr = RoadRunnerModel('general')
        rr.set_data(self.orbit_times)
        reference = rr.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i, e, w)

        assert isfinite(flux).all()
        assert (flux[reference == 1.0] == 1.0).all()
        assert (reference < 1.0).sum() > 100
        assert abs(flux - reference).max() < 1e-5

    @pytest.mark.parametrize("mode", [0, 1])
    def test_whole_orbit_population_matches_scalar(self, mode):
        tm = GeneralModel(mode=mode)
        tm.set_data(self.orbit_times)
        scalar = tm.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i, 0.2, 1.0)
        population = tm.evaluate(full((2, 1), self.k), tile(self.ldc, (2, 1)), full(2, self.t0), full(2, self.p),
                                 full(2, self.a), full(2, self.i), full(2, 0.2), full(2, 1.0))
        assert isfinite(population).all()
        assert abs(population - scalar).max() < 1e-13
        assert (scalar[abs((self.orbit_times + 1.0) % 2.0 - 1.0) > 0.5] == 1.0).all()

    def test_matches_an_exact_orbit(self):
        """The orbit expansion agrees with a Newton-solved eccentric orbit through the transit."""
        e, w = 0.4, 0.3 * pi
        anm, avl, ajd, aje = init_arrays(50, 2)
        pv = array([self.t0, self.p, self.a, self.i, e, w])
        exact = array([general_model_z(z_newton_s(t, pv), self.k, array(self.ldc), 50, 2, 1, anm, avl, ajd, aje)[0]
                       for t in self.times])
        flux = self._model().evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i, e, w)
        assert exact.min() < 1.0
        assert abs(flux - exact).max() < 5e-6

    def test_long_exposures_are_not_clipped(self):
        """A supersampled exposure equals the mean of the model at its sample times."""
        nsamples, exptime = 10, 0.2
        times = linspace(-0.4, 0.4, 81)
        offsets = exptime * ((array(range(nsamples)) + 0.5) / nsamples - 0.5)

        tm = GeneralModel()
        tm.set_data(times, nsamples=nsamples, exptimes=exptime)
        supersampled = tm.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i)

        tm = GeneralModel()
        tm.set_data((times[:, None] + offsets).ravel())
        reference = tm.evaluate(self.k, self.ldc, self.t0, self.p, self.a, self.i).reshape(times.size, nsamples).mean(1)
        assert abs(supersampled - reference).max() < 1e-12

    @pytest.mark.parametrize("name", ["k", "t0", "p", "a", "i", "e", "w"])
    def test_nan_parameter_gives_infinite_flux(self, name):
        pv = dict(k=self.k, t0=self.t0, p=self.p, a=self.a, i=self.i, e=0.1, w=0.5)
        pv[name] = nan
        tm = self._model()
        flux = tm.evaluate(pv['k'], self.ldc, pv['t0'], pv['p'], pv['a'], pv['i'], pv['e'], pv['w'])
        assert isinf(flux).all()

        flux = tm.evaluate(full((2, 1), pv['k']), tile(self.ldc, (2, 1)), full(2, pv['t0']), full(2, pv['p']),
                           full(2, pv['a']), full(2, pv['i']), full(2, pv['e']), full(2, pv['w']))
        assert isinf(flux).all()

    def test_negative_distance_is_unocculted(self):
        """The distance functions take a negative distance as an unocculted source, like the other models."""
        anm, avl, ajd, aje = init_arrays(50, 2)
        u = array(self.ldc)
        zs = array([-5.0, -0.5, -0.0001, 0.5, 5.0])
        flux = general_model_vz(zs, self.k, u, 50, 2, 1, anm, avl, ajd, aje)[0]
        assert (flux[[0, 1, 2, 4]] == 1.0).all()
        assert flux[3] < 1.0
        for z, f in zip(zs, flux):
            assert general_model_z(z, self.k, u, 50, 2, 1, anm, avl, ajd, aje)[0] == pytest.approx(f, abs=1e-12)

