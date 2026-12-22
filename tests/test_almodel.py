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

from numpy import (pi, sin, cos, sqrt, arccos, arctan2, array, clip, hypot, linspace, maximum, minimum, where, zeros, abs,
                   ones_like, nan, inf, isnan, isfinite, tile, full)
from numpy.random import default_rng
from scipy.special import roots_legendre

from meepmeep.backends.numba.point2d import solve2d, pos_c

from pytransit import AsymmetricLimbModel, QuadraticModel, RoadRunnerModel
from pytransit.models.roadrunner.almodel_full import (gauss_rule, harmonic_rule, half_ring_disk, half_ring_limb,
                                                      half_ring_table)
from pytransit.models.roadrunner.common import cubic_coefficients, profile_grid

# Limb darkening laws as (name, coefficients, intensity, disk integral).
LAWS = {'uniform': ([], lambda m: ones_like(m), pi),
        'quadratic': ([0.4, 0.3], lambda m: 1 - 0.4 * (1 - m) - 0.3 * (1 - m) ** 2, pi * (1 - 0.4 / 3 - 0.3 / 6)),
        'power-2': ([0.7, 0.6], lambda m: 1 - 0.7 * (1 - m ** 0.6), pi * (1 - 0.7 * 0.6 / 2.6))}
PHIS = (0.0, 0.25 * pi, 0.5 * pi, -2.5)
NODES, WEIGHTS = roots_legendre(60)


def arc_overlap(c1, h1, c2, h2):
    """Length of the intersection of two arcs on a circle, given their centres and half-widths."""
    d = abs((c1 - c2 + pi) % (2 * pi) - pi)
    near = maximum(0.0, minimum(h1, d + h2) - maximum(-h1, d - h2))
    far = maximum(0.0, minimum(h1, d + h2 - 2 * pi) - maximum(-h1, d - h2 - 2 * pi))
    return near + far


def half_disk(x, y, k, phi, intensity):
    """Flux behind the half-disk facing `phi`, integrated over stellar radius.

    Independent of the model: works in star-centred coordinates, where the half-disk covers at every stellar
    radius the intersection of two arcs, one set by the planet's edge and one by the dividing line.
    """
    z, pa = hypot(x, y), arctan2(y, x)
    lo, hi = max(0.0, z - k), min(1.0, z + k)
    if lo >= 1.0:
        return 0.0
    dn = x * cos(phi) + y * sin(phi)
    ends = [hypot(x - s * k * sin(phi), y + s * k * cos(phi)) for s in (-1, 1)]
    edges = sorted({min(max(b, lo), hi) for b in [lo, hi, abs(z - k), abs(dn), z] + ends})
    phase = 0.25 * pi * (NODES + 1)
    total = 0.0
    for b0, b1 in zip(edges[:-1], edges[1:]):
        r = b0 + (b1 - b0) * sin(phase) ** 2
        jac = 0.5 * pi * WEIGHTS * (b1 - b0) * sin(phase) * cos(phase)
        edge = where(r <= k - z, pi, arccos(clip((r * r + z * z - k * k) / maximum(2 * r * z, 1e-300), -1, 1)))
        line = arccos(clip(dn / maximum(r, 1e-300), -1, 1))
        total += (jac * r * intensity(sqrt(maximum((1 - r) * (1 + r), 0.0))) * arc_overlap(pa, edge, phi, line)).sum()
    return total


def reference_flux(x, y, k1, k2, phi, law):
    _, intensity, istar = LAWS[law]
    return 1.0 - (half_disk(x, y, k1, phi, intensity) + half_disk(x, y, k2, phi + pi, intensity)) / istar


class TestReference:
    def test_symmetric_planet_matches_quadratic_model(self):
        times = linspace(-0.08, 0.08, 101)
        tm = QuadraticModel()
        tm.set_data(times)
        for b in (0.0, 0.5, 0.95):
            pars = 0.0, 3.0, 8.0, arccos(b / 8.0)
            xyc = solve2d(0.0, *pars[1:], 0.0, 0.0)
            ref = array([reference_flux(*pos_c(t, xyc), 0.1, 0.1, 0.7, 'quadratic') for t in times])
            assert abs(tm.evaluate(0.1, [0.4, 0.3], *pars) - ref).max() < 1e-8


class TestHalfRingKernels:
    """The flux behind a half-ring against the difference of two reference half-disks."""
    mu, pt0, pdt = profile_grid()

    def ring_error(self, x, y, ka, kb, phi, law, kernel, nrad=3, nang=6):
        """Error of a kernel in units of the stellar flux."""
        _, intensity, istar = LAWS[law]
        profile = self.pt0, self.pdt, cubic_coefficients(intensity(self.mu))
        if kernel == 'disk':
            coef = half_ring_table(ka, kb, 16, gauss_rule(nrad), harmonic_rule(16), *profile)
            ring = half_ring_disk(x, y, cos(phi), sin(phi), kb, coef)
        else:
            ring = half_ring_limb(x, y, ka, kb, cos(phi), sin(phi), gauss_rule(nrad), gauss_rule(nang), *profile)
        return abs(ring - half_disk(x, y, kb, phi, intensity) + half_disk(x, y, ka, phi, intensity)) / istar

    @staticmethod
    def positions(zmin, zmax, n=25):
        """Positions between two separations, on both sides of the star, along chords and radially."""
        z = linspace(zmin, zmax, n)
        return [(s * zi * cos(t), -zi * sin(t)) for s in (-1, 1) for t in (0.0, 0.4, 1.3) for zi in z]

    @pytest.mark.parametrize('law', LAWS)
    @pytest.mark.parametrize('ka, kb', [(0.0949, 0.1), (0.09, 0.1), (0.04, 0.05)])
    def test_disk(self, law, ka, kb):
        for phi in PHIS:
            for x, y in self.positions(0.0, 1.0 - kb - 1e-9):
                assert self.ring_error(x, y, ka, kb, phi, law, 'disk') < 5e-7

    @pytest.mark.parametrize('law', LAWS)
    @pytest.mark.parametrize('ka, kb', [(0.0949, 0.1), (0.09, 0.1), (0.04, 0.05)])
    def test_limb(self, law, ka, kb):
        for phi in PHIS:
            for x, y in self.positions(1.0 - kb, 1.0 + kb, 41):
                assert self.ring_error(x, y, ka, kb, phi, law, 'limb') < 1e-6

    @pytest.mark.parametrize('law', LAWS)
    def test_continuous_where_the_table_ends(self, law):
        _, intensity, istar = LAWS[law]
        profile = self.pt0, self.pdt, cubic_coefficients(intensity(self.mu))
        coef = half_ring_table(0.09, 0.1, 16, gauss_rule(3), harmonic_rule(16), *profile)
        for phi in PHIS:
            for x, y in self.positions(0.9 - 1e-9, 0.9 - 1e-9, 1):
                disk = half_ring_disk(x, y, cos(phi), sin(phi), 0.1, coef)
                limb = half_ring_limb(x, y, 0.09, 0.1, cos(phi), sin(phi), gauss_rule(3), gauss_rule(6), *profile)
                assert abs(disk - limb) / istar < 3e-7

    @pytest.mark.parametrize('z', [0.0, 1e-9, 1e-5, 1e-3])
    def test_disk_centre(self, z):
        for phi in PHIS:
            assert self.ring_error(z, 0.0, 0.09, 0.1, phi, 'power-2', 'disk') < 2e-7

    def test_planet_covering_the_star_centre(self):
        for phi in PHIS:
            for x, y in self.positions(0.0, 0.3 - 1e-9):
                assert self.ring_error(x, y, 0.69, 0.7, phi, 'quadratic', 'disk') < 2e-6
            for x, y in self.positions(0.3, 1.7, 61):
                assert self.ring_error(x, y, 0.69, 0.7, phi, 'quadratic', 'limb', 6, 16) < 5e-6

    def test_no_overlap(self):
        assert half_ring_limb(1.1, 0.0, 0.09, 0.1, 1.0, 0.0, gauss_rule(3), gauss_rule(6), self.pt0, self.pdt,
                              cubic_coefficients(ones_like(self.mu))) == 0.0

    def test_empty_ring(self):
        for z in (0.95, 1.0, 1.05):
            assert half_ring_limb(z, 0.0, 0.1, 0.1, 1.0, 0.0, gauss_rule(3), gauss_rule(6), self.pt0, self.pdt,
                                  cubic_coefficients(ones_like(self.mu))) == 0.0


class TestAsymmetricLimbModel:
    times = linspace(-0.08, 0.08, 161)
    ldc = [0.4, 0.3]
    orbit = 0.0, 3.0, 8.0, arccos(0.3 / 8.0)

    def model(self, law='quadratic', times=None, data=None, **kwargs):
        tm = AsymmetricLimbModel(law, **kwargs)
        tm.set_data(self.times if times is None else times, **(data or {}))
        return tm

    @staticmethod
    def reference(times, k1, k2, phi, law, t0, p, a, i, e=0.0, w=0.0):
        xyc = solve2d(0.0, p, a, i, e, w)
        return array([reference_flux(*pos_c(t - t0, xyc), k1, k2, phi, law) for t in times])

    @pytest.mark.parametrize('law', LAWS)
    @pytest.mark.parametrize('b', [0.0, 0.5, 0.95])
    @pytest.mark.parametrize('k1, k2', [(0.1, 0.0949), (0.09, 0.1), (0.05, 0.04)])
    def test_accuracy(self, law, b, k1, k2):
        tm = self.model(law)
        orbit = 0.001, 3.0, 8.0, arccos(b / 8.0)
        for phi in PHIS:
            flux = tm.evaluate(k1, k2, phi, LAWS[law][0] or [0.0], *orbit)
            assert abs(flux - self.reference(self.times, k1, k2, phi, law, *orbit)).max() < 1e-6

    @pytest.mark.parametrize('e, w', [(0.3, 0.4), (0.6, 2.0)])
    def test_eccentric_orbit(self, e, w):
        orbit = 0.0, 3.0, 8.0, arccos(0.3 / 8.0), e, w
        flux = self.model().evaluate(0.1, 0.09, 0.6, self.ldc, *orbit)
        assert flux.min() < 0.995
        assert abs(flux - self.reference(self.times, 0.1, 0.09, 0.6, 'quadratic', *orbit)).max() < 1e-6

    def test_large_limb_difference(self):
        def error(**kwargs):
            flux = self.model(**kwargs).evaluate(0.15, 0.10, 0.4, self.ldc, *self.orbit)
            return abs(flux - self.reference(self.times, 0.15, 0.10, 0.4, 'quadratic', *self.orbit)).max()
        assert error() < 5e-6
        assert error(nrad=6, nang=12) < 1e-6

    def test_planet_covering_the_star_centre(self):
        flux = self.model(ng=100, nq=12).evaluate(0.7, 0.69, 0.4, self.ldc, *self.orbit)
        assert abs(flux - self.reference(self.times, 0.7, 0.69, 0.4, 'quadratic', *self.orbit)).max() < 5e-6

    def test_equal_limbs_match_roadrunner(self):
        rr = RoadRunnerModel('quadratic')
        rr.set_data(self.times)
        for k in (0.02, 0.1, 0.3):
            flux = self.model().evaluate(k, k, 0.3, self.ldc, *self.orbit)
            assert abs(flux - rr.evaluate(k, self.ldc, *self.orbit)).max() < 1e-9

    @pytest.mark.parametrize('dk', [1e-16, 1e-12, 1e-8])
    def test_nearly_equal_limbs(self, dk):
        tm = self.model()
        equal = tm.evaluate(0.1, 0.1, 0.3, self.ldc, *self.orbit)
        for k1, k2 in ((0.1 + dk, 0.1), (0.1, 0.1 + dk)):
            flux = tm.evaluate(k1, k2, 0.3, self.ldc, *self.orbit)
            assert isfinite(flux).all()
            assert abs(flux - equal).max() < dk + 1e-12

    def test_swapping_limbs_reverses_time(self):
        tm = self.model()
        flux = tm.evaluate(0.1, 0.09, 0.0, self.ldc, *self.orbit)
        assert abs(flux - flux[::-1]).max() > 1e-4
        assert abs(flux - tm.evaluate(0.09, 0.1, 0.0, self.ldc, *self.orbit)[::-1]).max() < 1e-12

    def test_swapping_limbs_equals_half_turn(self):
        tm = self.model()
        flux = tm.evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        assert abs(flux - tm.evaluate(0.09, 0.1, 0.3 + pi, self.ldc, *self.orbit)).max() < 1e-12

    def test_k1_is_the_leading_limb(self):
        """A larger leading limb blocks more light during ingress than during egress."""
        flux = self.model(times=[-0.0605, 0.0605]).evaluate(0.1, 0.09, 0.0, self.ldc, *self.orbit)
        assert flux[0] < flux[1] < 1.0

    def test_angle_wrapping(self):
        tm = self.model()
        flux = tm.evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        for turns in (-3, -1, 1, 5):
            assert abs(flux - tm.evaluate(0.1, 0.09, 0.3 + 2 * pi * turns, self.ldc, *self.orbit)).max() < 1e-12

    def test_epoch_folding(self):
        flux = self.model().evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        later = self.model(times=self.times + 21.0).evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        assert abs(flux - later).max() < 1e-9

    def test_supersampling(self):
        exptime, ns = 0.06, 7
        flux = self.model(data=dict(nsamples=[ns], exptimes=[exptime])).evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        offsets = exptime * ((array(range(ns)) + 0.5) / ns - 0.5)
        ref = sum(self.reference(self.times + o, 0.1, 0.09, 0.3, 'quadratic', *self.orbit) for o in offsets) / ns
        assert abs(flux - ref).max() < 1e-6

    def passband_model(self, **kwargs):
        n = self.times.size
        lcids = zeros(2 * n, int)
        lcids[n:] = 1
        return self.model(times=tile(self.times, 2), data=dict(lcids=lcids, pbids=[0, 1]), **kwargs)

    def test_passbands(self):
        """The first passband has the smaller planet and points the larger limb the other way."""
        n = self.times.size
        ldc = array([[0.4, 0.3], [0.2, 0.1]])
        k1, k2 = [0.02, 0.30], [0.03, 0.25]
        flux = self.passband_model().evaluate(k1, k2, 0.3, ldc, *self.orbit)
        single = self.model()
        for ipb in range(2):
            ref = single.evaluate(k1[ipb], k2[ipb], 0.3, ldc[ipb], *self.orbit)
            assert abs(flux[ipb * n:(ipb + 1) * n] - ref).max() < 1e-12

    def test_mixed_scalar_and_passband_radii(self):
        ldc = tile(self.ldc, (2, 1))
        tm = self.passband_model()
        flux = tm.evaluate([0.10, 0.12], 0.09, 0.3, ldc, *self.orbit)
        assert abs(flux - tm.evaluate([0.10, 0.12], [0.09, 0.09], 0.3, ldc, *self.orbit)).max() == 0.0
        flux = tm.evaluate(0.09, [0.10, 0.12], 0.3, ldc, *self.orbit)
        assert abs(flux - tm.evaluate([0.09, 0.09], [0.10, 0.12], 0.3, ldc, *self.orbit)).max() == 0.0

    def test_wrong_number_of_radii(self):
        with pytest.raises(ValueError, match='k2'):
            self.passband_model().evaluate(0.1, [0.1, 0.1, 0.1], 0.0, tile(self.ldc, (2, 1)), *self.orbit)

    def test_wrong_number_of_angles(self):
        with pytest.raises(ValueError, match='phi'):
            self.model().evaluate(0.1, 0.1, [0.0, 0.1], self.ldc, *self.orbit)

    def test_epochs(self):
        n = self.times.size
        lcids = zeros(2 * n, int)
        lcids[n:] = 1
        tm = self.model(times=tile(self.times, 2), data=dict(lcids=lcids, pbids=[0, 0], epids=[0, 1]))
        flux = tm.evaluate(0.1, 0.09, 0.3, self.ldc, array([[0.0, 0.01]]), *self.orbit[1:])
        for ep, t0 in enumerate((0.0, 0.01)):
            ref = self.model().evaluate(0.1, 0.09, 0.3, self.ldc, t0, *self.orbit[1:])
            assert abs(flux[ep * n:(ep + 1) * n] - ref).max() < 1e-12

    def population(self, npv=17):
        rng = default_rng(1)
        return (rng.uniform(0.05, 0.15, (npv, 2)), rng.uniform(0.05, 0.15, (npv, 2)), rng.uniform(-pi, pi, npv),
                rng.uniform(0.1, 0.4, (npv, 2, 2)), rng.normal(0.0, 1e-3, npv), rng.normal(3.0, 1e-3, npv),
                rng.normal(8.0, 0.1, npv), rng.normal(0.49 * pi, 1e-3, npv), rng.uniform(0.0, 0.3, npv),
                rng.uniform(0.0, 2 * pi, npv))

    def test_population_matches_single_evaluations(self):
        pars = self.population()
        tm = self.passband_model()
        fluxes = tm.evaluate(*pars)
        assert fluxes.shape == (17, 2 * self.times.size)
        for ipv, flux in enumerate(fluxes):
            assert abs(flux - tm.evaluate(*[x[ipv] for x in pars])).max() < 1e-12

    def test_scalar_parameters_in_a_population(self):
        npv = 5
        t0, p, a, i = self.orbit
        ps = full(npv, p)
        flux = self.model().evaluate(0.1, 0.09, 0.3, tile(self.ldc, (npv, 1)), full(npv, t0), ps, a, i)
        assert flux.shape == (npv, self.times.size)
        assert abs(flux - self.model().evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)).max() < 1e-12

    def test_parallel_matches_serial(self):
        pars = self.population()
        serial = self.passband_model().evaluate(*pars)
        assert abs(serial - self.passband_model(nthreads=2).evaluate(*pars)).max() < 1e-15

    @pytest.mark.parametrize('bad', [nan, 0.0, -0.1, 1.1])
    @pytest.mark.parametrize('limb', [0, 1])
    def test_bad_radius_ratio(self, bad, limb):
        pars = self.population()
        pars[limb][3, 1] = bad
        flux = self.passband_model().evaluate(*pars)
        assert isnan(flux[3]).all()
        assert isfinite(flux[[i for i in range(17) if i != 3]]).all()

    @pytest.mark.parametrize('ipar', [2, 4, 5, 6, 7, 8, 9])
    def test_nan_parameter(self, ipar):
        pars = self.population()
        pars[ipar][3] = nan
        flux = self.passband_model().evaluate(*pars)
        assert isnan(flux[3]).all()
        assert isfinite(flux[[i for i in range(17) if i != 3]]).all()

    def test_law_without_disk_integral(self):
        from numba import njit

        @njit
        def law(mu, pv):
            return 1.0 - pv[0] * (1.0 - mu) - pv[1] * (1.0 - mu) ** 2

        flux = self.model().evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        assert abs(flux - self.model(law).evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)).max() < 1e-5

    @pytest.mark.parametrize('tiny', [1e-6, 1e-7, 1e-9, 1e-14])
    def test_very_small_radius_ratio(self, tiny):
        """A vanishing limb is valid, and must not take the rest of the population down with it."""
        tm = self.model()
        for k1, k2 in ((0.1, tiny), (tiny, 0.1), (tiny, tiny), (tiny, 2 * tiny)):
            flux = tm.evaluate(k1, k2, 0.4, self.ldc, *self.orbit)
            assert abs(flux - self.reference(self.times, k1, k2, 0.4, 'quadratic', *self.orbit)).max() < 5e-6
        t0, p, a, i = self.orbit
        flux = tm.evaluate(0.1, array([0.09, tiny, 0.09]), 0.4, tile(self.ldc, (3, 1)), full(3, t0), full(3, p),
                           a, i)
        assert isfinite(flux).all()

    def test_infinite_angle(self):
        assert isnan(self.model().evaluate(0.1, 0.09, inf, self.ldc, *self.orbit)).all()

    @pytest.mark.parametrize('ipar', range(6))
    def test_nan_orbit_for_a_single_light_curve(self, ipar):
        orbit = [*self.orbit, 0.0, 0.0]
        orbit[ipar] = nan
        assert isnan(self.model().evaluate(0.1, 0.09, 0.3, self.ldc, *orbit)).all()

    def test_flux_shape(self):
        single = self.model(times=[0.0])
        assert single.evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit).shape == (1,)
        t0, p, a, i = self.orbit
        assert single.evaluate(0.1, 0.09, 0.3, tile(self.ldc, (3, 1)), full(3, t0), full(3, p), a, i).shape == (3, 1)

    def test_parallel_single_light_curve(self):
        flux = self.model().evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        assert abs(flux - self.model(nthreads=2).evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)).max() < 1e-15

    @pytest.mark.parametrize('nthreads', [1, 2])
    def test_mixed_supersampling(self, nthreads):
        """Every light curve uses its own number of samples and exposure time."""
        n, nsamples, exptimes = self.times.size, [1, 7, 4], [0.0, 0.06, 0.02]
        lcids = array([0, 1, 2]).repeat(n)
        tm = self.model(times=tile(self.times, 3), nthreads=nthreads,
                        data=dict(lcids=lcids, pbids=[0, 0, 0], nsamples=nsamples, exptimes=exptimes))
        flux = tm.evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        for ilc in range(3):
            single = self.model(data=dict(nsamples=[nsamples[ilc]], exptimes=[exptimes[ilc]]))
            ref = single.evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
            assert abs(flux[ilc * n:(ilc + 1) * n] - ref).max() < 1e-12

    def test_window_covers_the_larger_limb(self):
        """On a slow orbit the contacts of the two limbs are further apart than the window's margin."""
        times = linspace(-0.4, 0.4, 401)
        orbit = 0.0, 50.0, 40.0, 0.5 * pi
        for k1, k2 in ((0.2, 0.01), (0.01, 0.2)):
            flux = self.model(times=times).evaluate(k1, k2, 0.0, self.ldc, *orbit)
            assert abs(flux - self.reference(times, k1, k2, 0.0, 'quadratic', *orbit)).max() < 1e-5

    def test_ldmodel_instance(self):
        from pytransit.models.ldmodel import LDModel

        class Quadratic(LDModel):
            def __call__(self, mu, x):
                u, v = x[..., 0], x[..., 1]
                m = 1.0 - mu
                return 1.0 - u[..., None] * m - v[..., None] * m ** 2, pi * (1.0 - u / 3.0 - v / 6.0)

            def _integrate(self, x):
                raise NotImplementedError

        flux = self.model().evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)
        assert abs(flux - self.model(Quadratic()).evaluate(0.1, 0.09, 0.3, self.ldc, *self.orbit)).max() < 1e-12
