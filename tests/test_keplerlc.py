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

"""Tests for the KeplerLC light curve container."""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pytransit.utils.keplerlc import KeplerLC

T0, P, DT, DB = 0.5, 2.0, 0.1, 0.5


def light_curve(norbits=10, cadence=0.01, missing=(), sparse=()):
    """A flat light curve with the given orbits missing and the given orbits left with three points."""
    time = np.arange(T0 - P / 2, T0 + (norbits - 0.5) * P, cadence)
    orbit = np.round((time - T0) / P).astype(int)
    keep = ~np.isin(orbit, missing) & ~np.isin(orbit, sparse)
    extra = np.concatenate([T0 + o * P + np.array([-0.2, 0.0, 0.2]) for o in sparse]) if sparse else []
    time = np.sort(np.concatenate([time[keep], extra]))
    flux = 1.0 + 0.01 * np.sin(time)
    return time, flux, np.zeros(time.size, int)


def test_transits_are_numbered_consecutively():
    lc = KeplerLC(*light_curve(), T0, P, DT, DB)
    assert lc.nt == 10
    assert_array_equal(lc.tids, np.arange(10))
    assert_array_equal(lc.orbit_n, np.arange(10))
    for t, n in zip(lc.time_per_transit, lc.orbit_n):
        assert np.abs(t - (T0 + n * P)).max() < DB / 2


def test_sparse_orbit_is_removed_after_an_orbit_gap():
    # The orbit numbers have a gap at 3. The old code used the position of an orbit in the list of
    # orbits as its number, so it removed orbit 6 instead of the sparse orbit 7.
    lc = KeplerLC(*light_curve(missing=[3], sparse=[7]), T0, P, DT, DB, min_pts=5)
    assert_array_equal(lc.orbit_n, [0, 1, 2, 4, 5, 6, 8, 9])
    assert all(t.size >= 5 for t in lc.time_per_transit)


def test_transit_without_out_of_transit_points_is_removed():
    time, flux, quarter = light_curve(norbits=3)
    centre = T0 + P
    m = (np.abs(time - centre) < DB / 2) & (np.abs(time - centre) > 0.9 * DT / 2)
    time, flux, quarter = time[~m], flux[~m], quarter[~m]
    lc = KeplerLC(time, flux, quarter, T0, P, DT, DB)
    assert_array_equal(lc.orbit_n, [0, 2])
    assert np.isfinite(lc.normalized_flux).all()


def test_non_finite_points_are_ignored():
    time, flux, quarter = light_curve()
    time[5], flux[100] = np.nan, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        lc = KeplerLC(time, flux, quarter, T0, P, DT, DB)
    assert lc.nt == 10
    assert np.isfinite(lc.time).all() and np.isfinite(lc.flux).all()


def test_unsorted_input():
    time, flux, quarter = light_curve()
    quarter[time > 10] = 1
    sids = np.random.default_rng(0).permutation(time.size)
    lc1 = KeplerLC(time, flux, quarter, T0, P, DT, DB, error=0.1 * flux)
    lc2 = KeplerLC(time[sids], flux[sids], quarter[sids], T0, P, DT, DB, error=0.1 * flux[sids])
    for a in ('time', 'flux', 'error', 'qidarr', 'tidarr', 'msk_oot'):
        assert_array_equal(getattr(lc1, a), getattr(lc2, a))
    assert len(lc2.qslices) == 2


def test_normalisation():
    lc = KeplerLC(*light_curve(), T0, P, DT, DB)
    for f, m in zip(lc.normalized_flux_per_transit, (lc.oot_mask[sl] for sl in lc.tslices)):
        assert_allclose(np.median(f[m]), 1.0)


def test_max_ptp_removes_transits_with_outliers():
    time, flux, quarter = light_curve()
    flux[np.argmin(np.abs(time - (T0 + 4 * P)))] += 0.5
    lc = KeplerLC(time, flux, quarter, T0, P, DT, DB, max_ptp=0.1)
    assert_array_equal(lc.orbit_n, [0, 1, 2, 3, 5, 6, 7, 8, 9])


def test_remove_common_orbits():
    lc1 = KeplerLC(*light_curve(), T0, P, DT, DB)
    lc2 = KeplerLC(*light_curve(missing=[0, 1, 2, 5, 6, 7]), T0, P, DT, DB)
    lc1.remove_common_orbits(lc2)
    assert_array_equal(lc1.orbit_n, [0, 1, 2, 5, 6, 7])
    assert_array_equal(lc1.tids, np.arange(6))
    assert all(np.abs(t - (T0 + n * P)).max() < DB / 2 for t, n in zip(lc1.time_per_transit, lc1.orbit_n))
