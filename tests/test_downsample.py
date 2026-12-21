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

"""The binning routines are tested against a straightforward NumPy reference implementation."""

import pytest
from numpy import linspace, arange, array, isnan, isfinite, ceil, floor, nan, full, sqrt, column_stack, ones
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal

from pytransit.lpf.tesslpf import downsample_time
from pytransit.utils.downsample import downsample_time_1d, downsample_time_2d


def _reference(time, vals, inttime, tmin, tmax):
    nbins = max(1, int(ceil((tmax - tmin) / inttime)))
    bt, bv, be = full(nbins, nan), full(nbins, nan), full(nbins, nan)
    m = (time >= tmin) & (time <= tmax)
    bids = (floor((time[m] - tmin) / inttime)).astype(int).clip(max=nbins - 1)
    for i in range(nbins):
        t, v = time[m][bids == i], vals[m][bids == i]
        if t.size:
            bt[i], bv[i] = t.mean(), v.mean()
        if t.size > 2:
            be[i] = v.std() / sqrt(t.size)
    return bt, bv, be


@pytest.mark.parametrize("npt, inttime", [(101, 0.1), (1001, 0.01), (11, 0.1), (31, 1/30), (7, 1.0)])
def test_time_range_multiple_of_bin_width(npt, inttime):
    # A time range that is an exact multiple of the bin width made the old loop run one bin past the
    # end of its output arrays. Every point must land in one of the ceil(range / inttime) bins.
    time = linspace(0.0, 1.0 if inttime < 1 else 6.0, npt)
    bt, bv, be = downsample_time_1d(time, time, inttime)
    assert bt.size == max(1, int(ceil((time[-1] - time[0]) / inttime)))
    assert_allclose(bv, bt)
    assert_allclose(bt, _reference(time, time, inttime, time[0], time[-1])[0])


def test_matches_reference_for_random_data():
    rng = default_rng(0)
    for _ in range(20):
        time = rng.uniform(0.0, 10.0, 500)
        vals = 1.0 + 1e-3 * rng.normal(size=time.size)
        inttime = rng.uniform(0.05, 2.0)
        for res, ref in zip(downsample_time_1d(time, vals, inttime), _reference(time, vals, inttime, time.min(), time.max())):
            assert_allclose(res, ref, rtol=1e-10)


def test_points_outside_the_time_range_are_ignored():
    time = arange(0.0, 10.0, 0.1)
    vals = time.copy()
    bt, bv, be = downsample_time_1d(time, vals, 1.0, tmin=2.0, tmax=5.0)
    assert bt.size == 3
    assert bt.min() >= 2.0 and bt.max() <= 5.0
    assert_allclose(bt, _reference(time, vals, 1.0, 2.0, 5.0)[0])


def test_time_range_wider_than_the_data():
    time = linspace(2.0, 3.0, 50)
    bt, bv, be = downsample_time_1d(time, ones(50), 1.0, tmin=0.0, tmax=5.0)
    assert bt.size == 5
    assert isnan(bt[[0, 1, 4]]).all()
    assert isfinite(bt[2:4]).all()


def test_empty_bins_are_nan():
    time = array([0.1, 0.2, 0.3, 2.1, 2.2, 2.3])
    bt, bv, be = downsample_time_1d(time, ones(6), 1.0)
    assert isnan(bt[1]) and isnan(bv[1]) and isnan(be[1])
    assert_allclose(bv[[0, 2]], 1.0)


def test_error_needs_three_points():
    time = array([0.1, 0.2, 1.1, 1.2, 1.3])
    vals = array([1.0, 2.0, 1.0, 2.0, 3.0])
    bt, bv, be = downsample_time_1d(time, vals, 1.0, tmin=0.0, tmax=2.0)
    assert isnan(be[0])
    assert_allclose(be[1], vals[2:].std() / sqrt(3))


def test_small_scatter_around_a_large_mean():
    # The error is computed around the bin mean, so a tiny relative scatter does not cancel out.
    rng = default_rng(1)
    time = linspace(0.0, 1.0, 1000)
    vals = 1e6 + 1e-6 * rng.normal(size=time.size)
    be = downsample_time_1d(time, vals, 1.1)[2]
    assert_allclose(be[0], vals.std() / sqrt(vals.size), rtol=1e-6)


def test_unsorted_data():
    rng = default_rng(2)
    time = rng.uniform(0.0, 5.0, 200)
    vals = rng.normal(size=200)
    sids = time.argsort()
    for res, ref in zip(downsample_time_1d(time, vals, 0.5, is_sorted=False),
                        downsample_time_1d(time[sids], vals[sids], 0.5)):
        assert_allclose(res, ref)


def test_2d_matches_1d_per_column():
    rng = default_rng(3)
    time = rng.uniform(0.0, 5.0, 300)
    vals = column_stack([rng.normal(size=300), rng.normal(size=300) + 10])
    bt, bv, be = downsample_time_2d(time, vals, 0.3)
    assert bv.shape == be.shape == (bt.size, 2)
    for j in range(2):
        bt1, bv1, be1 = downsample_time_1d(time, vals[:, j], 0.3)
        assert_allclose(bt, bt1)
        assert_allclose(bv[:, j], bv1)
        assert_allclose(be[:, j], be1)


def test_2d_accepts_1d_values():
    time = linspace(0.0, 1.0, 101)
    bt, bv, be = downsample_time_2d(time, time, 0.1)
    assert bv.shape == (10, 1)
    assert_allclose(bv[:, 0], downsample_time_1d(time, time, 0.1)[1])


def test_single_point():
    bt, bv, be = downsample_time_1d(array([1.0]), array([2.0]), 0.1)
    assert_array_equal(bt, [1.0])
    assert_array_equal(bv, [2.0])
    assert isnan(be[0])


@pytest.mark.parametrize("kwargs", [dict(inttime=0.0), dict(inttime=-1.0), dict(tmin=2.0, tmax=1.0)])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        downsample_time_1d(linspace(0, 1, 10), ones(10), **kwargs)


def test_mismatched_lengths():
    with pytest.raises(ValueError):
        downsample_time_1d(linspace(0, 1, 10), ones(9), 0.1)
    with pytest.raises(ValueError):
        downsample_time_2d(linspace(0, 1, 10), ones((9, 2)), 0.1)


def test_tesslpf_downsample_time_drops_sparse_bins():
    time = array([0.1, 0.2, 0.3, 1.1, 2.1, 2.2, 2.3])
    bt, bv, be = downsample_time(time, ones(7), 1.0)
    assert bt.size == 2
    assert isfinite(be).all()
