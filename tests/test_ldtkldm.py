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

"""Tests for the LDTk-based limb darkening model.

The tests replace the LDTk profile creator with a stub, so they need neither LDTk nor its
stellar atmosphere library.
"""
from types import SimpleNamespace

import pytest
from numpy import array, full, linspace, nan, ones, ones_like, pi
from numpy.testing import assert_allclose

from pytransit import OblatePlanetModel, RoadRunnerModel, TSModel
from pytransit.models.ldtkldm import LDTkLDModel
from pytransit.models.numba.ldtkldm import (integrate_profiles_set, integrate_profiles_single,
                                            trilinear_interpolation_set)
from pytransit.models.roadrunner.common import profile_grid


class StubProfiles:
    def __init__(self, values):
        self.values = values
        self._ldps = None

    def resample(self, mu):
        self._ldps = self.values[None, :, None] * ones((1, 1, mu.size))


class StubCreator:
    """Creates flat profiles with the intensity given by `intensity(teff, logg, metal)`."""

    def __init__(self, shape, intensity):
        nt, ng, nz = shape
        self.intensity = intensity
        self.client = SimpleNamespace(teffl=(5000.0, 5000.0 + 100.0 * (nt - 1)), nteff=nt,
                                      loggl=(4.0, 4.0 + 0.5 * (ng - 1)), nlogg=ng,
                                      zl=(0.0, 0.5 * (nz - 1)), nz=nz)

    def create_profiles(self, teff, logg, metal):
        return StubProfiles(self.intensity(teff, logg, metal))


def create_model(shape=(2, 2, 2), intensity=lambda t, g, z: ones_like(t)):
    ldm = LDTkLDModel.__new__(LDTkLDModel)
    ldm.sc = StubCreator(shape, intensity)
    ldm.npb = 1
    ldm.mu = None
    return ldm


@pytest.mark.parametrize('reverse', [False, True], ids=['ascending', 'descending'])
@pytest.mark.parametrize('profile, integral', [(lambda mu: ones_like(mu), pi),
                                               (lambda mu: mu, 2 * pi / 3),
                                               (lambda mu: 1 - 0.4 * (1 - mu) - 0.2 * (1 - mu) ** 2,
                                                pi * (1 - 0.4 / 3 - 0.2 / 6))],
                         ids=['uniform', 'linear', 'quadratic'])
def test_disk_integral(profile, integral, reverse):
    mu = profile_grid()[0]
    if reverse:
        mu = mu[::-1].copy()
    ldp = profile(mu)
    assert_allclose(integrate_profiles_single(mu, ldp[None, :]), integral, rtol=5e-5)
    assert_allclose(integrate_profiles_set(mu, ldp[None, None, :]), integral, rtol=5e-5)


@pytest.mark.parametrize('model', [RoadRunnerModel, TSModel, OblatePlanetModel])
def test_transit_depth(model):
    tm = model(create_model())
    tm.set_data(linspace(-0.15, 0.15, 101))
    shape = (0.0, 0.0) if model is OblatePlanetModel else ()
    flux = tm.evaluate(array([0.1]), *shape, array([[5050.0, 4.25, 0.25]]), 0.0, 3.52, 8.8, 0.5 * pi, 0.0, 0.0).ravel()
    assert_allclose(flux[0], 1.0)
    assert_allclose(flux[50], 0.99, atol=1e-6)


@pytest.mark.parametrize('shape', [(3, 3, 2), (4, 2, 2), (2, 3, 4)])
@pytest.mark.parametrize('x', [(5100.0, 4.0, 0.0), (5000.0, 4.5, 0.0), (5000.0, 4.0, 0.5), (5030.0, 4.4, 0.1)])
def test_profile_parameter_order(shape, x):
    def intensity(teff, logg, metal):
        return 1e-3 * teff + 10.0 * logg + 100.0 * metal

    ldp, _ = create_model(shape, intensity)(profile_grid()[0], array([x]))
    assert_allclose(ldp, intensity(*x))


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('value, expected', [(-1.0, 0.0), (0.0, 0.0), (1.5, 1.5), (2.0, 2.0), (5.0, 2.0)])
def test_interpolation_stays_inside_the_grid(axis, value, expected):
    # The grid is a view of a larger NaN-filled array, so a read outside the grid gives a NaN.
    padded = full((5, 5, 5, 1, 4), nan)
    data = padded[:3, :3, :3]
    nodes = [1, 1, 1, 1, 1]
    nodes[axis] = 3
    data[:] = array([0.0, 1.0, 2.0]).reshape(nodes)
    x = full((3, 1), 0.5)
    x[axis] = value
    ldp = trilinear_interpolation_set(data, *x, 0.0, 1.0, 3, 0.0, 1.0, 3, 0.0, 1.0, 3)
    assert_allclose(ldp, expected)
