#  PyTransit: fast and easy exoplanet transit modelling in Python.
#  Copyright (C) 2010-2020  Hannu Parviainen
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

"""The transit window of the transit models.

The kernels evaluate the model only inside a window around the transit and set the flux to one
outside it, so the window must cover every exposure that reaches into the transit, for the
largest radius ratio of the passbands.
"""

import pytest
from numpy import pi, array, arange, linspace, concatenate, repeat, tile, full, atleast_2d

from pytransit import (UniformModel, QPower2Model, RoadRunnerModel, OblatePlanetModel, AsymmetricLimbModel,
                       TransmissionSpectroscopyModel, GravityDarkenedModel)
from pytransit.contamination.filter import BoxcarFilter

LDC = array([0.6, 0.5])
T0, P, A, I = 0.0, 300.0, 190.0, 0.5 * pi   # A slow orbit: the planet moves about four stellar radii in a day


def _evaluate(tm, k, population: bool):
    """Evaluates either model for one or more passbands, as a scalar parameter set or a population of two."""
    npb = k.size
    if population:
        args = (full(2, T0), full(2, P), full(2, A), full(2, I))
        k = tile(k, (2, 1))
        ldc = tile(LDC, (2, npb))
    else:
        args = (T0, P, A, I)
        ldc = tile(LDC, npb)
    if isinstance(tm, QPower2Model):
        return atleast_2d(tm.evaluate(k, ldc, *args))[0]
    return atleast_2d(tm.evaluate(k, *args))[0]


@pytest.mark.parametrize("model", [UniformModel, QPower2Model])
@pytest.mark.parametrize("population", [False, True])
class TestTransitWindow:

    @pytest.mark.parametrize("exptime", [0.02, 0.1, 0.5])
    def test_long_exposures_are_not_clipped(self, model, population, exptime):
        """A supersampled exposure equals the mean of the model at its sample times."""
        nsamples = 20
        times = linspace(-1.0, 1.0, 201)
        offsets = exptime * ((arange(nsamples) + 0.5) / nsamples - 0.5)
        k = array([0.1])

        tm = model()
        tm.set_data(times, nsamples=nsamples, exptimes=exptime)
        supersampled = _evaluate(tm, k, population)

        tm = model()
        tm.set_data((times[:, None] + offsets).ravel())
        reference = _evaluate(tm, k, population).reshape(times.size, nsamples).mean(1)

        assert reference.min() < 1.0
        assert abs(supersampled - reference).max() < 1e-12

    def test_window_covers_the_largest_radius_ratio(self, model, population):
        """A passband with a larger radius ratio than the first one keeps its ingress and egress."""
        times = linspace(-0.4, 0.4, 801)
        k = array([0.05, 0.3])

        tm = model()
        tm.set_data(concatenate([times, times]), lcids=repeat([0, 1], times.size), pbids=[0, 1])
        second_passband = _evaluate(tm, k, population)[times.size:]

        tm = model()
        tm.set_data(times)
        reference = _evaluate(tm, k[1:], population)

        assert abs(second_passband - reference).max() < 1e-12


def _rrmodel_cl():
    cl = pytest.importorskip('pyopencl')
    from pytransit.models.roadrunner.rrmodel_cl import RoadRunnerModelCL
    try:
        return RoadRunnerModelCL('quadratic')
    except cl.Error as e:
        pytest.skip(f'No OpenCL device available: {e}')


# Model constructors, and the parameters between the radius ratio and the limb darkening coefficients.
ROADRUNNER_MODELS = {'RoadRunnerModel': (lambda: RoadRunnerModel('quadratic'), ()),
                     'RoadRunnerModelCL': (_rrmodel_cl, ()),
                     'OblatePlanetModel': (lambda: OblatePlanetModel('quadratic'), (0.1, 0.3)),
                     'AsymmetricLimbModel': (lambda: AsymmetricLimbModel('quadratic'), (0.04, 0.3))}


class TestLargestRadiusRatioSetsTheWindow:
    """A passband with a larger radius ratio than the first one keeps its ingress and egress."""
    times = linspace(-0.4, 0.4, 801)
    k = array([0.05, 0.3])

    def two_passbands(self, tm):
        tm.set_data(concatenate([self.times, self.times]), lcids=repeat([0, 1], self.times.size), pbids=[0, 1])
        return tm

    @pytest.mark.parametrize("name", ROADRUNNER_MODELS)
    @pytest.mark.parametrize("npv", [1, 2])
    def test_roadrunner_models(self, name, npv):
        create, shape = ROADRUNNER_MODELS[name]
        orbit = (T0, P, A, I) if npv == 1 else (full(2, T0), full(2, P), full(2, A), full(2, I))
        if npv == 2:
            shape = tuple(full(2, x) for x in shape)
        ldc = [0.4, 0.3]

        flux = self.two_passbands(create()).evaluate(tile(self.k, (npv, 1)), *shape, tile(ldc, (npv, 2, 1)), *orbit)
        tm = create()
        tm.set_data(self.times)
        reference = tm.evaluate(self.k[1], *[x if npv == 1 else x[0] for x in shape], ldc, T0, P, A, I)

        assert reference.min() < 0.95
        assert abs(atleast_2d(flux)[-1, self.times.size:] - reference).max() < 1e-6

    def test_gravity_darkened_model(self):
        """The model samples the mean luminosity for the first radius ratio, so the comparison is approximate."""
        def evaluate(filters, k, set_data):
            tm = GravityDarkenedModel(filters=filters, model='blackbody', tmin=5000, tmax=9500)
            set_data(tm)
            return tm.evaluate(k, 0.3, 1e4, 8500.0, 0.0, 0.22, [0.0, 0.0] * len(filters), T0, P, A, I)

        band = BoxcarFilter('blue', 400, 500)
        flux = evaluate([band, band], self.k, self.two_passbands)[self.times.size:]
        reference = evaluate([band], self.k[1], lambda tm: tm.set_data(self.times))
        assert abs(flux - reference).max() < 1e-4

    def test_transmission_spectroscopy_model(self):
        """The model linearises the areas around the mean radius ratio, so no flux is blocked outside its contacts."""
        tm = TransmissionSpectroscopyModel('quadratic')
        tm.set_data(self.times)
        flux = tm.evaluate(array([[0.28, 0.32]]), tile([0.4, 0.3], (1, 2, 1)), T0, P, A, I)
        z = 2 * pi * A / P * abs(self.times)
        blocked = 1.0 - flux.reshape((2, -1))
        assert (blocked[:, z > 1.3001] == 0.0).all()
        assert (blocked[:, z < 1.299] != 0.0).all()
