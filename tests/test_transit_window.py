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

"""The transit window of the uniform and qpower2 models.

The kernels evaluate the model only inside a window around the transit and set the flux to one
outside it, so the window must cover every exposure that reaches into the transit, for the
largest radius ratio of the passbands.
"""

import pytest
from numpy import pi, array, arange, linspace, concatenate, repeat, tile, full, atleast_2d

from pytransit import UniformModel, QPower2Model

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
