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
"""Every Numba model must take the transit centres in the same way, also with one for each epoch."""
import pytest
from numba import config
from numpy import arange, array, array_equal, concatenate, full, linspace, pi, tile, zeros

from pytransit import (ChromosphereModel, EclipseModel, GeneralModel, QPower2Model, QuadraticModel, RoadRunnerModel,
                       UniformModel)

P, A, INC, E, W = 3.0, 8.0, 0.49 * pi, 0.1, 0.4
LDC = array([[0.4, 0.3], [0.2, 0.1]])        # Limb darkening coefficients for the two passbands
KS = array([0.1, 0.09])
EPIDS, PBIDS = array([0, 2, 1, 2]), array([0, 1, 1, 0])
NSAMPLES, EXPTIMES = array([1, 3, 1, 2]), array([0.0, 0.02, 0.0, 0.01])
T0S = array([0.0, 3.007, 5.993])
NLC, NPT = EPIDS.size, 80
threads = min(2, config.NUMBA_NUM_THREADS)


def with_ldc(model, k, ldc, *orbit):
    return model.evaluate(k, ldc, *orbit)


def without_ldc(model, k, ldc, *orbit):
    return model.evaluate(k, *orbit)


def eclipse(model, k, ldc, *orbit):
    return model.evaluate(k, *orbit, rstar=1.1)


# How the model is created, how it is evaluated, and the time of the event relative to the transit centre
MODELS = {'quadratic': (lambda: QuadraticModel(interpolate=False), with_ldc, 0.0),
          'quadratic interpolated': (lambda: QuadraticModel(interpolate=True, klims=(0.05, 0.2)), with_ldc, 0.0),
          'quadratic parallel': (lambda: QuadraticModel(interpolate=False, nthreads=threads), with_ldc, 0.0),
          'uniform': (UniformModel, without_ldc, 0.0),
          'uniform eclipse': (lambda: UniformModel(eclipse=True), without_ldc, 1.67),
          'eclipse': (EclipseModel, eclipse, 1.67),
          'qpower2': (QPower2Model, with_ldc, 0.0),
          'chromosphere': (ChromosphereModel, without_ldc, 0.0),
          'chromosphere parallel': (lambda: ChromosphereModel(nthreads=threads), without_ldc, 0.0),
          'general': (GeneralModel, with_ldc, 0.0),
          'roadrunner': (lambda: RoadRunnerModel('quadratic'), with_ldc, 0.0)}
WITH_LDC = [name for name in MODELS if MODELS[name][1] is with_ldc]


@pytest.fixture(scope='module', params=MODELS)
def name(request):
    return request.param


@pytest.fixture(scope='module')
def cache():
    return {}


def times(name, ilc, npt=NPT):
    return MODELS[name][2] + P * EPIDS[ilc] + linspace(-0.12, 0.12, npt)


@pytest.fixture()
def model(name, cache):
    if name not in cache:
        cache[name] = MODELS[name][0]()
    cache[name].set_data(concatenate([times(name, i) for i in range(NLC)]), lcids=arange(NLC).repeat(NPT), pbids=PBIDS,
                         nsamples=NSAMPLES, exptimes=EXPTIMES, epids=EPIDS)
    return cache[name]


def reference(name, cache, t0s, ks=KS, npt=NPT):
    """The light curves evaluated one at a time with a model that has only one epoch."""
    key = f'{name} single'
    if key not in cache:
        cache[key] = MODELS[name][0]()
    tm, fluxes = cache[key], []
    for i in range(NLC):
        tm.set_data(times(name, i, npt), nsamples=NSAMPLES[i:i + 1], exptimes=EXPTIMES[i:i + 1])
        fluxes.append(MODELS[name][1](tm, ks[PBIDS[i]], LDC[PBIDS[i]], t0s[EPIDS[i]], P, A, INC, E, W))
    return concatenate(fluxes)


def orbit(npv):
    return [full(npv, x) for x in (P, A, INC, E, W)]


def test_one_centre_per_epoch(name, model, cache):
    expected = reference(name, cache, T0S)
    assert expected.min() < 0.995 or 'chromosphere' in name
    assert abs(expected - reference(name, cache, zeros(3))).max() > 1e-3
    call = MODELS[name][1]
    for t0 in (T0S, list(T0S), T0S[None]):
        flux = call(model, KS, LDC.ravel(), t0, P, A, INC, E, W)
        assert flux.shape == expected.shape
        assert abs(flux - expected).max() < 1e-12


def test_one_centre_per_parameter_vector_and_epoch(name, model, cache):
    t0s = T0S + array([0.0, 0.002, -0.003])[:, None]
    ks = KS * array([1.0, 1.1, 0.9])[:, None]
    flux = MODELS[name][1](model, ks, tile(LDC.ravel(), (3, 1)), t0s, *orbit(3))
    for f, t0, k in zip(flux, t0s, ks):
        assert abs(f - reference(name, cache, t0, k)).max() < 1e-12


def test_centres_shared_by_the_epochs(name, model, cache):
    call, ldc = MODELS[name][1], tile(LDC.ravel(), (2, 1))
    shared = reference(name, cache, full(3, 0.001))
    for t0 in (0.001, array(0.001), array([0.001])):
        assert abs(call(model, KS, LDC.ravel(), t0, P, A, INC, E, W) - shared).max() < 1e-12
    for t0 in (0.001, array([0.001, 0.001])):
        flux = call(model, tile(KS, (2, 1)), ldc, t0, *orbit(2))
        assert flux.shape == (2, shared.size) and abs(flux - shared).max() < 1e-12
    flux = call(model, tile(KS, (2, 1)), ldc, array([0.001, 0.004]), *orbit(2))
    assert abs(flux[1] - reference(name, cache, full(3, 0.004))).max() < 1e-12


def test_scalar_parameters_of_a_population_are_broadcast(name, model):
    call, ldc = MODELS[name][1], tile(LDC.ravel(), (2, 1))
    expected = call(model, full((2, 1), 0.1), ldc, tile(T0S, (2, 1)), *orbit(2))
    assert array_equal(call(model, 0.1, ldc, tile(T0S, (2, 1)), full(2, P), A, INC, E, W), expected)


def test_epids_set_directly(name, model, cache):
    """The TTV log posterior functions set the epoch indices after setting the data."""
    model.epids = array([0, 0, 0, 1])
    flux = MODELS[name][1](model, KS, LDC.ravel(), T0S[[0, 2]], P, A, INC, E, W)
    model.epids = EPIDS
    expected = reference(name, cache, T0S)
    third = slice(3 * NPT, None)
    assert abs(flux[third] - expected[third]).max() < 1e-12


@pytest.mark.parametrize('t0', [[0.0, 3.0], [0.0, 3.0, 6.0, 9.0]])
def test_wrong_number_of_centres_raises(name, model, t0):
    call = MODELS[name][1]
    with pytest.raises(ValueError, match='epids'):
        call(model, KS, LDC.ravel(), t0, P, A, INC, E, W)
    with pytest.raises(ValueError, match='epids'):
        call(model, tile(KS, (3, 1)), tile(LDC.ravel(), (3, 1)), tile(t0, (3, 1)), *orbit(3))


@pytest.mark.parametrize('name', ['quadratic parallel', 'chromosphere parallel'], scope='module')
def test_long_light_curves(name, model, cache):
    """These two models divide a long light curve between the threads."""
    npt = 4000
    model.set_data(concatenate([times(name, i, npt) for i in range(NLC)]), lcids=arange(NLC).repeat(npt), pbids=PBIDS,
                   nsamples=NSAMPLES, exptimes=EXPTIMES, epids=EPIDS)
    flux = MODELS[name][1](model, KS, LDC.ravel(), T0S, P, A, INC, E, W)
    assert abs(flux - reference(name, cache, T0S, npt=npt)).max() < 1e-12


@pytest.mark.parametrize('name', WITH_LDC, scope='module')
def test_limb_darkening_shared_by_a_population_raises(name, model):
    """The kernels index the coefficients by the parameter vector, so there must be a set for each of them."""
    for ldc in (LDC.ravel(), LDC.reshape((1, -1))):
        with pytest.raises(ValueError):
            model.evaluate(full((3, 1), 0.1), ldc, 0.0, *orbit(3))


@pytest.mark.parametrize('name', WITH_LDC, scope='module')
def test_limb_darkening_shapes(name, model):
    expected = model.evaluate(KS, LDC.ravel(), T0S, P, A, INC, E, W)
    for ldc in (list(LDC.ravel()), LDC, LDC.tolist()):
        assert array_equal(model.evaluate(KS, ldc, T0S, P, A, INC, E, W), expected)
    population = model.evaluate(tile(KS, (2, 1)), tile(LDC, (2, 1, 1)), tile(T0S, (2, 1)), *orbit(2))
    assert abs(population - expected).max() < 1e-12


@pytest.mark.parametrize('epids', [[0, 1], [0, 1, 2, 3, 4], [0, -1, 0, 0]])
def test_invalid_epids_raise(epids):
    with pytest.raises(ValueError, match='poch ind'):
        UniformModel().set_data(linspace(0.0, 1.0, 8), lcids=arange(4).repeat(2), pbids=zeros(4, int), epids=epids)
