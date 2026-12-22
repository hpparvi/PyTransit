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
"""A parameter vector that does not describe an orbit must be flagged as invalid by every Numba model.

The models return either NaN or infinite fluxes for it, both of which a sampler or an optimiser rejects. A light curve
without a transit, which is what a NaN used to give in most of the models, is instead taken for a valid model, and an
exception stops the whole population.
"""
import subprocess
import sys

import pytest
from numba import config
from numpy import array, array_equal, full, inf, isfinite, isinf, isnan, linspace, nan, pi, repeat, stack, tile

from pytransit import (AsymmetricLimbModel, BFModel, BoxcarFilter, ChromosphereModel, EclipseAreaModel, EclipseModel,
                       EclipseSpectroscopyModel, GeneralModel, GravityDarkenedModel, OblatePlanetModel, QPower2Model,
                       QuadraticModel, RoadRunnerModel, TSModel, UniformModel)
from pytransit.models.uniform import UniformDiskModel

NPV, BAD_ROW = 3, 1
LDC = [0.3, 0.2]
TIMES = linspace(-0.2, 0.2, 51)
ORBIT = dict(t0=0.0, p=3.0, a=8.0, i=0.49 * pi, e=0.1, w=0.4)


def orbit(pars):
    return [pars[name] for name in ORBIT]


def ldc(pars):
    return array(LDC * pars['npb']) if pars['npv'] == 1 else tile(LDC, (pars['npv'], pars['npb']))


def ts_radii(pars):
    return full((1, 2), pars['k']) if pars['npv'] == 1 else stack([pars['k'], pars['k']], 1)


def with_ldc(model, pars):
    return model.evaluate(pars['k'], ldc(pars), *orbit(pars))


def without_ldc(model, pars):
    return model.evaluate(pars['k'], *orbit(pars))


# How the model is created, the parameters it takes in addition to the orbit, how it is called, whether it supports
# several epochs, and the flux of an invalid parameter vector.
MODELS = {
    'roadrunner': (lambda **kw: RoadRunnerModel('quadratic', **kw), dict(k=0.1),
                   lambda m, p: m.evaluate(p['k'], ldc(p).reshape((-1, 2 * p['npb'])), *orbit(p)), True, nan),
    'asymmetric': (lambda **kw: AsymmetricLimbModel('quadratic', **kw), dict(k1=0.1, k2=0.09, phi=0.3),
                   lambda m, p: m.evaluate(p['k1'], p['k2'], p['phi'], ldc(p), *orbit(p)), True, nan),
    'oblate': (lambda **kw: OblatePlanetModel('quadratic', **kw), dict(k=0.1, f=0.1, alpha=0.3),
               lambda m, p: m.evaluate(full((1, 1), p['k']) if p['npv'] == 1 else p['k'].reshape((-1, 1)),
                                       p['f'], p['alpha'], ldc(p), *orbit(p)), True, nan),
    'transmission': (lambda **kw: TSModel('quadratic', **kw), dict(k=0.1),
                     lambda m, p: m.evaluate(ts_radii(p), tile(LDC, (p['npv'], 2, 1)), *orbit(p)), False, nan),
    'eclipse area': (EclipseAreaModel, dict(k=0.1), lambda m, p: m.evaluate(p['k'], *orbit(p), rstar=1.0), True, nan),
    'eclipse spectroscopy': (EclipseSpectroscopyModel, dict(k=0.1, rstar=1.0),
                             lambda m, p: m.evaluate(full((p['npv'], 2), 0.01), p['k'], *orbit(p), rstar=p['rstar']),
                             False, nan),
    'eclipse': (EclipseModel, dict(k=0.1, rstar=1.0),
                lambda m, p: m.evaluate(p['k'], *orbit(p), rstar=p['rstar']), False, nan),
    'eclipse uniform': (lambda **kw: UniformModel(eclipse=True, **kw), dict(k=0.1), without_ldc, False, nan),
    'uniform': (UniformModel, dict(k=0.1), without_ldc, False, nan),
    'qpower2': (QPower2Model, dict(k=0.1), with_ldc, False, nan),
    'quadratic': (lambda **kw: QuadraticModel(interpolate=False, **kw), dict(k=0.1), with_ldc, True, inf),
    'quadratic interpolated': (lambda **kw: QuadraticModel(interpolate=True, klims=(0.05, 0.2), **kw), dict(k=0.1),
                               with_ldc, True, inf),
    'chromosphere': (ChromosphereModel, dict(k=0.1), without_ldc, False, inf),
    'general': (GeneralModel, dict(k=0.1), with_ldc, False, inf),
}

ORBIT_CASES = ([(name, bad) for name in ORBIT for bad in (nan, inf, -inf)]
               + [('p', 0.0), ('a', 1.0), ('a', 0.5), ('e', -0.1), ('e', 1.0), ('e', 1.2)])
CASES = [(model, name, bad) for model in MODELS for name, bad in ORBIT_CASES]
CASES += [(model, name, bad) for model in MODELS for name in MODELS[model][1] for bad in (nan, inf)]
CLASSIC = ['uniform', 'qpower2', 'quadratic', 'chromosphere', 'general']
needs_threads = pytest.mark.skipif(config.NUMBA_NUM_THREADS < 2, reason='needs at least two threads')


@pytest.fixture(scope='module')
def models():
    """Models with their data set, cached by name, number of threads, and whether the data has two passbands."""
    cache = {}

    def get(name, nthreads=1, heterogeneous=False, epochs=False):
        key = name, nthreads, heterogeneous, epochs
        if key not in cache:
            model = MODELS[name][0](**({} if nthreads == 1 else dict(nthreads=nthreads)))
            times = TIMES + (1.6 if 'eclipse' in name else 0.0)
            if heterogeneous:
                model.set_data(tile(times, 2), lcids=repeat([0, 1], TIMES.size), pbids=[0, 1],
                               **(dict(epids=[0, 1]) if epochs else {}))
            else:
                model.set_data(times)
            cache[key] = model
        return cache[key]
    return get


def evaluate(model, name, npv, npb=1, **changes):
    """Evaluate a model for one parameter vector, or for a population with the changes in one of its rows."""
    pars = {**MODELS[name][1], **ORBIT}
    if npv == 1:
        pars.update(changes)
    else:
        pars = {key: full(npv, value) for key, value in pars.items()}
        for key, value in changes.items():
            pars[key][BAD_ROW] = value
    return MODELS[name][2](model, dict(pars, npv=npv, npb=npb))


def is_invalid(name, flux):
    return (isnan(flux) if isnan(MODELS[name][4]) else isinf(flux)).all()


def check_population(name, flux, reference):
    assert isfinite(reference).all() and reference.min() < reference.max()
    assert is_invalid(name, flux[BAD_ROW])
    good = [ipv for ipv in range(NPV) if ipv != BAD_ROW]
    assert array_equal(flux[good], reference[good])


@pytest.mark.parametrize('name,parameter,bad', CASES)
class TestInvalidParameter:
    def test_single_parameter_vector(self, models, name, parameter, bad):
        assert is_invalid(name, evaluate(models(name), name, 1, **{parameter: bad}))

    def test_one_row_of_a_population(self, models, name, parameter, bad):
        model = models(name)
        check_population(name, evaluate(model, name, NPV, **{parameter: bad}), evaluate(model, name, NPV))


@needs_threads
@pytest.mark.parametrize('name', ['roadrunner', 'asymmetric', 'oblate', 'transmission'])
@pytest.mark.parametrize('parameter', list(ORBIT))
def test_parallel_population(models, name, parameter):
    model = models(name, nthreads=2)
    check_population(name, evaluate(model, name, NPV, **{parameter: nan}), evaluate(model, name, NPV))


@needs_threads
@pytest.mark.parametrize('name', ['quadratic', 'chromosphere'])
@pytest.mark.parametrize('parameter', ['k', *ORBIT])
def test_parallel_long_light_curve(name, parameter):
    """These two models evaluate a single parameter vector with several threads when the light curve is long."""
    model = MODELS[name][0](nthreads=2)
    model.set_data(linspace(-0.2, 0.2, 12000))
    assert isfinite(evaluate(model, name, 1)).all()
    assert is_invalid(name, evaluate(model, name, 1, **{parameter: nan}))


@pytest.mark.parametrize('name', [name for name in MODELS if MODELS[name][3]])
@pytest.mark.parametrize('bad', [nan, inf])
def test_bad_zero_epoch_affects_only_its_own_epoch(models, name, bad):
    model = models(name, heterogeneous=True, epochs=True)
    t0 = full((NPV, 2), 0.0)
    pars = {key: full(NPV, value) for key, value in {**MODELS[name][1], **ORBIT}.items()}
    call = MODELS[name][2]
    reference = call(model, dict(pars, t0=t0.copy(), npv=NPV, npb=2))
    t0[BAD_ROW, 1] = bad
    flux = call(model, dict(pars, t0=t0, npv=NPV, npb=2))
    second = array([False, True])[model.lcids]
    assert is_invalid(name, flux[BAD_ROW, second])
    assert array_equal(flux[BAD_ROW, ~second], reference[BAD_ROW, ~second])
    assert array_equal(flux[[0, 2]], reference[[0, 2]])


@pytest.mark.parametrize('name', CLASSIC)
def test_bad_radius_ratio_of_one_passband(models, name):
    model = models(name, heterogeneous=True)
    assert isfinite(evaluate(model, name, 1, npb=2, k=array([0.1, 0.09]))).all()
    assert is_invalid(name, evaluate(model, name, 1, npb=2, k=array([0.1, nan])))


@pytest.mark.parametrize('name', ['qpower2', 'quadratic', 'quadratic interpolated', 'general'])
@pytest.mark.parametrize('coefficient', [0, 1])
def test_bad_limb_darkening_coefficient(models, name, coefficient):
    """A NaN limb darkening coefficient must not give a finite flux during the transit."""
    model, coefficients = models(name), array(LDC)
    transit = evaluate(model, name, 1) < 1.0
    coefficients[coefficient] = nan
    assert not isfinite(model.evaluate(0.1, coefficients, *ORBIT.values()))[transit].any()
    population = tile(LDC, (NPV, 1))
    population[BAD_ROW] = coefficients
    flux = model.evaluate(full(NPV, 0.1), population, *(full(NPV, value) for value in ORBIT.values()))
    assert not isfinite(flux[BAD_ROW, transit]).any()
    assert isfinite(flux[[0, 2]]).all()


@pytest.mark.parametrize('bad', [nan, inf])
def test_eclipse_area_model_stellar_radius(models, bad):
    """The eclipse area model has one stellar radius shared by the whole population."""
    assert isnan(models('eclipse area').evaluate(0.1, *ORBIT.values(), rstar=bad)).all()


@pytest.mark.parametrize('parameter,bad', ORBIT_CASES + [('k', nan), ('k', inf), ('f', nan), ('alpha', nan)])
@pytest.mark.parametrize('orbit_type', ['exact', 'taylor'])
def test_brute_force_model(parameter, bad, orbit_type):
    model = BFModel(orbit=orbit_type)
    model.set_data([-0.05, 0.0, 0.3])
    pars = dict(ORBIT, k=0.1, f=0.0, alpha=0.0)
    pars[parameter] = bad
    assert isnan(model.evaluate(ldc=LDC, **pars)).all()


@pytest.fixture(scope='module')
def gravity_darkened_model():
    model = GravityDarkenedModel(BoxcarFilter('blue', 400, 500), model='blackbody', tmin=5000, tmax=9500)
    model.set_data(TIMES)
    return model


GD_PARS = dict(k=0.1, rho=1.4, rperiod=0.7, tpole=8000.0, phi=0.3, beta=0.2, l=0.2)


@pytest.mark.parametrize('parameter,bad', ORBIT_CASES + [(name, bad) for name in GD_PARS for bad in (nan, inf)])
def test_gravity_darkened_model(gravity_darkened_model, parameter, bad):
    pars = {**GD_PARS, **ORBIT}
    assert isfinite(gravity_darkened_model.evaluate(ldc=LDC, **pars)).all()
    assert isinf(gravity_darkened_model.evaluate(ldc=LDC, **{**pars, parameter: bad})).all()


@pytest.mark.parametrize('parameter,bad', [('k', nan)] + ORBIT_CASES)
def test_uniform_disk_model(parameter, bad):
    model = UniformDiskModel()
    model.set_data(TIMES)
    pars = dict(ORBIT, k=0.1)
    assert isfinite(model.evaluate(**pars)).all()
    assert isnan(model.evaluate(**{**pars, parameter: bad})).all()


@pytest.mark.parametrize('parameter', ['k2', 't0', 'p', 'rho', 'b', 'secw', 'sesw'])
def test_uniform_disk_model_fitting_parametrization(parameter):
    model = UniformDiskModel('fitting')
    model.set_data(TIMES)
    pars = dict(k2=0.01, t0=0.0, p=3.0, rho=1.4, b=0.3, secw=0.1, sesw=0.2)
    assert isfinite(model.evaluate(**pars)).all()
    assert isnan(model.evaluate(**{**pars, parameter: nan})).all()


def test_checks_do_not_depend_on_the_compilation_order():
    """A Numba function inherits the fastmath flag of the first function that calls it unless it sets the flag itself.

    The population kernels of these models are compiled with fastmath, which removes the NaN checks from a helper that
    inherits the flag, for all of its callers. The order can be tested only in a new process.
    """
    code = """
from numpy import array, full, isfinite, linspace, nan, tile
from pytransit import GeneralModel, QPower2Model, RoadRunnerModel
o = full(2, 1.0)
for model in GeneralModel(), QPower2Model(), RoadRunnerModel('quadratic'):
    model.set_data(linspace(-0.2, 0.2, 51))
    flux = model.evaluate(0.1 * o, tile([0.3, 0.2], (2, 1)), 0 * o, 3 * o, 8 * o, array([1.54, nan]), 0.1 * o, 0.4 * o)
    assert isfinite(flux[0]).all() and not isfinite(flux[1]).any(), model
    assert not isfinite(model.evaluate(0.1, array([0.3, 0.2]), 0.0, 3.0, 8.0, nan, 0.1, 0.4)).any(), model
"""
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
