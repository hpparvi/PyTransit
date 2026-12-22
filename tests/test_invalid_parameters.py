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
"""A parameter vector that does not describe an orbit must evaluate to NaN in every RoadRunner-type Numba model.

A sampler or an optimiser rejects a NaN model. A light curve without a transit, which is what a NaN used to give, is
instead taken for a valid model, and an exception stops the whole population.
"""
import pytest
from numba import config
from numpy import array, array_equal, full, inf, isfinite, isnan, linspace, nan, pi, repeat, stack, tile

from pytransit import (AsymmetricLimbModel, EclipseSpectroscopyModel, OblatePlanetModel, RoadRunnerModel, TSModel)
from pytransit.models.eclipse_area_model import EclipseAreaModel

NPV, BAD_ROW = 3, 1
LDC = [0.3, 0.2]
TIMES = linspace(-0.2, 0.2, 51)
ORBIT = dict(t0=0.0, p=3.0, a=8.0, i=0.49 * pi, e=0.1, w=0.4)


def orbit(pars):
    return [pars[name] for name in ORBIT]


def ldc(pars):
    return LDC if pars['npv'] == 1 else tile(LDC, (pars['npv'], pars['npb']))


def ts_radii(pars):
    return full((1, 2), pars['k']) if pars['npv'] == 1 else stack([pars['k'], pars['k']], 1)


# The model class, the parameters it takes in addition to the orbit, how it is called, and whether it supports
# several light curves.
MODELS = {
    'roadrunner': (RoadRunnerModel, dict(k=0.1), lambda m, p: m.evaluate(p['k'], ldc(p), *orbit(p)), True),
    'asymmetric': (AsymmetricLimbModel, dict(k1=0.1, k2=0.09, phi=0.3),
                   lambda m, p: m.evaluate(p['k1'], p['k2'], p['phi'], ldc(p), *orbit(p)), True),
    'oblate': (OblatePlanetModel, dict(k=0.1, f=0.1, alpha=0.3),
               lambda m, p: m.evaluate(full((1, 1), p['k']) if p['npv'] == 1 else p['k'].reshape((-1, 1)),
                                       p['f'], p['alpha'], ldc(p), *orbit(p)), True),
    'transmission': (TSModel, dict(k=0.1),
                     lambda m, p: m.evaluate(ts_radii(p), tile(LDC, (p['npv'], 2, 1)), *orbit(p)), False),
    'eclipse area': (EclipseAreaModel, dict(k=0.1), lambda m, p: m.evaluate(p['k'], *orbit(p), rstar=1.0), True),
    'eclipse spectroscopy': (EclipseSpectroscopyModel, dict(k=0.1, rstar=1.0),
                             lambda m, p: m.evaluate(full((p['npv'], 2), 0.01), p['k'], *orbit(p), rstar=p['rstar']),
                             False),
}

ORBIT_CASES = ([(name, bad) for name in ORBIT for bad in (nan, inf, -inf)]
               + [('p', 0.0), ('a', 1.0), ('a', 0.5), ('e', -0.1), ('e', 1.0), ('e', 1.2)])
CASES = [(model, name, bad) for model in MODELS for name, bad in ORBIT_CASES]
CASES += [(model, name, bad) for model, (_, extra, _, _) in MODELS.items() for name in extra for bad in (nan, inf)]


@pytest.fixture(scope='module')
def models():
    """Models with their data set, cached by name, number of threads, and whether the data has two passbands."""
    cache = {}

    def get(name, nthreads=1, heterogeneous=False):
        key = name, nthreads, heterogeneous
        if key not in cache:
            cls = MODELS[name][0]
            args = () if 'eclipse' in name else ('quadratic',)
            kwargs = {} if nthreads == 1 else dict(nthreads=nthreads)
            model = cls(*args, **kwargs)
            times = TIMES + (1.6 if 'eclipse' in name else 0.0)
            if heterogeneous:
                model.set_data(tile(times, 2), lcids=repeat([0, 1], TIMES.size), pbids=[0, 1], epids=[0, 1])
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


def check_population(flux, reference):
    assert isfinite(reference).all() and reference.min() < reference.max()
    assert isnan(flux[BAD_ROW]).all()
    good = [ipv for ipv in range(NPV) if ipv != BAD_ROW]
    assert array_equal(flux[good], reference[good])


@pytest.mark.parametrize('name,parameter,bad', CASES)
class TestInvalidParameterGivesNaN:
    def test_single_parameter_vector(self, models, name, parameter, bad):
        assert isnan(evaluate(models(name), name, 1, **{parameter: bad})).all()

    def test_one_row_of_a_population(self, models, name, parameter, bad):
        model = models(name)
        check_population(evaluate(model, name, NPV, **{parameter: bad}), evaluate(model, name, NPV))


@pytest.mark.skipif(config.NUMBA_NUM_THREADS < 2, reason='needs at least two threads')
@pytest.mark.parametrize('name', ['roadrunner', 'asymmetric', 'oblate', 'transmission'])
@pytest.mark.parametrize('parameter', list(ORBIT))
def test_parallel_population(models, name, parameter):
    model = models(name, nthreads=2)
    check_population(evaluate(model, name, NPV, **{parameter: nan}), evaluate(model, name, NPV))


@pytest.mark.parametrize('bad', [nan, inf])
def test_eclipse_area_model_stellar_radius(models, bad):
    """The eclipse area model has one stellar radius shared by the whole population."""
    assert isnan(models('eclipse area').evaluate(0.1, *ORBIT.values(), rstar=bad)).all()


@pytest.mark.parametrize('name', [name for name in MODELS if MODELS[name][3]])
@pytest.mark.parametrize('bad', [nan, inf])
def test_bad_zero_epoch_affects_only_its_own_epoch(models, name, bad):
    model = models(name, heterogeneous=True)
    t0 = full((NPV, 2), 0.0)
    pars = {key: full(NPV, value) for key, value in {**MODELS[name][1], **ORBIT}.items()}
    call = MODELS[name][2]
    reference = call(model, dict(pars, t0=t0.copy(), npv=NPV, npb=2))
    t0[BAD_ROW, 1] = bad
    flux = call(model, dict(pars, t0=t0, npv=NPV, npb=2))
    second = array([False, True])[model.lcids]
    assert isnan(flux[BAD_ROW, second]).all()
    assert array_equal(flux[BAD_ROW, ~second], reference[BAD_ROW, ~second])
    assert array_equal(flux[[0, 2]], reference[[0, 2]])
