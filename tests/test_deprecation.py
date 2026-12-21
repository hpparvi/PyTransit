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

"""The `evaluate_ps` and `evaluate_pv` methods are deprecated, and go away in a later release.

The versions themselves live in `pytransit.models._deprecation`, and the tests read them from
there rather than repeating them, so retargeting the removal means editing one constant.
"""

import warnings

import pytest
from astropy.utils.exceptions import AstropyDeprecationWarning
from numpy import pi, linspace, array, tile

from pytransit import (ChromosphereModel, EclipseModel, GeneralModel, GravityDarkenedModel,
                       QPower2Model, QuadraticModel, UniformModel)
from pytransit.models._deprecation import DEPRECATED_IN, REMOVED_IN

TIMES = linspace(-0.15, 0.15, 100)
LDC = [0.4, 0.3]
ORBIT = dict(t0=0.0, p=2.0, a=6.0, i=0.5 * pi)


def _setup(model):
    model.set_data(TIMES)
    return model


# Every deprecated call, as (id, callable). Each must warn.
DEPRECATED_CALLS = [
    ('QuadraticModel.evaluate_ps',
     lambda: _setup(QuadraticModel()).evaluate_ps(0.1, array(LDC), 0.0, 2.0, 6.0, 0.5 * pi)),
    ('UniformModel.evaluate_ps',
     lambda: _setup(UniformModel()).evaluate_ps(0.1, 0.0, 2.0, 6.0, 0.5 * pi)),
    ('EclipseModel.evaluate_ps',
     lambda: _setup(EclipseModel()).evaluate_ps(0.1, 0.0, 2.0, 6.0, 0.5 * pi)),
    ('QPower2Model.evaluate_ps',
     lambda: _setup(QPower2Model()).evaluate_ps(0.1, array([0.6, 0.5]), 0.0, 2.0, 6.0, 0.5 * pi)),
    ('ChromosphereModel.evaluate_ps',
     lambda: _setup(ChromosphereModel()).evaluate_ps(0.1, 0.0, 2.0, 6.0, 0.5 * pi)),
    ('GeneralModel.evaluate_ps',
     lambda: _setup(GeneralModel()).evaluate_ps(0.1, array(LDC), 0.0, 2.0, 6.0, 0.5 * pi)),
    ('GeneralModel.evaluate_pv',
     lambda: _setup(GeneralModel()).evaluate_pv(
         tile([0.1, 0.0, 2.0, 6.0, 0.5 * pi, 0.0, 0.0], (2, 1)), tile(LDC, (2, 1)))),
]

# Models that keep a supported `evaluate`, which must stay silent.
NON_DEPRECATED_CALLS = [
    ('QuadraticModel.evaluate',
     lambda: _setup(QuadraticModel()).evaluate(0.1, LDC, **ORBIT)),
    ('UniformModel.evaluate',
     lambda: _setup(UniformModel()).evaluate(0.1, **ORBIT)),
    ('EclipseModel.evaluate',
     lambda: _setup(EclipseModel()).evaluate(0.1, **ORBIT)),
    # QPower2Model is the one model that needs `ldc` as an ndarray: `evaluate` hands it
    # straight to a Numba kernel, which cannot call `atleast_1d` on a reflected list.
    ('QPower2Model.evaluate',
     lambda: _setup(QPower2Model()).evaluate(0.1, array([0.6, 0.5]), **ORBIT)),
    ('ChromosphereModel.evaluate',
     lambda: _setup(ChromosphereModel()).evaluate(0.1, **ORBIT)),
    ('GeneralModel.evaluate',
     lambda: _setup(GeneralModel()).evaluate(0.1, LDC, **ORBIT)),
]


@pytest.mark.parametrize('name,call', DEPRECATED_CALLS, ids=[c[0] for c in DEPRECATED_CALLS])
def test_deprecated_method_warns(name, call):
    with pytest.warns(AstropyDeprecationWarning):
        call()


@pytest.mark.parametrize('name,call', DEPRECATED_CALLS, ids=[c[0] for c in DEPRECATED_CALLS])
def test_deprecation_message_names_both_versions(name, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call()
    messages = [str(w.message) for w in caught if issubclass(w.category, AstropyDeprecationWarning)]
    assert messages, f'{name} emitted no deprecation warning'
    assert any(DEPRECATED_IN in m and REMOVED_IN in m for m in messages), messages


@pytest.mark.parametrize('name,call', NON_DEPRECATED_CALLS, ids=[c[0] for c in NON_DEPRECATED_CALLS])
def test_evaluate_does_not_warn(name, call):
    """`evaluate` must not warn even where it shares an implementation with a deprecated method."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call()
    deprecations = [str(w.message) for w in caught
                    if issubclass(w.category, AstropyDeprecationWarning)]
    assert not deprecations, f'{name} emitted {deprecations}'


def test_gravity_darkened_evaluate_ps_warns():
    """The model's own signature differs from the others, so it is tested here on its own.

    Its supported `evaluate` is tested in ``tests/test_gdmodel.py``.
    """
    from pytransit.contamination import BoxcarFilter
    tm = GravityDarkenedModel(filters=BoxcarFilter('TESS', 600, 1000), model='blackbody',
                              tmin=6000, tmax=9000)
    tm.set_data(TIMES)
    # `evaluate_ps` needs `k` as a 1D array; a scalar trips a Numba typing error inside the kernel.
    with pytest.warns(AstropyDeprecationWarning):
        tm.evaluate_ps(k=[0.1], rho=0.5, rperiod=0.5, tpole=8000.0, phi=0.3, beta=0.25,
                       ldc=array(LDC), t0=0.0, p=2.0, a=6.0, i=0.5 * pi, l=0.4)


def test_deprecated_methods_keep_working():
    """Deprecated does not mean broken: the results must still match `evaluate`."""
    from numpy import abs as npabs
    tm = _setup(QuadraticModel())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AstropyDeprecationWarning)
        legacy = tm.evaluate_ps(0.1, array(LDC), 0.0, 2.0, 6.0, 0.5 * pi)
    current = tm.evaluate(0.1, LDC, **ORBIT)
    assert npabs(legacy - current).max() < 1e-12


def test_deprecation_targets_are_the_intended_versions():
    """The one place the release plan is pinned. Update this when the plan changes."""
    assert DEPRECATED_IN == '2.9'
    assert REMOVED_IN == '3.0'
