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

"""The device floating point type of the OpenCL models.

Every OpenCL model computes in single precision by default and in double precision on request. The
double precision tests compare against the Numba models, so they also check that no approximation in
the kernels, such as a loose solver tolerance, keeps double precision from being worth its cost.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from numpy import abs as npabs, arccos, array, float32, float64, isfinite, linspace, logspace, pi, sort, tile

from pytransit import QPower2Model, QuadraticModel, RoadRunnerModel, UniformModel

cl = pytest.importorskip('pyopencl')

from pytransit.models.ma_quadratic_cl import QuadraticModelCL                 # noqa: E402
from pytransit.models.ma_uniform_cl import UniformModelCL                     # noqa: E402
from pytransit.models.opencltransitmodel import dtype_for_precision           # noqa: E402
from pytransit.models.qpower2_cl import QPower2ModelCL                        # noqa: E402
from pytransit.models.roadrunner.rrmodel_cl import RoadRunnerModelCL          # noqa: E402

# The Numba model, the OpenCL model, the limb darkening coefficients, and the largest allowed difference
# between the two in double precision. The quadratic model is limited by its interpolation tables.
MODELS = {'quadratic': (lambda: QuadraticModel(interpolate=False), QuadraticModelCL, [0.4, 0.3], 1e-6),
          'uniform': (UniformModel, UniformModelCL, None, 1e-8),
          'qpower2': (QPower2Model, QPower2ModelCL, [0.6, 0.5], 1e-8),
          'roadrunner': (lambda: RoadRunnerModel('quadratic'), RoadRunnerModelCL, [0.4, 0.3], 5e-8)}

# A slow orbit, for which the Taylor expansion of the Numba orbit is accurate to better than 0.01 ppm.
P, A = 30.0, 40.0
TIMES = linspace(-0.35, 0.35, 501)


@pytest.fixture(scope='module')
def clenv():
    try:
        device = cl.get_platforms()[0].get_devices()[0]
    except Exception as e:  # noqa: BLE001 - no usable OpenCL runtime
        pytest.skip(f'No OpenCL device available: {e}')
    ctx = cl.Context([device])
    return dict(cl_ctx=ctx, cl_queue=cl.CommandQueue(ctx))


@pytest.fixture(scope='module')
def fp64(clenv):
    if not all(d.double_fp_config for d in clenv['cl_ctx'].devices):
        pytest.skip('The OpenCL device does not support double precision (cl_khr_fp64).')
    return True


@pytest.fixture(params=MODELS)
def name(request):
    return request.param


def evaluate(model, ldc, k=0.1, t0=0.0, p=P, a=A, b=0.3, e=0.0, w=0.0, times=TIMES, **data):
    model.set_data(times.copy(), **data)
    args = (k,) if ldc is None else (k, array(ldc))
    return model.evaluate(*args, t0, p, a, arccos(b / a * (1.0 - e ** 2) ** -1), e, w)


class TestPrecisionArgument:
    def test_single_is_the_default(self, clenv, name):
        _, model, ldc, _ = MODELS[name]
        tm = model(**clenv)
        assert tm.precision == 'single'
        assert evaluate(tm, ldc).dtype == float32

    def test_double_returns_float64(self, clenv, fp64, name):
        _, model, ldc, _ = MODELS[name]
        assert evaluate(model(precision='double', **clenv), ldc).dtype == float64

    def test_unknown_precision_raises(self, clenv, name):
        with pytest.raises(ValueError, match='precision'):
            MODELS[name][1](precision='half', **clenv)

    def test_unsupported_device_raises(self):
        ctx = SimpleNamespace(devices=[SimpleNamespace(name='test', double_fp_config=0)])
        assert dtype_for_precision(ctx, 'single') is float32
        with pytest.raises(RuntimeError, match='double'):
            dtype_for_precision(ctx, 'double')


class TestDoublePrecisionAccuracy:
    @pytest.mark.parametrize('b', [0.0, 0.5, 0.95])
    @pytest.mark.parametrize('e, w', [(0.0, 0.0), (0.3, 0.7)])
    def test_matches_numba(self, clenv, fp64, name, b, e, w):
        numba_model, model, ldc, tolerance = MODELS[name]
        for k in (0.06, 0.1, 0.2):
            reference = evaluate(numba_model(), ldc, k=k, b=b, e=e, w=w)
            flux = evaluate(model(precision='double', **clenv), ldc, k=k, b=b, e=e, w=w)
            assert reference.min() < 1.0
            assert npabs(flux - reference).max() < tolerance

    def test_supersampling(self, clenv, fp64, name):
        numba_model, model, ldc, tolerance = MODELS[name]
        data = dict(nsamples=5, exptimes=0.02)
        flux = evaluate(model(precision='double', **clenv), ldc, **data)
        assert npabs(flux - evaluate(numba_model(), ldc, **data)).max() < tolerance

    def test_population(self, clenv, fp64, name):
        _, model, ldc, _ = MODELS[name]
        tm = model(precision='double', **clenv)
        single = evaluate(tm, ldc)
        n = 4
        args = (array([[0.1]] * n),) if ldc is None else (array([[0.1]] * n), tile(ldc, (n, 1)))
        flux = tm.evaluate(*args, array([0.0] * n), array([P] * n), array([A] * n), array([arccos(0.3 / A)] * n),
                           array([0.0] * n), array([0.0] * n))
        assert flux.shape == (n, TIMES.size)
        assert npabs(flux - single).max() < 1e-14

    def test_raw_julian_dates(self, clenv, fp64, name):
        """Single precision has no digits left for the time of day in a Julian date, but double has."""
        _, model, ldc, _ = MODELS[name]
        jd = 2460000.0
        tm = model(precision='double', **clenv)
        assert npabs(evaluate(tm, ldc, t0=jd, times=TIMES + jd) - evaluate(tm, ldc)).max() < 1e-7


def test_uniform_model_near_half_radius_ratio(clenv):
    """The model used to round radius ratios within 0.001 of 0.5 to 0.5."""
    for k in (0.4995, 0.5, 0.5005):
        pars = dict(k=k, p=3.0, a=8.0, times=linspace(-0.1, 0.1, 501))
        reference = evaluate(UniformModel(), None, **pars)
        assert npabs(evaluate(UniformModelCL(**clenv), None, **pars) - reference).max() < 5e-5


@pytest.mark.parametrize('precision, tolerance', [('single', 1e-3), ('double', 1e-7)])
@pytest.mark.parametrize('k', [0.05, 0.1, 0.3])
def test_qpower2_model_at_the_last_contact(request, clenv, precision, tolerance, k):
    """The formula loses its significant digits at the contact unless it is evaluated with care."""
    if precision == 'double':
        request.getfixturevalue('fp64')
    speed = 2.0 * pi * 190.0 / 300.0
    times = sort((1.0 + k - logspace(-7, -1.5, 3000)) / speed)
    pars = dict(k=k, p=300.0, a=190.0, b=0.0, times=times)
    flux = evaluate(QPower2ModelCL(precision=precision, **clenv), [0.6, 0.5], **pars)
    assert isfinite(flux).all()
    assert npabs(flux - evaluate(QPower2Model(), array([0.6, 0.5]), **pars)).max() < tolerance


@pytest.mark.parametrize('e', [0.3, 0.6])
def test_qpower2_model_on_an_eccentric_orbit(clenv, e):
    """The Kepler solver used to stop too early, which gave errors of hundreds of ppm."""
    pars = dict(p=30.0, a=40.0, e=e, w=2.0, b=0.2)
    flux = evaluate(QPower2ModelCL(**clenv), [0.6, 0.5], **pars)
    assert npabs(flux - evaluate(QPower2Model(), array([0.6, 0.5]), **pars)).max() < 5e-5


def test_opencl_likelihood_rejects_double_precision():
    from pytransit.lpf.loglikelihood.clloglikelihood import CLLogLikelihood
    with pytest.raises(ValueError, match='single precision'):
        CLLogLikelihood(SimpleNamespace(tm=SimpleNamespace(precision='double')))


@pytest.mark.parametrize('kernel', ['ma_quadratic.cl', 'ma_uniform.cl', 'orbits.cl', 'qpower2.cl'])
def test_kernel_source_is_precision_agnostic(kernel):
    """Both precisions compile the same source, so nothing in it may be tied to one of them."""
    source = (Path(__file__).parent.parent / 'pytransit' / 'models' / 'opencl' / kernel).read_text()
    source = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.DOTALL)
    assert re.search(r'\b(float|double)\d*\b', source) is None
    assert re.search(r'(?<![\w.])\d*\.?\d+([eE][-+]?\d+)?f\b', source) is None
    assert re.search(r'\bM_[A-Z_0-9]+\b', source) is None
    assert re.search(r'(?<!\(REAL\))(?<![\w.])(\d+\.\d*|\.\d+|\d+[eE])', source) is None
