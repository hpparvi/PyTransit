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

"""The orbit of the OpenCL models.

Every OpenCL model evaluates the MeepMeep expansion the Numba models use. The expansion is solved on the
host in double precision, so a single precision model must follow the orbit as well as a double precision
one, on any orbit.
"""

import warnings

import pytest
from numpy import (abs as npabs, arccos, array, concatenate, isfinite, isnan, linspace, nan, pi, repeat, sin, sqrt,
                   tile)

from pytransit import QPower2Model, QuadraticModel, RoadRunnerModel, UniformModel

cl = pytest.importorskip('pyopencl')

from pytransit.models.ma_quadratic_cl import QuadraticModelCL                 # noqa: E402
from pytransit.models.ma_uniform_cl import UniformModelCL                     # noqa: E402
from pytransit.models.qpower2_cl import QPower2ModelCL                        # noqa: E402
from pytransit.models.roadrunner.rrmodel_cl import RoadRunnerModelCL          # noqa: E402

# The Numba model, the OpenCL model, and the limb darkening coefficients
MODELS = {'quadratic': (lambda: QuadraticModel(interpolate=False), QuadraticModelCL, [0.4, 0.3]),
          'uniform': (UniformModel, UniformModelCL, None),
          'qpower2': (QPower2Model, QPower2ModelCL, [0.6, 0.5]),
          'roadrunner': (lambda: RoadRunnerModel('quadratic'), RoadRunnerModelCL, [0.4, 0.3])}


@pytest.fixture(scope='module')
def clenv():
    try:
        device = cl.get_platforms()[0].get_devices()[0]
    except Exception as e:  # noqa: BLE001 - no usable OpenCL runtime
        pytest.skip(f'No OpenCL device available: {e}')
    ctx = cl.Context([device])
    return dict(cl_ctx=ctx, cl_queue=cl.CommandQueue(ctx))


@pytest.fixture(params=MODELS)
def name(request):
    return request.param


@pytest.fixture(params=['single', 'double'])
def precision(request, clenv):
    if request.param == 'double' and not all(d.double_fp_config for d in clenv['cl_ctx'].devices):
        pytest.skip('The OpenCL device does not support double precision (cl_khr_fp64).')
    return request.param


def orbit(p, a, b=0.3, e=0.0, w=0.0):
    return p, a, arccos(b / a * (1.0 + e * sin(w)) / (1.0 - e ** 2)), e, w


def transit_times(p, a, e=0.0, w=0.0, n=401):
    """Times from well before to well after the transit."""
    half = 1.4 * p / (pi * a) * sqrt(1.0 - e ** 2) / (1.0 + e * sin(w))
    return linspace(-half, half, n)


def evaluate(model, ldc, k, t0, *orb):
    return model.evaluate(*((k,) if ldc is None else (k, array(ldc))), t0, *orb)


class TestOrbit:
    @pytest.mark.parametrize('p, a', [(1.0, 4.0), (3.0, 8.0), (30.0, 40.0), (365.0, 215.0)])
    @pytest.mark.parametrize('e, w', [(0.0, 0.0), (0.3, 0.7), (0.6, 2.0)])
    def test_matches_numba(self, clenv, name, precision, p, a, e, w):
        """The two backends evaluate the same expansion, so they agree also where it is a poor one."""
        numba_model, model, ldc = MODELS[name]
        times = transit_times(p, a, e, w)
        orb = orbit(p, a, 0.3, e, w)
        tn, tc = numba_model(), model(precision=precision, **clenv)
        tn.set_data(times)
        tc.set_data(times)
        reference = evaluate(tn, ldc, 0.1, 0.0, *orb)
        assert reference.min() < 1.0
        tolerance = 1e-6 if precision == 'double' else 1e-5
        assert npabs(evaluate(tc, ldc, 0.1, 0.0, *orb) - reference).max() < tolerance

    def test_no_transit_between_epochs(self, clenv, name, precision):
        """The expansion has no meaning far from the transit, and must not be evaluated there."""
        _, model, ldc = MODELS[name]
        times = linspace(0.2, 2.8, 2000)
        tc = model(precision=precision, **clenv)
        for exptime in (0.0, 0.1):
            tc.set_data(times.copy(), nsamples=5, exptimes=exptime)
            assert (evaluate(tc, ldc, 0.1, 0.0, *orbit(3.0, 8.0)) == 1.0).all()

    def test_window_covers_every_passband_and_exposure(self, clenv, name, precision):
        numba_model, model, ldc = MODELS[name]
        times = linspace(-0.6, 0.6, 601)
        data = dict(lcids=repeat([0, 1], times.size), pbids=[0, 1], nsamples=[1, 10], exptimes=[0.0, 0.2])
        ks, orb = array([0.06, 0.2]), orbit(300.0, 190.0)
        ldcs = None if ldc is None else concatenate([ldc, ldc])
        tn, tc = numba_model(), model(precision=precision, **clenv)
        tn.set_data(tile(times, 2), **data)
        tc.set_data(tile(times, 2), **data)
        assert npabs(evaluate(tc, ldcs, ks, 0.0, *orb) - evaluate(tn, ldcs, ks, 0.0, *orb)).max() < 1e-5

    @pytest.mark.parametrize('bad', [dict(a=nan), dict(a=0.9), dict(p=nan), dict(p=0.0), dict(e=nan), dict(e=-0.1), dict(k=nan)])
    def test_bad_parameter_vector_gives_nan(self, clenv, name, precision, bad):
        _, model, ldc = MODELS[name]
        tc = model(precision=precision, **clenv)
        tc.set_data(linspace(-0.1, 0.1, 50))
        pars = dict(k=0.1, t0=0.0, p=3.0, a=8.0, i=1.55, e=0.0, w=0.0)
        rows = [pars, {**pars, **bad}, pars]
        columns = {key: array([row[key] for row in rows]) for key in pars}
        args = (columns.pop('k').reshape((3, 1)),) + (() if ldc is None else (tile(ldc, (3, 1)),))
        flux = tc.evaluate(*args, *columns.values())
        assert isnan(flux[1]).all()
        assert isfinite(flux[[0, 2]]).all()


class TestChangingSizes:
    """The buffers have to follow the data and the population."""

    def test_new_data_after_an_evaluation(self, clenv, name, precision):
        _, model, ldc = MODELS[name]
        orb = orbit(3.0, 8.0)
        tc = model(precision=precision, **clenv)
        for n in (100, 300, 50):
            times = linspace(-0.1, 0.1, n)
            tc.set_data(times)
            flux = evaluate(tc, ldc, 0.1, 0.0, *orb)
            fresh = model(precision=precision, **clenv)
            fresh.set_data(times)
            assert flux.shape == (n,)
            assert (flux == evaluate(fresh, ldc, 0.1, 0.0, *orb)).all()

    def test_new_population_size(self, clenv, name, precision):
        _, model, ldc = MODELS[name]
        tc = model(precision=precision, **clenv)
        tc.set_data(linspace(-0.1, 0.1, 100))
        p, a, i, e, w = orbit(3.0, 8.0)
        single = evaluate(tc, ldc, 0.1, 0.0, p, a, i, e, w)
        for n in (5, 2, 9):
            args = (array([[0.1]] * n),) + (() if ldc is None else (tile(ldc, (n, 1)),))
            flux = tc.evaluate(*args, *[array([x] * n) for x in (0.0, p, a, i, e, w)])
            assert flux.shape == (n, 100)
            assert (flux == single).all()


class TestTransitTimingVariations:
    @pytest.mark.parametrize('periods', [(3.0,), (3.0, 3.0, 3.6)])
    def test_matches_separate_evaluations(self, clenv, precision, periods):
        """Every light curve has its own transit centre, passband, and optionally its own period."""
        times, centres = linspace(-0.1, 0.1, 150), [0.0, 3.01, 6.0]
        ldc = array([0.4, 0.3, 0.2, 0.1])
        tc = QuadraticModelCL(precision=precision, **clenv)
        tc.set_data(concatenate([times + c for c in centres]), lcids=repeat([0, 1, 2], times.size), pbids=[0, 1, 0])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            flux = tc.evaluate_pv_ttv(array([[0.1, *centres, *periods, 8.0, 1.53]] * 2), tile(ldc, (2, 1)),
                                      tdv=len(periods) > 1)
        assert flux.shape == (2, 3 * times.size)
        for ilc, centre in enumerate(centres):
            single = QuadraticModelCL(precision=precision, **clenv)
            single.set_data(times)
            pb = [0, 1, 0][ilc]
            reference = single.evaluate(0.1, ldc[2 * pb:2 * pb + 2], 0.0, periods[min(ilc, len(periods) - 1)], 8.0, 1.53)
            assert npabs(flux[:, ilc * times.size:(ilc + 1) * times.size] - reference).max() < 2e-5


def test_ttv_lpf_parameter_layout(clenv):
    """`OCLTTVLPF` must pack the parameters as `QuadraticModelCL.evaluate_pv_ttv` expects them."""
    from pytransit import QuadraticModel
    from pytransit.lpf.oclttvlpf import OCLTTVLPF
    from pytransit.orbits.orbits_py import as_from_rhop, i_from_ba

    times = [linspace(-0.1, 0.1, 100) + 3.0 * i for i in range(3)]
    qm = QuadraticModel(interpolate=False)
    fluxes = []
    for time in times:
        qm.set_data(time)
        fluxes.append(qm.evaluate(0.1, [0.3, 0.2], 0.0, 3.0, 8.0, 1.55))
    lpf = OCLTTVLPF('test', 0.0, 3.0, ['a'], times=times, fluxes=fluxes, pbids=[0] * 3, wnids=[0, 1, 2],
                    nsamples=[1] * 3, exptimes=[0.0] * 3, **clenv)
    pv = lpf.ps.sample_from_prior(1)
    pv[0, :2] = 1.4, 0.3
    pv[0, lpf._sl_tc] = array([0.0, 3.01, 5.99])
    pv[0, lpf._pid_k2] = 0.01
    q1, q2 = pv[0, lpf._sl_ld]
    ldc = [2.0 * sqrt(q1) * q2, sqrt(q1) * (1.0 - 2.0 * q2)]
    a = as_from_rhop(1.4, 3.0)
    flux = lpf.transit_model(pv, copy=True).T.reshape((3, -1))
    for ilc, (time, tc) in enumerate(zip(times, (0.0, 3.01, 5.99))):
        qm.set_data(time)
        assert npabs(flux[ilc] - qm.evaluate(0.1, ldc, tc, 3.0, a, i_from_ba(0.3, a))).max() < 2e-5
