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
"""A log posterior function must follow its data when light curves or outliers are removed.

The likelihoods, baselines, and transit models keep quantities derived from the data. After a change, the log posterior
function must be equal to one created with the changed data in the first place.
"""
from numpy import array, array_equal, isfinite, linspace, log, log10, pi, sin, stack
from numpy.random import default_rng, seed

import pytest

from pytransit import BaseLPF, LegendreBaseline, LinearModelBaseline, LSTSQBaseline
from pytransit.lpf.eclipselpf import EclipseLPF
from pytransit.lpf.loglikelihood import CeleriteLogLikelihood, LogisticLogLikelihood
from pytransit.lpf.loglikelihood.fmcloglikelihood import FrozenMultiCeleriteLogLikelihood
from pytransit.lpf.loglikelihood.multiceleriteloglikelihood import MultiCeleriteLogLikelihood
from pytransit.lpf.phasecurvelpf import PhaseCurveLPF
from pytransit.lpf.tess.tessttvlpf import TESSTTVLPF
from pytransit.lpf.ttvlpf import TTVLPF

SIGMA = array([5e-4, 1e-3])
NLC, NPT = 4, 60


class LogisticLPF(BaseLPF):
    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(LogisticLogLikelihood(self))


class CeleriteLPF(BaseLPF):
    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(CeleriteLogLikelihood(self))


class CeleritePerNoiseBlockLPF(BaseLPF):
    def _init_lnlikelihood(self):
        for i in range(self.n_noise_blocks):
            self._add_lnlikelihood_model(CeleriteLogLikelihood(self, name=f'gp{i}', noise_ids=[i]))


class FixedCeleriteLPF(BaseLPF):
    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(CeleriteLogLikelihood(self, fixed_hps=[-6.0, -2.0, -3.3]))


class MultiCeleriteLPF(BaseLPF):
    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(MultiCeleriteLogLikelihood(self))


class FixedMultiCeleriteLPF(BaseLPF):
    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(MultiCeleriteLogLikelihood(self, fixed_hps=[-6.0, -2.0]))


class FrozenCeleriteLPF(BaseLPF):
    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(FrozenMultiCeleriteLogLikelihood(self))


class LinearBaselineLPF(BaseLPF):
    def _init_baseline(self):
        self._add_baseline_model(LinearModelBaseline(self))


class LSTSQBaselineLPF(BaseLPF):
    def _init_baseline(self):
        self.lstsq_baseline = LSTSQBaseline(self)

    def flux_model(self, pv):
        fmod = self.transit_model(pv)
        return fmod * self.lstsq_baseline(fmod)


class LegendreBaselineLPF(LegendreBaseline, BaseLPF):
    def __init__(self, *args, **kwargs):
        LegendreBaseline.__init__(self, 2)
        BaseLPF.__init__(self, *args, **kwargs)


class SimpleTESSTTVLPF(TESSTTVLPF):
    """`TESSTTVLPF` with the data given directly instead of read from the TESS files."""
    __init__ = BaseLPF.__init__
    _init_lnlikelihood = BaseLPF._init_lnlikelihood


CLASSES = {'white noise': BaseLPF, 'logistic': LogisticLPF, 'celerite': CeleriteLPF,
           'celerite per noise block': CeleritePerNoiseBlockLPF, 'fixed celerite': FixedCeleriteLPF,
           'multi celerite': MultiCeleriteLPF, 'fixed multi celerite': FixedMultiCeleriteLPF,
           'frozen celerite': FrozenCeleriteLPF, 'linear baseline': LinearBaselineLPF,
           'least-squares baseline': LSTSQBaselineLPF, 'legendre baseline': LegendreBaselineLPF,
           'ttv': lambda name, *args, **kwargs: TTVLPF(name, 0.0, 1.0, *args, **kwargs),
           'tess ttv': SimpleTESSTTVLPF, 'phase curve': PhaseCurveLPF, 'eclipse': EclipseLPF}


@pytest.fixture(scope='module')
def clcontext():
    cl = pytest.importorskip('pyopencl')
    try:
        ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
    except Exception as e:  # noqa: BLE001 - no usable OpenCL runtime
        pytest.skip(f'No OpenCL device available: {e}')
    return dict(cl_ctx=ctx, cl_queue=cl.CommandQueue(ctx))


@pytest.fixture(params=[*CLASSES, 'opencl', 'opencl ttv'])
def create(request):
    """A function that creates the log posterior function from its data."""
    if 'opencl' not in request.param:
        if 'celerite' in request.param or request.param == 'eclipse':
            pytest.importorskip('celerite')
        return lambda *args, **kwargs: CLASSES[request.param]('test', *args, **kwargs)
    ctx = request.getfixturevalue('clcontext')
    from pytransit.lpf.ocllpf import OCLBaseLPF
    from pytransit.lpf.oclttvlpf import OCLTTVLPF
    if request.param == 'opencl':
        return lambda *args, **kwargs: OCLBaseLPF('test', *args, **kwargs, **ctx)

    def opencl_ttv(*args, covariates, errors, **kwargs):
        return OCLTTVLPF('test', 0.0, 1.0, *args, **kwargs, **ctx)
    return opencl_ttv


def make_data():
    """Four light curves with different lengths, noise levels, supersampling rates, and covariates."""
    rng = default_rng(0)
    times = [linspace(-0.1, 0.1, NPT + 3 * i) + 3.0 * i for i in range(NLC)]
    noise_ids = array([0, 1, 1, 0])
    return dict(times=times, fluxes=[1.0 + rng.normal(0.0, SIGMA[n], t.size) for t, n in zip(times, noise_ids)],
                errors=[0.0 * t + 1e-3 for t in times], pbids=[0, 0, 0, 0], wnids=noise_ids,
                covariates=[stack([t - t.mean(), sin(50.0 * t) + rng.normal(0.0, 0.1, t.size)], 1) for t in times],
                nsamples=[1, 2, 3, 4], exptimes=[0.0, 0.01, 0.02, 0.03])


def recreate(create, lpf):
    """Create the log posterior function from the current data of another one."""
    return create(['a'], times=lpf.times, fluxes=lpf.fluxes, errors=lpf.errors, pbids=lpf.pbids, wnids=lpf.noise_ids,
                  covariates=lpf.covariates, nsamples=lpf.nsamples, exptimes=lpf.exptimes)


def assert_equal_lpfs(lpf, reference):
    assert lpf.ps.names == reference.ps.names
    seed(3)
    pv = reference.ps.sample_from_prior(3)
    flux, lnlike = array(reference.flux_model(pv)), array(reference.lnlikelihood(pv))
    assert flux.shape == (3, lpf.timea.size) and isfinite(lnlike).all()
    assert abs(lpf.flux_model(pv) - flux).max() < 1e-12
    assert lpf.lnlikelihood(pv) == pytest.approx(lnlike, rel=1e-9)
    assert lpf.lnlikelihood(pv[0]) == pytest.approx(lnlike[0], rel=1e-6)


class Optimiser:
    def __init__(self, minimum_location):
        self.minimum_location = minimum_location


def test_remove_outliers(create):
    data = make_data()
    data['fluxes'][0][[5, 50]] = 1.2
    data['fluxes'][2][20] = 0.8
    lpf = create(['a'], **data)
    seed(0)
    pv = lpf.ps.sample_from_prior(3)
    lpf.lnlikelihood(pv)
    for i, name in enumerate(lpf.ps.names):     # The outliers cannot be found with a large phase curve signal
        if name.startswith(('aev_', 'adb_', 'ag_')):
            pv[0, i] = 1e-6
        elif name.startswith('log10_te'):
            pv[0, i] = -6.0
    lpf.de = Optimiser(pv[0])
    lpf.remove_outliers()
    assert lpf.timea.size < sum(t.size for t in data['times']) and lpf.ofluxa.max() < 1.1
    assert_equal_lpfs(lpf, recreate(create, lpf))


@pytest.mark.parametrize('removed', [[1], [0, 3], 2, array([1, 2])], ids=str)
def test_remove_transits(create, removed):
    data = make_data()
    lpf = create(['a'], **data)
    seed(0)
    lpf.lnlikelihood(lpf.ps.sample_from_prior(3))
    lpf.remove_transits(removed)
    kept = [i for i in range(NLC) if i not in array(removed).ravel()]
    assert lpf.nlc == len(kept)
    assert all(array_equal(t, data['times'][i]) for t, i in zip(lpf.times, kept))
    assert list(lpf.nsamples) == [data['nsamples'][i] for i in kept]
    assert_equal_lpfs(lpf, recreate(create, lpf))


class TestRemoveTransits:
    @staticmethod
    def lpf(cls=BaseLPF, passbands=('a',), **kwargs):
        return cls('test', passbands, **{**make_data(), **kwargs})

    def test_priors_are_kept(self):
        """The priors stay, except for a block of parameters that changes with the light curves."""
        lpf = self.lpf(LinearBaselineLPF)
        lpf.set_prior('p', 'NP', 3.0, 1e-4)
        lpf.set_prior('wn_loge_0', 'NP', -3.0, 0.1)
        lpf.ps[lpf._start_lm].prior = 'baseline prior'
        lpf.remove_transits([1])
        assert lpf.ps[1].prior.mean == 3.0
        assert lpf.ps[lpf._start_wn].prior.mean == -3.0
        assert lpf.ps[lpf._start_lm].prior != 'baseline prior'

    def test_additional_priors_are_kept(self):
        lpf = self.lpf()
        lpf.add_prior(lambda pv: 7.0)
        lpf.remove_transits([1])
        assert lpf.additional_priors(lpf.ps.sample_from_prior(1)) == 7.0

    def test_optimiser_and_sampler_are_discarded(self):
        lpf = self.lpf()
        lpf.optimize_global(5, 20, plot_convergence=False, use_tqdm=False)
        lpf.remove_transits([1])
        assert lpf.de is None and lpf.sampler is None
        lpf.optimize_global(5, 20, plot_convergence=False, use_tqdm=False)

    @pytest.mark.parametrize('removed,pbids', [([1], [0, 1, 0, 0]), ([0, 1, 2, 3], [0, 1, 0, 0])])
    def test_removing_all_the_data_of_a_passband_raises(self, removed, pbids):
        lpf = self.lpf(passbands=('a', 'b'), pbids=pbids)
        names, size = lpf.ps.names, lpf.timea.size
        with pytest.raises(ValueError, match='passband'):
            lpf.remove_transits(removed)
        assert lpf.ps.names == names and lpf.timea.size == size
        assert isfinite(lpf.lnlikelihood(lpf.ps.sample_from_prior(2))).all()


@pytest.mark.parametrize('noise_ids', [[0, 0, 0], [0, 1, 0]])
def test_remove_outliers_updates_the_likelihood(noise_ids):
    rng = default_rng(0)
    times = [linspace(-0.1, 0.1, 200) + 3.0 * i for i in range(3)]
    fluxes = [1.0 + rng.normal(0.0, SIGMA[i], 200) for i in noise_ids]
    fluxes[0][[5, 50]] = 1.05
    lpf = BaseLPF('test', ['a'], times=times, fluxes=fluxes, wnids=noise_ids)
    lpf.set_prior('p', 'NP', 3.0, 1e-5)
    seed(0)
    pv = lpf.ps.sample_from_prior(2)
    pv[:, lpf._sl_wn] = log10(SIGMA[:lpf.n_noise_blocks])

    def reference():
        sigma = SIGMA[array(noise_ids)][lpf.lcids]
        return (-log(sigma) - 0.5 * log(2 * pi) - 0.5 * ((lpf.ofluxa - lpf.flux_model(pv)) / sigma) ** 2).sum(1)

    assert lpf.lnlikelihood(pv) == pytest.approx(reference(), rel=1e-10)

    class Optimiser:
        minimum_location = pv[0]

    lpf.de = Optimiser()
    lpf.remove_outliers()
    assert lpf.timea.size < 600 and lpf.ofluxa.max() < 1.04
    assert lpf.lnlikelihood(pv) == pytest.approx(reference(), rel=1e-10)
