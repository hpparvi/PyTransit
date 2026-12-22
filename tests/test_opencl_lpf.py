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
"""The OpenCL log posterior functions must agree with a double precision calculation with the Numba models."""
import warnings

import pytest
from astropy.utils.exceptions import AstropyDeprecationWarning
from numpy import (abs as npabs, arange, array, concatenate, full, inf, isfinite, linspace, log, log10, nan, pi, sqrt,
                   zeros)
from numpy.random import default_rng, seed

from pytransit import BaseLPF, QuadraticModel
from pytransit.lpf.baselines.legendrebaseline import lbaseline
from pytransit.orbits.orbits_py import as_from_rhop, i_from_ba

cl = pytest.importorskip('pyopencl')

from pytransit.lpf.ocllpf import OCLBaseLPF              # noqa: E402
from pytransit.lpf.oclttvlpf import OCLTTVLPF            # noqa: E402
from pytransit.lpf.tessoclttvlpf import TESSCLTTVLPF     # noqa: E402

PERIOD, RHO, B, K2, SIGMA = 3.0, 1.4, 0.3, 0.01, 5e-4
Q = array([0.4, 0.3, 0.25, 0.35])
TTVS = array([0.0, 0.01, -0.01, 0.004])
NLC = TTVS.size
SMA = as_from_rhop(RHO, PERIOD)
INC = i_from_ba(B, SMA)


@pytest.fixture(scope='module')
def clenv():
    try:
        device = cl.get_platforms()[0].get_devices()[0]
    except Exception as e:  # noqa: BLE001 - no usable OpenCL runtime
        pytest.skip(f'No OpenCL device available: {e}')
    ctx = cl.Context([device])
    return dict(cl_ctx=ctx, cl_queue=cl.CommandQueue(ctx))


def map_q(q):
    return array([2.0 * sqrt(q[0]) * q[1], sqrt(q[0]) * (1.0 - 2.0 * q[1])])


def transit(time, tc, q=Q[:2], **data):
    tm = QuadraticModel(interpolate=False)
    tm.set_data(time, **data)
    return tm.evaluate(sqrt(K2), map_q(q), tc, PERIOD, SMA, INC)


def observations(t0, ttvs=zeros(NLC), npt=200):
    """Four transits with a zero epoch t0, and with white noise."""
    rng = default_rng(0)
    times = [t0 + PERIOD * i + linspace(-0.12, 0.12, npt) for i in range(NLC)]
    return times, [transit(t, t0 + PERIOD * i + ttvs[i]) + rng.normal(0.0, SIGMA, npt) for i, t in enumerate(times)]


def normal_lnlike(observed, model, sigma):
    return (-log(sigma) - 0.5 * log(2 * pi) - 0.5 * ((observed - model) / sigma) ** 2).sum()


# The parameters for zero epochs from zero to a Julian date: single precision cannot resolve the latter on its own.
ZERO_EPOCHS = [0.0, 1500.0, 2459000.0]


class TestOCLBaseLPF:
    @staticmethod
    def lpfs(clenv, t0=0.0, npb=1, **kwargs):
        times, fluxes = observations(t0)
        pbids = [i % npb for i in range(NLC)]
        args = dict(passbands=['a', 'b'][:npb], times=times, fluxes=fluxes, pbids=pbids, **kwargs)
        numba = BaseLPF('numba', tref=t0, **args)
        return OCLBaseLPF('opencl', **args, **clenv), numba

    @staticmethod
    def population(lpf, t0, npv=5):
        rng = default_rng(1)
        pv = zeros((npv, len(lpf.ps)))
        pv[:, :5] = t0, PERIOD, RHO, B, K2
        pv[:, lpf._sl_ld] = Q[:2 * lpf.npb]
        pv[:, lpf._sl_wn] = log10(SIGMA)
        pv[1:, 0] += rng.normal(0.0, 1e-3, npv - 1)
        pv[1:, 2] += rng.normal(0.0, 1e-1, npv - 1)
        pv[1:, 4] += rng.normal(0.0, 1e-3, npv - 1)
        pv[1:, lpf._sl_wn] += rng.normal(0.0, 0.1, (npv - 1, lpf.n_noise_blocks))
        return pv

    @pytest.mark.parametrize('t0', ZERO_EPOCHS)
    @pytest.mark.parametrize('npb', [1, 2])
    def test_flux_and_likelihood(self, clenv, t0, npb):
        ocl, numba = self.lpfs(clenv, t0, npb, wnids=[0, 0, 1, 1], nsamples=[1, 3, 1, 3], exptimes=[0.0, 0.02, 0.0, 0.02])
        pv = self.population(ocl, t0)
        flux = ocl.flux_model(pv)
        assert flux.shape == (5, NLC * 200) and flux.min() < 0.995
        assert npabs(flux - numba.flux_model(pv)).max() < 2e-5
        assert npabs(ocl.lnlikelihood(pv) - numba.lnlikelihood(pv)).max() < 0.2
        assert npabs(ocl.lnposterior(pv) - numba.lnposterior(pv)).max() < 0.2

    def test_single_parameter_vector(self, clenv):
        ocl, numba = self.lpfs(clenv)
        pv = self.population(ocl, 0.0)
        assert ocl.lnposterior(pv[0]) == pytest.approx(numba.lnposterior(pv[0]), abs=0.1)
        assert ocl.lnposterior(pv)[3] == pytest.approx(numba.lnposterior(pv[3]), abs=0.1)

    def test_chunked_likelihood(self, clenv):
        times, fluxes = observations(0.0)
        args = dict(passbands=['a'], times=times, fluxes=fluxes, **clenv)
        whole, chunked = OCLBaseLPF('a', **args), OCLBaseLPF('b', cl_lnl_chunks=7, **args)
        pv = self.population(whole, 0.0)
        assert npabs(whole.lnlikelihood(pv) - chunked.lnlikelihood(pv)).max() < 1e-2

    def test_invalid_parameter_vector(self, clenv):
        ocl, _ = self.lpfs(clenv)
        pv = self.population(ocl, 0.0)
        reference = ocl.lnposterior(pv)
        pv[2, 0] = nan
        lnp = ocl.lnposterior(pv)
        assert lnp[2] == -inf
        assert (lnp[[0, 1, 3, 4]] == reference[[0, 1, 3, 4]]).all()

    def test_without_an_opencl_context(self, clenv, monkeypatch):
        """Without a context the transit model creates one, and the likelihood must share it."""
        monkeypatch.setenv('PYOPENCL_CTX', '0')
        times, fluxes = observations(0.0)
        lpf = OCLBaseLPF('test', ['a'], times=times, fluxes=fluxes)
        assert lpf.cl_ctx is lpf.tm.ctx and lpf.cl_queue is lpf.tm.queue
        assert isfinite(lpf.lnlikelihood(self.population(lpf, 0.0))).all()

    def test_does_not_use_deprecated_methods(self, clenv):
        ocl, _ = self.lpfs(clenv)
        with warnings.catch_warnings():
            warnings.simplefilter('error', AstropyDeprecationWarning)
            ocl.lnposterior(self.population(ocl, 0.0))

    def test_optimisation(self, clenv):
        ocl, _ = self.lpfs(clenv)
        ocl.set_prior('p', 'NP', PERIOD, 1e-5)
        ocl.set_prior('tc', 'NP', 0.0, 1e-2)
        seed(0)
        ocl.optimize_global(200, 50, plot_convergence=False, use_tqdm=False)
        pv = self.population(ocl, 0.0)[0]
        assert ocl.de.minimum_value == ocl.de.minimum_value and ocl.lnposterior(ocl.de.minimum_location) > ocl.lnposterior(pv) - 10


class TestOCLTTVLPF:
    @staticmethod
    def lpf(clenv, t0=0.0, **kwargs):
        times, fluxes = observations(t0, TTVS)
        return OCLTTVLPF('test', t0, PERIOD, kwargs.pop('passbands', ['a']), times=times, fluxes=fluxes, **kwargs, **clenv)

    @staticmethod
    def parameters(lpf, t0, npv=3):
        pv = zeros((npv, len(lpf.ps)))
        pv[:, :2] = RHO, B
        pv[:, lpf._sl_tc] = t0 + PERIOD * arange(NLC) + TTVS
        pv[:, lpf._pid_k2[0]] = K2
        pv[:, lpf._sl_ld] = Q[:2 * lpf.npb]
        pv[:, lpf._sl_wn] = log10(SIGMA)
        pv[1:, lpf._sl_tc] += 0.002
        pv[2:, lpf._sl_wn] += 0.1
        return pv

    @staticmethod
    def reference(lpf, pv):
        """The fluxes and log likelihoods calculated one light curve at a time with the Numba model."""
        flux = array([concatenate([transit(t, tc, p[lpf._sl_ld][2 * ipb:2 * ipb + 2], nsamples=[int(ns)], exptimes=[et])
                                   for t, tc, ipb, ns, et in zip(lpf.times, p[lpf._sl_tc], lpf.pbids, lpf.nsamples, lpf.exptimes)])
                      for p in pv])
        sigma = 10 ** pv[:, lpf._sl_wn][:, lpf.noise_ids[lpf.lcids]]
        return flux, array([normal_lnlike(lpf.ofluxa, f, s) for f, s in zip(flux, sigma)])

    @pytest.mark.parametrize('t0', ZERO_EPOCHS)
    def test_flux_and_likelihood(self, clenv, t0):
        lpf = self.lpf(clenv, t0, passbands=['a', 'b'], pbids=[0, 1, 0, 1], wnids=[0, 1, 1, 0], nsamples=[1, 3, 1, 3],
                       exptimes=[0.0, 0.02, 0.0, 0.02])
        pv = self.parameters(lpf, t0)
        flux, lnlike = self.reference(lpf, pv)
        assert lpf.transit_model(pv, copy=True).shape == lpf.flux_model(pv).shape == flux.shape
        assert npabs(lpf.flux_model(pv) - flux).max() < 2e-5
        assert npabs(lpf.lnlikelihood(pv) - lnlike).max() < 0.2

    def test_default_arguments(self, clenv, monkeypatch):
        monkeypatch.setenv('PYOPENCL_CTX', '0')
        lpf = self.lpf({})
        pv = self.parameters(lpf, 0.0)
        assert npabs(lpf.lnlikelihood(pv) - self.reference(lpf, pv)[1]).max() < 0.2

    def test_does_not_use_deprecated_methods(self, clenv):
        lpf = self.lpf(clenv)
        with warnings.catch_warnings():
            warnings.simplefilter('error', AstropyDeprecationWarning)
            lpf.lnposterior(self.parameters(lpf, 0.0))

    def test_optimize_times(self, clenv):
        """Narrowing the data must update the data the likelihood uses, and keep the supersampling."""
        lpf = self.lpf(clenv, wnids=[0, 1, 1, 0], nsamples=[1, 3, 1, 3], exptimes=[0.0, 0.02, 0.0, 0.02])
        pv = self.parameters(lpf, 0.0)
        lpf.lnlikelihood(pv)
        lpf.optimize_times(3.0)
        assert lpf.timea.size < NLC * 200 and list(lpf.nsamples) == [1, 3, 1, 3]
        flux, lnlike = self.reference(lpf, pv)
        assert npabs(lpf.flux_model(pv) - flux).max() < 2e-5
        assert npabs(lpf.lnlikelihood(pv) - lnlike).max() < 0.2

    def test_sampling_recovers_the_transit_centres(self, clenv):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.pyplot import close
        t0 = 1500.0
        lpf = self.lpf(clenv, t0)
        for i, epoch in enumerate(lpf.epoch):
            lpf.set_prior(f'tc_{epoch}', 'NP', t0 + PERIOD * i, 0.02)
        seed(0)
        lpf.optimize_global(300, 50, plot_convergence=False, use_tqdm=False)
        lpf.sample_mcmc(300, thin=5, repeats=1, use_tqdm=False, leave=False)
        samples = lpf.posterior_samples(20, derived_parameters=False).iloc[:, lpf._sl_tc]
        error = samples.median().values - (t0 + PERIOD * arange(NLC) + TTVS)
        assert (npabs(error) < 5 * samples.std().values).all() and samples.std().max() < 1e-3
        assert lpf.posterior_period() == pytest.approx(PERIOD, abs=0.02)
        lpf.plot_ttvs()
        lpf.plot_transits()
        close('all')


class TestTESSCLTTVLPF:
    T0, BJDREF = 1500.3, 2457000

    @pytest.fixture()
    def lpf(self, clenv, tmp_path):
        from astropy.table import Table
        time = self.T0 + arange(-0.5, 9.5, 0.00139)
        flux = 1e4 * (transit(time, self.T0, nsamples=[10], exptimes=[0.00139]) + default_rng(0).normal(0, SIGMA, time.size))
        table = Table(dict(TIME=time, SAP_FLUX=flux, PDCSAP_FLUX=flux))
        table.meta['BJDREFI'] = self.BJDREF
        table.write(tmp_path / 'tess.fits')
        return TESSCLTTVLPF('test', tmp_path / 'tess.fits', self.BJDREF + self.T0, PERIOD,
                            ctx=clenv['cl_ctx'], queue=clenv['cl_queue'])

    def parameters(self, lpf):
        pv = zeros((2, len(lpf.ps)))
        pv[:, :2] = RHO, B
        pv[:, lpf._sl_tc] = self.T0 + PERIOD * lpf.epoch
        pv[:, lpf._pid_k2[0]] = K2
        pv[:, lpf._sl_ld] = Q[:2]
        pv[:, lpf._sl_wn] = log10(SIGMA)
        pv[:, lpf._sl_bl] = [1.0, 0.001, 0.002] * lpf.nlc
        pv[1, lpf._start_tc] += 0.003
        return pv

    @staticmethod
    def reference(lpf, pv):
        flux = []
        for t, tc in zip(lpf.times, pv[lpf._sl_tc]):
            x = (t - t.mean()) / (t.max() - t.min())
            flux.append(transit(t, tc, nsamples=[10], exptimes=[0.00139]) * (1.0 + 0.001 * x + 0.002 * 0.5 * (3 * x ** 2 - 1)))
        flux = concatenate(flux)
        return flux, normal_lnlike(lpf.ofluxa, flux, SIGMA)

    @pytest.mark.parametrize('narrow', [False, True])
    def test_flux_and_likelihood(self, lpf, narrow):
        assert lpf.nlc == 4
        pv = self.parameters(lpf)
        if narrow:
            lpf.optimize_times(5.0)
        flux, lnlike = lpf.flux_model(pv), lpf.lnlikelihood(pv)
        for ipv in range(2):
            reference = self.reference(lpf, pv[ipv])
            assert npabs(flux[ipv] - reference[0]).max() < 2e-5
            assert abs(lnlike[ipv] - reference[1]) < 0.3
        assert isfinite(lpf.lnposterior(lpf.create_pv_population(10))).any()


@pytest.mark.parametrize('degree', [0, 1, 3])
def test_legendre_baseline_stays_within_its_arrays(degree):
    """Run without compiling, because a compiled function does not check the array bounds."""
    x = linspace(-0.5, 0.5, 7)
    pv = array([[1.0, 0.1, 0.2, 0.3][:degree + 1]])
    legendre = [full(7, 1.0), x, 0.5 * (3 * x ** 2 - 1), 0.5 * (5 * x ** 3 - 3 * x)]
    bl = lbaseline.py_func(x, zeros(7, int), pv, array([degree]), array([0]))
    assert npabs(bl[0] - sum(c * l for c, l in zip(pv[0], legendre))).max() < 1e-14
