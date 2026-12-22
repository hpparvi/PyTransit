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
"""The likelihood must follow the data when the data of a log posterior function change."""
from numpy import array, linspace, log, log10, pi
from numpy.random import default_rng, seed

import pytest

from pytransit import BaseLPF

SIGMA = array([5e-4, 1e-3])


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
