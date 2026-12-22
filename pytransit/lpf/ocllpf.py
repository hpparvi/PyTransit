#  PyTransit: fast and easy exoplanet transit modelling in Python.
#  Copyright (C) 2010-2019  Hannu Parviainen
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


from numpy import atleast_2d, full, ndarray, sqrt, zeros

from .loglikelihood.clloglikelihood import CLLogLikelihood
from ..models.ma_quadratic_cl import QuadraticModelCL
from ..orbits.orbits_py import as_from_rhop, i_from_ba
from .lpf import BaseLPF, map_ldc


class OCLBaseLPF(BaseLPF):
    """`BaseLPF` with the transit model and the white noise log likelihood evaluated with OpenCL.

    The device works in single precision, which cannot resolve a Julian date to better than hours. The times are
    therefore given to the device relative to the reference times from `_reference_times`. This does not affect the
    parameters: the zero epoch has the same time system as the data.
    """
    def __init__(self, target: str, passbands: list, times: list = None, fluxes: list = None, errors: list = None,
                 pbids: list = None, covariates: list = None, nsamples: tuple = 1, exptimes: tuple = 0.0,
                 wnids: list = None,
                 klims: tuple = (0.01, 0.75), nk: int = 512, nz: int = 512, cl_ctx=None, cl_queue=None, init_data=True,
                 cl_lnl_chunks: int = 1):

        tm = QuadraticModelCL(klims=klims, nk=nk, nz=nz, cl_ctx=cl_ctx, cl_queue=cl_queue)
        self.cl_ctx = tm.ctx
        self.cl_queue = tm.queue
        self.cl_lnl_chunks = cl_lnl_chunks

        super().__init__(target, passbands, times, fluxes, errors, pbids, covariates, wnids, tm, nsamples, exptimes,
                         init_data=init_data)

    def _init_data(self, *args, **kwargs):
        super()._init_data(*args, **kwargs)
        self._time_refs = self._reference_times()
        self.tm.set_data(self.timea - self._time_refs[self.lcids], self.lcids, self.pbids, self.nsamples, self.exptimes)

    def _reference_times(self) -> ndarray:
        """The time subtracted from the times of each light curve before they are given to the device."""
        return full(self.nlc, self.timea.mean())

    def _init_lnlikelihood(self):
        self._add_lnlikelihood_model(CLLogLikelihood(self, cl_lnl_chunks=self.cl_lnl_chunks))

    def transit_model(self, pvp, copy=False):
        pvp = atleast_2d(pvp)
        pvp_t = zeros([pvp.shape[0], 7])                     # k t0 p a i e w
        pvp_t[:, 0] = sqrt(pvp[:, self._pid_k2[0]])          # Radius ratio
        pvp_t[:, 1] = pvp[:, 0] - self._time_refs[0]         # Transit centre
        pvp_t[:, 2] = pvp[:, 1]                              # Orbital period
        pvp_t[:, 3] = a = as_from_rhop(pvp[:, 2], pvp[:, 1])
        pvp_t[:, 4] = i_from_ba(pvp[:, 3], a)
        flux = self.tm._evaluate_pv(pvp_t, map_ldc(pvp[:, self._sl_ld]), copy=copy)
        return flux if copy else None

    def flux_model(self, pvp):
        return self.transit_model(pvp, copy=True).astype('d')

    def lnlikelihood(self, pvp):
        """Log likelihood for a 1D or 2D array of model parameters.

        Parameters
        ----------
        pvp: ndarray
            Either a 1D parameter vector or a 2D parameter array.

        Returns
        -------
            Log likelihood for the given parameter vector(s).
        """
        pvp = atleast_2d(pvp)
        self.transit_model(pvp, copy=False)
        return self._lnlikelihood_models[0](pvp)
