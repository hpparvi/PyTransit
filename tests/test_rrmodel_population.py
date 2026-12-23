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

"""Population evaluation must accept every documented argument form and give the same answer."""

import pytest
from numba import njit
from numpy import pi, linspace, full, tile, ones, zeros, abs, isfinite, isnan, array
from numpy.random import default_rng

from pytransit import RoadRunnerModel

TIMES = linspace(-0.08, 0.08, 300)
LDC = [0.3, 0.1]
NPV = 10


class TestPopulationArgumentForms:
    def _model(self):
        tm = RoadRunnerModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        return tm

    def test_scalar_eccentricity_defaults_match_explicit_arrays(self):
        tm = self._model()
        ks, o = full((NPV, 1), 0.1), ones(NPV)
        explicit = tm.evaluate(ks, tile(LDC, (NPV, 1)), zeros((NPV, 1)), 4 * o, 13 * o, 0.49 * pi * o,
                               e=zeros(NPV), w=zeros(NPV))
        defaults = tm.evaluate(ks, tile(LDC, (NPV, 1)), zeros((NPV, 1)), 4 * o, 13 * o, 0.49 * pi * o)
        assert isfinite(defaults).all()
        assert abs(defaults - explicit).max() == 0.0

    def test_one_dimensional_t0_matches_two_dimensional(self):
        tm = self._model()
        ks, o = full((NPV, 1), 0.1), ones(NPV)
        t0s = linspace(-0.002, 0.002, NPV)
        two_d = tm.evaluate(ks, tile(LDC, (NPV, 1)), t0s.reshape((NPV, 1)), 4 * o, 13 * o, 0.49 * pi * o,
                            e=zeros(NPV), w=zeros(NPV))
        one_d = tm.evaluate(ks, tile(LDC, (NPV, 1)), t0s, 4 * o, 13 * o, 0.49 * pi * o,
                            e=zeros(NPV), w=zeros(NPV))
        assert abs(one_d - two_d).max() == 0.0

    def test_population_rows_match_scalar_evaluations(self):
        """Every row of a population must equal the same parameters evaluated alone."""
        tm = self._model()
        ks = linspace(0.08, 0.12, NPV)
        t0s = linspace(-0.002, 0.002, NPV)
        o = ones(NPV)
        batch = tm.evaluate(ks.reshape((NPV, 1)), tile(LDC, (NPV, 1)), t0s, 4 * o, 13 * o, 0.49 * pi * o)
        for j in range(NPV):
            single = tm.evaluate(ks[j], LDC, t0s[j], 4.0, 13.0, 0.49 * pi)
            assert abs(batch[j] - single).max() < 1e-12


class TestOtherModelsShareTheFix:
    def test_transmission_spectroscopy_model(self):
        from pytransit import TSModel
        tm = TSModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        npb, o = 3, ones(NPV)
        ks = full((NPV, npb), 0.1); ldc = tile(LDC, (NPV, npb, 1))
        explicit = tm.evaluate(ks, ldc, zeros(NPV), 4 * o, 13 * o, 0.49 * pi * o, e=zeros(NPV), w=zeros(NPV))
        defaults = tm.evaluate(ks, ldc, zeros(NPV), 4 * o, 13 * o, 0.49 * pi * o)
        assert isfinite(defaults).all()
        assert abs(defaults - explicit).max() == 0.0

    def test_oblate_planet_model(self):
        from pytransit import OblatePlanetModel
        tm = OblatePlanetModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        ks, o = full((NPV, 1), 0.1), ones(NPV)
        explicit = tm.evaluate(ks, 0.05 * o, 0.3 * o, tile(LDC, (NPV, 1)), zeros(NPV), 4 * o, 13 * o, 0.49 * pi * o,
                               e=zeros(NPV), w=zeros(NPV))
        defaults = tm.evaluate(ks, 0.05 * o, 0.3 * o, tile(LDC, (NPV, 1)), zeros(NPV), 4 * o, 13 * o, 0.49 * pi * o)
        assert isfinite(defaults).all()
        assert abs(defaults - explicit).max() == 0.0


class TestPassbandDependentRadiusRatios:
    """The mean intensity table of each passband must be built with that passband's radius ratio."""
    KS = [0.114, 0.100]

    def _split_data(self):
        half = TIMES.size // 2
        lcids = zeros(TIMES.size, int)
        lcids[half:] = 1
        return lcids, [0, 1], [slice(0, half), slice(half, None)]

    def test_roadrunner_model(self):
        lcids, pbids, slices = self._split_data()
        tm = RoadRunnerModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES, lcids, pbids)
        ks = tile(self.KS, (NPV, 1))
        o = ones(NPV)
        batch = tm.evaluate(ks, tile(LDC, (NPV, 2)), zeros(NPV), 4 * o, 13 * o, 0.49 * pi * o)
        for ipb, sl in enumerate(slices):
            single = RoadRunnerModel('quadratic', small_planet_limit=0.0)
            single.set_data(TIMES[sl])
            ref = single.evaluate(self.KS[ipb], LDC, 0.0, 4.0, 13.0, 0.49 * pi)
            assert abs(batch[0, sl] - ref).max() < 1e-12

    def test_oblate_planet_model(self):
        from pytransit import OblatePlanetModel
        lcids, pbids, slices = self._split_data()
        tm = OblatePlanetModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES, lcids, pbids)
        ks = tile(self.KS, (NPV, 1))
        o = ones(NPV)
        batch = tm.evaluate(ks, 0.05 * o, 0.3 * o, tile(LDC, (NPV, 2)), zeros(NPV), 4 * o, 13 * o, 0.49 * pi * o)
        for ipb, sl in enumerate(slices):
            single = OblatePlanetModel('quadratic', small_planet_limit=0.0)
            single.set_data(TIMES[sl])
            ref = single.evaluate(self.KS[ipb], 0.05, 0.3, LDC, 0.0, 4.0, 13.0, 0.49 * pi)
            assert abs(batch[0, sl] - ref).max() < 1e-12


class TestInvalidRadiusRatios:
    """A radius ratio outside (0, 1] marks the parameter vector invalid instead of raising."""
    BAD = [float('nan'), 0.0, -0.01, 1.5]

    def test_roadrunner_model_population(self):
        lcids = zeros(TIMES.size, int)
        lcids[TIMES.size // 2:] = 1
        tm = RoadRunnerModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES, lcids, [0, 1])
        npv = len(self.BAD) + 1
        ks = full((npv, 1), 0.1)
        ks[1:, 0] = self.BAD
        o = ones(npv)
        flux = tm.evaluate(ks, tile(LDC, (npv, 2)), zeros(npv), 4 * o, 13 * o, 0.49 * pi * o)
        assert isfinite(flux[0]).all()
        assert isnan(flux[1:]).all()

    def test_roadrunner_model_single(self):
        tm = RoadRunnerModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        assert isfinite(tm.evaluate(0.1, LDC, 0.0, 4.0, 13.0, 0.49 * pi)).all()
        for k in self.BAD:
            assert isnan(tm.evaluate(k, LDC, 0.0, 4.0, 13.0, 0.49 * pi)).all()

    def test_transmission_spectroscopy_model(self):
        from pytransit import TSModel
        tm = TSModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        npv, npb = len(self.BAD) + 1, 3
        ks = full((npv, npb), 0.1)
        ks[1:, 1] = self.BAD
        o = ones(npv)
        flux = tm.evaluate(ks, tile(LDC, (npv, npb, 1)), zeros(npv), 4 * o, 13 * o, 0.49 * pi * o)
        assert isfinite(flux[0]).all()
        assert isnan(flux[1:]).all()

    def test_oblate_planet_model(self):
        from pytransit import OblatePlanetModel
        tm = OblatePlanetModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        npv = len(self.BAD) + 1
        ks = full((npv, 1), 0.1)
        ks[1:, 0] = self.BAD
        o = ones(npv)
        flux = tm.evaluate(ks, 0.05 * o, 0.3 * o, tile(LDC, (npv, 1)), zeros(npv), 4 * o, 13 * o, 0.49 * pi * o)
        assert isfinite(flux[0]).all()
        assert isnan(flux[1:]).all()


class TestEvaluationPaths:
    """The scalar fast path, the general path and the parallel kernels must agree."""
    PV = dict(t0=0.01, p=4.0, a=13.0, i=0.49 * pi, e=0.1, w=0.3)

    @pytest.mark.parametrize('ldmodel,ldc', [('quadratic', [0.3, 0.1]), ('power-2', [0.6, 0.5]),
                                             ('nonlinear', [0.5, -0.1, 0.4, -0.1])])
    def test_scalar_fast_path_matches_the_general_path(self, ldmodel, ldc):
        tm = RoadRunnerModel(ldmodel, small_planet_limit=0.0)
        tm.set_data(TIMES)
        fast = tm.evaluate(0.1, ldc, **self.PV)
        # A zero-dimensional array is not a scalar, which sends the call down the general path.
        general = tm.evaluate(0.1, ldc, **{**self.PV, 'p': array(self.PV['p'])})
        assert fast.shape == general.shape == TIMES.shape
        assert abs(fast - general).max() == 0.0

    def test_scalar_fast_path_matches_a_population_row(self):
        tm = RoadRunnerModel('quadratic', small_planet_limit=0.0)
        tm.set_data(TIMES)
        o = ones(NPV)
        batch = tm.evaluate(0.1 * o, tile(LDC, (NPV, 1)), *(self.PV[n] * o for n in ('t0', 'p', 'a', 'i', 'e', 'w')))
        assert abs(batch[0] - tm.evaluate(0.1, LDC, **self.PV)).max() < 1e-12

    def test_callable_without_a_disk_integral_takes_the_general_path(self):
        @njit
        def ld(mu, pv):
            return 1.0 - pv[0] * (1.0 - mu)

        tm = RoadRunnerModel(ld)
        tm.set_data(TIMES)
        ref = RoadRunnerModel('linear')
        ref.set_data(TIMES)
        assert tm._ld_evaluator is None and ref._ld_evaluator is not None
        # The disk integral of the bare callable is a 200-point trapezoid sum
        assert abs(tm.evaluate(0.1, [0.4], **self.PV) - ref.evaluate(0.1, [0.4], **self.PV)).max() < 1e-5

    def test_parallel_matches_serial(self):
        lcids = zeros(TIMES.size, int)
        lcids[TIMES.size // 2:] = 1
        rng = default_rng(1)
        npv = 37
        ks = rng.uniform(0.05, 0.15, (npv, 2))
        ks[3, 0] = -0.1                                   # An invalid vector must stay NaN in both
        args = (ks, rng.uniform(0.1, 0.4, (npv, 4)), rng.normal(0.0, 1e-3, npv), rng.normal(4.0, 1e-3, npv),
                rng.normal(13.0, 0.1, npv), rng.normal(0.49 * pi, 1e-3, npv))
        serial = RoadRunnerModel('quadratic')
        serial.set_data(TIMES, lcids, [0, 1])
        fs = serial.evaluate(*args)
        parallel = RoadRunnerModel('quadratic', nthreads=2)
        parallel.set_data(TIMES, lcids, [0, 1])
        fp = parallel.evaluate(*args)
        assert isnan(fs[3]).all() and isnan(fp[3]).all()
        good = isfinite(fs)
        assert good.sum() == (npv - 1) * TIMES.size
        assert abs(fs[good] - fp[good]).max() == 0.0

    def test_small_table_is_rejected(self):
        with pytest.raises(ValueError, match='at least 12 nodes'):
            RoadRunnerModel(ng=11)


class TestVerySmallRadiusRatios:
    """A radius ratio close to zero is valid, and must not stop the evaluation of the other parameter vectors."""

    @pytest.mark.parametrize('k', [1e-5, 1e-6, 1e-7, 1e-9, 1e-14])
    @pytest.mark.parametrize('model', ['RoadRunnerModel', 'OblatePlanetModel', 'TSModel'])
    def test_flux_is_finite(self, model, k):
        import pytransit
        tm = getattr(pytransit, model)('quadratic', small_planet_limit=None)
        tm.set_data(TIMES)
        shape = (0.1, 0.3) if model == 'OblatePlanetModel' else ()
        single = tm.evaluate(k, *shape, [LDC], 0.0, 4.0, 13.0, 0.49 * pi)
        assert abs(single - 1.0).max() < 2.0 * k ** 2 + 1e-15

        ks = array([[0.1], [k], [0.1]])
        flux = tm.evaluate(ks, *shape, tile(LDC, (3, 1, 1)), zeros(3), full(3, 4.0), 13.0, 0.49 * pi)
        assert isfinite(flux).all()
        assert abs(flux[0] - tm.evaluate(0.1, *shape, [LDC], 0.0, 4.0, 13.0, 0.49 * pi)).max() < 1e-12


class TestZeroEpochShapes:
    """The zero epoch can be shared by the epochs and the parameter vectors, or given for each of them."""
    args = 4.0, 13.0, 0.49 * pi

    @staticmethod
    def _model(name, epids=(0, 1)):
        """A model with one light curve per epoch index."""
        import pytransit
        n = len(epids)
        tm = getattr(pytransit, name)('quadratic')
        tm.set_data(tile(TIMES, n), lcids=array(range(n)).repeat(TIMES.size), pbids=[0] * n, epids=list(epids))
        return tm

    @pytest.fixture(params=['RoadRunnerModel', 'OblatePlanetModel', 'AsymmetricLimbModel'])
    def name(self, request):
        return request.param

    @staticmethod
    def _shape(name):
        return {'RoadRunnerModel': (0.1,), 'OblatePlanetModel': (0.1, 0.1, 0.3), 'AsymmetricLimbModel': (0.1, 0.09, 0.3)}[name]

    def test_scalar_t0_is_shared_by_the_epochs(self, name):
        tm, shape = self._model(name, (0, 1, 2)), self._shape(name)
        expected = tm.evaluate(*shape, LDC, array([[0.01, 0.01, 0.01]]), *self.args)
        for _ in range(20):                      # An out-of-bounds read gives the right answer by chance
            assert abs(tm.evaluate(*shape, LDC, 0.01, *self.args) - expected).max() == 0.0
            assert abs(tm.evaluate(*shape, LDC, array([0.01]), *self.args) - expected).max() == 0.0

    def test_t0_per_parameter_vector_is_shared_by_the_epochs(self, name):
        tm, shape = self._model(name), self._shape(name)
        t0, p = array([0.0, 0.01, 0.02]), full(3, 4.0)
        ldc = tile(LDC, (3, 1, 1))
        expected = tm.evaluate(*shape, ldc, tile(t0.reshape((3, 1)), (1, 2)), p, *self.args[1:]) \
            if name != 'OblatePlanetModel' else \
            tm.evaluate(full((3, 1), 0.1), *shape[1:], ldc, tile(t0.reshape((3, 1)), (1, 2)), p, *self.args[1:])
        if name == 'OblatePlanetModel':
            shape = (full((3, 1), 0.1), *shape[1:])
        assert abs(tm.evaluate(*shape, ldc, t0, p, *self.args[1:]) - expected).max() == 0.0

    def test_scalar_t0_for_a_population(self, name):
        tm, shape = self._model(name), self._shape(name)
        if name == 'OblatePlanetModel':
            shape = (full((3, 1), 0.1), *shape[1:])
        flux = tm.evaluate(*shape, tile(LDC, (3, 1, 1)), 0.01, full(3, 4.0), *self.args[1:])
        single = tm.evaluate(*self._shape(name), LDC, 0.01, *self.args)
        assert abs(flux - single).max() < 1e-12

    def test_too_few_epochs(self, name):
        with pytest.raises(ValueError, match='epoch'):
            self._model(name, (0, 1, 2)).evaluate(*self._shape(name), LDC, array([[0.0, 0.01]]), *self.args)

    @pytest.mark.parametrize('epids', [(0, 0), (0, 1)])
    def test_too_many_epochs(self, name, epids):
        """Extra zero epochs mean missing epoch indices, or a population given with a scalar period."""
        with pytest.raises(ValueError, match='epids'):
            self._model(name, epids).evaluate(*self._shape(name), LDC, array([0.0, 0.01, 0.02]), *self.args)

    def test_epoch_indices_set_directly(self, name):
        """The TTV log posterior functions set the epoch indices after setting the data."""
        tm = self._model(name, (0, 0, 0))
        tm.epids = array([0, 1, 2])
        t0 = array([0.0, 0.01, 0.02])
        expected = self._model(name, (0, 1, 2)).evaluate(*self._shape(name), LDC, t0, *self.args)
        assert abs(tm.evaluate(*self._shape(name), LDC, t0, *self.args) - expected).max() == 0.0
        assert abs(tm.evaluate(*self._shape(name), LDC, 0.01, *self.args) -
                   self._model(name, (0, 0, 0)).evaluate(*self._shape(name), LDC, 0.01, *self.args)).max() == 0.0

    def test_unused_epoch_indices(self, name):
        """The epoch indices set the column of t0, also when some of them are not used."""
        flux = self._model(name, (0, 2)).evaluate(*self._shape(name), LDC, array([[0.0, 9.0, 0.01]]), *self.args)
        expected = self._model(name, (0, 1)).evaluate(*self._shape(name), LDC, array([[0.0, 0.01]]), *self.args)
        assert abs(flux - expected).max() == 0.0

    def test_wrong_number_of_orbital_parameters(self, name):
        shape = (full((3, 1), 0.1), *self._shape(name)[1:]) if name == 'OblatePlanetModel' else self._shape(name)
        with pytest.raises(ValueError, match='a '):
            self._model(name).evaluate(*shape, tile(LDC, (3, 1, 1)), zeros(3), full(3, 4.0), array([13.0, 13.0]),
                                       0.49 * pi)

    def test_too_many_zero_epochs_in_the_transmission_spectroscopy_model(self):
        from pytransit import TSModel
        tm = TSModel('quadratic')
        tm.set_data(TIMES)
        with pytest.raises(ValueError, match='one zero epoch'):
            tm.evaluate(full((1, 2), 0.1), tile(LDC, (2, 1)), array([0.0, 0.01]), *self.args)

    def test_scalar_t0_in_the_transmission_spectroscopy_model(self):
        from pytransit import TSModel
        tm = TSModel('quadratic')
        tm.set_data(TIMES)
        ks, ldc = full((3, 2), 0.1), tile(LDC, (3, 2, 1))
        expected = tm.evaluate(ks, ldc, full(3, 0.01), *self.args)
        for _ in range(20):
            assert abs(tm.evaluate(ks, ldc, 0.01, *self.args) - expected).max() == 0.0
