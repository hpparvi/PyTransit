import pytest
from numpy import pi, linspace, full, array, zeros
from numpy.testing import assert_allclose, assert_array_equal

from pytransit import ESModel

K, T0, P, A, I = 0.1, 0.0, 1.0, 4.0, 0.5 * pi - 0.02
TIME = linspace(0.3, 0.7, 501)
NPB = 4
F = linspace(0.05, 0.2, NPB)


@pytest.fixture
def em():
    m = ESModel()
    m.set_data(TIME)
    return m


def test_1d_f_matches_2d_f(em):
    f1 = em.evaluate(F, K, T0, P, A, I)
    assert f1.shape == (1, NPB, TIME.size)
    assert_array_equal(f1, em.evaluate(F.reshape((1, NPB)), K, T0, P, A, I))


def test_eclipse_depth(em):
    flux = em.evaluate(F, K, T0, P, A, I)
    assert_allclose(flux.max(axis=2)[0], 1.0)
    assert_allclose(1.0 - flux.min(axis=2)[0], F * K ** 2 / (1.0 + F * K ** 2), rtol=1e-10)


def test_1d_f_is_shared_by_parameter_vectors(em):
    ks = array([0.08, 0.1, 0.12])
    flux = em.evaluate(F, ks, zeros(3), full(3, P), full(3, A), full(3, I))
    assert flux.shape == (3, NPB, TIME.size)
    for ipv in range(3):
        assert_array_equal(flux[ipv], em.evaluate(F, ks[ipv], T0, P, A, I)[0])


def test_scalar_parameters_are_shared_by_f_rows(em):
    f2 = array([F, 2 * F])
    flux = em.evaluate(f2, K, T0, P, A, I)
    assert flux.shape == (2, NPB, TIME.size)
    assert_array_equal(flux[1], em.evaluate(2 * F, K, T0, P, A, I)[0])


def test_rstar_defaults_to_no_delay(em):
    flux = em.evaluate(F, K, T0, P, A, I)
    assert_array_equal(flux, em.evaluate(F, K, T0, P, A, I, rstar=0.0))
    assert not (flux == em.evaluate(F, K, T0, P, A, I, rstar=1.0)).all()
    assert_array_equal(em(F, K, T0, P, A, I), flux)


def test_bad_f_shapes_raise(em):
    with pytest.raises(ValueError):
        em.evaluate(full((1, 2, NPB), 0.1), K, T0, P, A, I)
    with pytest.raises(ValueError):
        em.evaluate(full((2, NPB), 0.1), full(3, K), zeros(3), full(3, P), full(3, A), full(3, I))
