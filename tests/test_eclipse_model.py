import pytest
from numpy import pi, linspace, full, zeros, array
from numpy.testing import assert_allclose, assert_array_equal

from meepmeep.backends.numba.newton import eclipse_light_travel_time
from pytransit import EclipseModel

K, T0, P, A, I = 0.1, 0.0, 1.0, 4.0, 0.5 * pi - 0.02
TIME = linspace(0.3, 0.7, 2001)


@pytest.fixture
def em():
    m = EclipseModel()
    m.set_data(TIME)
    return m


def centre(flux):
    d = flux.max() - flux
    return (TIME * d).sum() / d.sum()


@pytest.mark.parametrize('e, w', [(0.0, 0.0), (0.2, 0.7)])
def test_rstar_defaults_to_no_delay(em, e, w):
    assert_array_equal(em.evaluate(K, T0, P, A, I, e, w), em.evaluate(K, T0, P, A, I, e, w, rstar=0.0))


@pytest.mark.parametrize('e, w', [(0.0, 0.0), (0.2, 0.7)])
def test_rstar_delays_eclipse(em, e, w):
    rstar = 1.3
    ltt = eclipse_light_travel_time(P, A, I, e, w, rstar)
    assert ltt > 0.0
    f0 = em.evaluate(K, T0, P, A, I, e, w)
    f1 = em.evaluate(K, T0, P, A, I, e, w, rstar=rstar)
    assert_allclose(centre(f1) - centre(f0), ltt, atol=1e-7)
    assert_allclose(f1, em.evaluate(K, T0 + ltt, P, A, I, e, w), atol=1e-14)


def test_circular_delay_is_orbit_diameter(em):
    ltt = eclipse_light_travel_time(P, A, 0.5 * pi, 0.0, 0.0, 1.0)
    assert_allclose(ltt * 86400, 2 * A * 695700.0 / 299792.458, rtol=1e-4)


def test_rstar_vector_matches_scalar(em):
    npv = 3
    rstar = array([0.0, 0.8, 1.5])
    e, w = full(npv, 0.2), full(npv, 0.7)
    fv = em.evaluate(full(npv, K), zeros(npv), full(npv, P), full(npv, A), full(npv, I), e, w, rstar=rstar)
    fs = em.evaluate(full(npv, K), zeros(npv), full(npv, P), full(npv, A), full(npv, I), e, w, rstar=1.5)
    for ipv in range(npv):
        assert_allclose(fv[ipv], em.evaluate(K, T0, P, A, I, 0.2, 0.7, rstar=rstar[ipv]), atol=1e-14)
    assert_allclose(fs[2], fv[2], atol=1e-14)


def test_integer_t0(em):
    assert_array_equal(em.evaluate(K, 0, P, A, I), em.evaluate(K, 0.0, P, A, I))


def test_fr_per_parameter_vector(em):
    frs = array([0.02, 0.05, 0.09])
    flux = em.evaluate(full(3, K), zeros(3), full(3, P), full(3, A), full(3, I), fr=frs)
    assert flux.shape == (3, TIME.size)
    for ipv in range(3):
        assert_allclose(flux[ipv], em.evaluate(K, T0, P, A, I, fr=frs[ipv]), atol=1e-15)
    with pytest.raises(ValueError):
        em.evaluate(full(3, K), zeros(3), full(3, P), full(3, A), full(3, I), fr=frs[:2])


@pytest.fixture
def em2():
    m = EclipseModel()
    m.set_data(TIME, lcids=array([0] * 1000 + [1] * 1001), pbids=[0, 1])
    return m


def test_per_passband_k_and_fr_scalar_evaluation(em, em2):
    ks, frs = array([0.1, 0.12]), array([0.05, 0.08])
    flux = em2.evaluate(ks, T0, P, A, I, fr=frs)
    assert_allclose(flux[:1000], em.evaluate(ks[0], T0, P, A, I, fr=frs[0])[:1000], atol=1e-15)
    assert_allclose(flux[1000:], em.evaluate(ks[1], T0, P, A, I, fr=frs[1])[1000:], atol=1e-15)
    vis = em2.evaluate(ks, T0, P, A, I, multiplicative=True)
    assert_allclose(vis.max(), 1.0)
    assert_allclose(vis[:1000].min(), 0.0, atol=1e-12)
    assert_allclose(vis[1000:], em.evaluate(ks[1], T0, P, A, I, multiplicative=True)[1000:], atol=1e-12)
    with pytest.raises(ValueError):
        em2.evaluate(ks, T0, P, A, I, fr=array([[0.05, 0.08]]))


def test_per_passband_k_and_fr_vector_evaluation(em, em2):
    ks = array([[0.1, 0.12], [0.09, 0.11], [0.1, 0.1]])
    frs = array([[0.05, 0.08], [0.03, 0.04], [0.06, 0.06]])
    args = zeros(3), full(3, P), full(3, A), full(3, I)
    flux = em2.evaluate(ks, *args, fr=frs)
    vis = em2.evaluate(ks, *args, multiplicative=True)
    for ipv in range(3):
        for ipb, sl in enumerate((slice(0, 1000), slice(1000, None))):
            assert_allclose(flux[ipv, sl], em.evaluate(ks[ipv, ipb], T0, P, A, I, fr=frs[ipv, ipb])[sl], atol=1e-15)
            assert_allclose(vis[ipv, sl], em.evaluate(ks[ipv, ipb], T0, P, A, I, multiplicative=True)[sl], atol=1e-12)
    assert_allclose(em2.evaluate(ks, *args, fr=frs[:, 0]), em2.evaluate(ks, *args, fr=frs[:, :1].repeat(2, 1)), atol=1e-15)
    with pytest.raises(ValueError):
        em2.evaluate(ks, *args, fr=frs[:2])


# EclipseAreaModel
# ----------------

from pytransit import EclipseAreaModel


@pytest.fixture
def am():
    m = EclipseAreaModel()
    m.set_data(TIME)
    return m


def test_area_model_returns_visible_planet_area(am):
    area = am.evaluate(K, T0, P, A, I, rstar=0.0)
    assert_allclose(area.max(), pi * K ** 2, rtol=1e-12)
    assert_allclose(area.min(), 0.0, atol=1e-12)


@pytest.mark.parametrize('e, w', [(0.0, 0.0), (0.2, 0.7)])
def test_area_model_with_brightness_ratio_matches_eclipse_model(am, em, e, w):
    # EclipseModel scales its k**2-deep profile by `fr`, so its `fr` acts as a surface brightness ratio.
    sbratio, rstar = 0.05, 1.3
    flux = 1.0 + sbratio * (am.evaluate(K, T0, P, A, I, e, w, rstar=rstar) - pi * K ** 2) / pi
    assert_allclose(flux, em.evaluate(K, T0, P, A, I, e, w, fr=sbratio, rstar=rstar), atol=1e-12)


def test_area_model_rstar_defaults_to_no_delay(am):
    area = am.evaluate(K, T0, P, A, I)
    assert_array_equal(area, am.evaluate(K, T0, P, A, I, rstar=0.0))
    assert not (area == am.evaluate(K, T0, P, A, I, rstar=1.0)).all()


def test_area_model_ignores_passbands_and_uses_epochs_for_t0():
    lcids = array([0] * 1000 + [1] * 1001)
    ref = EclipseAreaModel()
    ref.set_data(TIME)
    area = ref.evaluate(K, T0, P, A, I)

    m = EclipseAreaModel()
    m.set_data(TIME, lcids=lcids, pbids=[0, 1])
    assert_array_equal(m.evaluate(K, T0, P, A, I), area)

    m.set_data(TIME, lcids=lcids, epids=[0, 1])
    shifted = m.evaluate(K, array([[0.0, 0.01]]), P, A, I)
    assert_array_equal(shifted[:1000], area[:1000])
    assert not (shifted[1000:] == area[1000:]).all()


def test_area_model_broadcasts_scalar_parameters(am):
    ks = array([0.08, 0.1, 0.12])
    area = am.evaluate(ks, T0, P, A, I, 0.2, 0.7, rstar=1.3)
    assert area.shape == (3, TIME.size)
    for ipv in range(3):
        assert_array_equal(area[ipv], am.evaluate(ks[ipv], T0, P, A, I, 0.2, 0.7, rstar=1.3))
    assert_array_equal(am.evaluate(ks, zeros(3), full(3, P), full(3, A), full(3, I)),
                       am.evaluate(ks, T0, P, A, I))


def test_area_model_checks_epochs_and_eccentricity(am):
    from numpy import isnan
    assert isnan(am.evaluate(K, T0, P, A, I, 1.2, 0.0)).all()
    m = EclipseAreaModel()
    m.set_data(TIME, lcids=array([0] * 1000 + [1] * 1001), epids=[0, 1])
    with pytest.raises(ValueError):
        m.evaluate(K, T0, P, A, I)


def test_scalar_evaluation_accepts_size_one_rstar(em):
    assert_array_equal(em.evaluate(K, T0, P, A, I, rstar=array([1.3])), em.evaluate(K, T0, P, A, I, rstar=1.3))


def test_old_import_path_is_deprecated():
    from astropy.utils.exceptions import AstropyDeprecationWarning
    with pytest.warns(AstropyDeprecationWarning):
        from pytransit.models.new_eclipse_model import EclipseModel
    assert EclipseModel is EclipseAreaModel
