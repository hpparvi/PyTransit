from meepmeep.backends.numba.newton import eclipse_light_travel_time
from meepmeep.backends.numba.point2d import sep_c, solve2d, bounding_box
from meepmeep.backends.numba.utils import eclipse_time_offset
from numba import njit, prange
from numpy import zeros, isfinite, nan, full, floor, pi
from numpy.typing import NDArray

from ..numba.validity import valid_epochs, valid_orbit
from .common import circle_circle_intersection_area_kite as ccia


@njit(parallel=False, fastmath=False)
def eclipse_model(times: NDArray, k: NDArray, t0: NDArray, p: NDArray, a: NDArray, i: NDArray, e: NDArray, w: NDArray,
                  rstar: float, nlc: int, lcids: NDArray, epids: NDArray, nsamples: int | NDArray,
                  exptimes: int | NDArray):
    """Visible area of the planet disk during a secondary eclipse.

    Returns the sky-projected area of the planet disk that is not hidden behind the star, in units
    of the squared stellar radius: ``pi * k**2`` out of eclipse and zero when the planet is fully
    behind the star. The area is deliberately not normalised. The stellar disk area is ``pi`` in the
    same units, so multiplying the result by the planet-star surface brightness ratio and dividing
    by ``pi`` gives the planet flux relative to the stellar flux.

    Parameters
    ----------
    times
        Mid-exposure times as a 1D array with shape (npt).
    k
        Radius ratios as a 1D array with shape (npv).
    t0
        Transit centers as a 2D array with shape (npv, nep).
    p, a, i, e, w
        Orbital periods, scaled semi-major axes, inclinations, eccentricities, and arguments of
        periastron as 1D arrays with shape (npv).
    rstar
        Stellar radius in solar radii, used to delay the eclipse by the light travel time between
        the transit and the eclipse.
    nlc
        Number of light curves.
    lcids
        Light curve index for each time as a 1D array with shape (npt).
    epids
        Epoch index for each light curve as a 1D array with shape (nlc).
    nsamples, exptimes
        Number of supersamples and the exposure time for each light curve.

    Returns
    -------
    Visible planet disk area as a 2D array with shape (npv, npt), NaN for an invalid parameter vector.
    """

    npv = k.shape[0]
    npt = times.size

    if k.ndim != 1:
        raise ValueError(" The radius ratio must be given as an 1D array with shape (npv)")

    _exptimes = zeros(nlc)
    _exptimes[:] = exptimes
    _nsamples = zeros(nlc)
    _nsamples[:] = nsamples

    pv_is_good = full(npv, True)
    xyc = zeros((npv, 2, 5))  # Taylor series coefficients for the (x, y) position
    bbs = zeros((npv, nlc, 2))
    eclipse_shifts = zeros(npv)
    ltts = zeros(npv)

    for ipv in range(npv):
        if not (valid_orbit(p[ipv], a[ipv], i[ipv], e[ipv], w[ipv]) and isfinite(k[ipv]) and isfinite(rstar)):
            pv_is_good[ipv] = False
            continue

        # ------------------------------------------------------#
        # Calculate the Taylor series expansions for the orbits #
        # ------------------------------------------------------#
        eclipse_shifts[ipv] = eclipse_time_offset(p[ipv], i[ipv], e[ipv], w[ipv])
        xyc[ipv, :, :] = solve2d(eclipse_shifts[ipv], p[ipv], a[ipv], i[ipv], e[ipv], w[ipv])
        ltts[ipv] = eclipse_light_travel_time(p[ipv], a[ipv], i[ipv], e[ipv], w[ipv], rstar)

        # -----------------------------#
        # Calculate the bounding boxes #
        # -----------------------------#
        bt1, bt4 = bounding_box(k[ipv], xyc[ipv])
        bbs[ipv, :, 0] = bt1
        bbs[ipv, :, 1] = bt4
        for ilc in range(nlc):
            bbs[ipv, ilc, 0] -= 0.003 + _exptimes[ilc]
            bbs[ipv, ilc, 1] += 0.003 + _exptimes[ilc]

    # ---------------------------#
    # Calculate the light curves #
    # ---------------------------#
    epoch_is_good = valid_epochs(pv_is_good, t0)
    flux = zeros((npv, npt))
    for j in prange(npv * npt):
        ipv = j // npt
        ipt = j % npt

        ilc = lcids[ipt]
        iep = epids[ilc]

        if not epoch_is_good[ipv, iep]:
            flux[ipv, ipt] = nan
            continue

        te = t0[ipv, iep] + eclipse_shifts[ipv] + ltts[ipv]
        epoch = floor((times[ipt] - te + 0.5 * p[ipv]) / p[ipv])
        tc = times[ipt] - (te + epoch * p[ipv])
        if not (bbs[ipv, ilc, 0] <= tc <= bbs[ipv, ilc, 1]):
            flux[ipv, ipt] = pi * k[ipv] ** 2
        else:
            for isample in range(1, nsamples[ilc] + 1):
                time_offset = exptimes[ilc] * ((isample - 0.5) / nsamples[ilc] - 0.5)
                z = sep_c(tc + time_offset, xyc[ipv])
                flux[ipv, ipt] += pi * k[ipv] ** 2 - ccia(1.0, k[ipv], z)[0]
            flux[ipv, ipt] /= nsamples[ilc]
    return flux
