from meepmeep.backends.numba.point2d import bounding_box, pos_c, solve2d
from numba import njit, prange
from numpy import arccos, array, cos, empty, floor, full, isfinite, isnan, nan, ndarray, pi, sin, sqrt, zeros
from numpy.polynomial import Polynomial
from numpy.polynomial.chebyshev import chebpts1
from scipy.special import roots_legendre

from .common import (cubic_coefficients_into, g_nodes, ldm_lookup, ldm_lookup_full, ldm_nodes, ldm_table,
                     split_cubic_coefficients, split_point, table_sizes, valid_radius_ratios)
from .common import circle_circle_intersection_area_kite as ccia

# ----------------------------------------------------------------------------------------------
# Flux behind a half-ring
# ----------------------------------------------------------------------------------------------
#
# A planet with two limb radii is a full circle with the smaller radius ka plus a half-ring between
# ka and the larger radius kb. The circle is handled by the standard RoadRunner machinery, and the
# functions here calculate the flux behind the half-ring,
#
#     R = int_ka^kb r dr int I dpsi,    |psi - psi0| < pi / 2,
#
# where (r, psi) are polar coordinates centred on the planet, psi0 is the direction the half-ring
# faces, and I is zero outside the star. The stellar intensity depends on psi only through the angle
# u from the direction pointing away from the star's centre,
#
#     mu**2 = 1 - z**2 - r**2 - 2 z r cos(u).
#
# Every direction is given by its cosine and sine, (cp, sp) = (cos(psi0), sin(psi0)).
#
# - Ring fully on the disk, z <= 1 - kb. Expanding the intensity in cosine series in u, only the
#   constant and the odd harmonics survive the integral over a half circle, so
#
#       R = C0(z) + z sum_m c_m(z) cos(m d),    m = 1, 3, 5, 7,
#
#   where d is the angle between psi0 and the planet's position vector. C0 and c_m are tabulated on a
#   grid uniform in s = sqrt(1 - (z / (1 - kb))**2), the coordinate of the full-transit piece of the
#   mean intensity table, in which they are smooth all the way to the contact. The odd terms vanish
#   linearly at the disk centre, and are tabulated divided by z, which makes them smooth functions
#   of z**2.
#
# - Ring crossing the limb. The integral is evaluated by Gauss-Legendre quadrature in variables that
#   make the square roots at the limb regular.

NHARM = 4     # Number of odd harmonics in the on-disk table
KMIN = 1e-5   # Smallest radius ratio the mean intensity table is built for

# Polynomial in v = u**2 for (1 - cos(u)) / v over [0, pi], accurate to 1e-10. The quadrature evaluates
# the cosine for every node, and the polynomial is several times faster than the library function.
_v = 0.5 * pi ** 2 * (1.0 + chebpts1(24))
COSM1 = tuple(float(c) for c in Polynomial.fit(_v, 2.0 * sin(0.5 * sqrt(_v)) ** 2 / _v, 6).convert().coef)


@njit(fastmath=True)
def one_minus_cos(u: float) -> float:
    """1 - cos(u) for u in [0, pi]."""
    v = u * u
    return v * (COSM1[0] + v * (COSM1[1] + v * (COSM1[2] + v * (COSM1[3] + v * (COSM1[4] + v * (
        COSM1[5] + v * COSM1[6]))))))


@njit(fastmath=True)
def intensity_at(mu2: float, pt0: float, pdt: float, pcoef: ndarray) -> float:
    """The stellar intensity at a squared mu, from the cubic coefficients of the tabulated profile.

    Gives the same values as `profile_at`, but `pcoef` holds the table's `cubic_coefficients`, which is
    faster when the same profile is read many times.
    """
    x = (sqrt(sqrt(max(mu2, 0.0))) - pt0) / pdt
    if x <= 0.0:
        return pcoef[0, 0]
    i = min(int(x), pcoef.shape[0] - 1)
    a = x - i
    return pcoef[i, 0] + a * (pcoef[i, 1] + a * (pcoef[i, 2] + a * pcoef[i, 3]))


def gauss_rule(n: int) -> ndarray:
    """Gauss-Legendre rule on [0, 1] clustered quadratically towards 0, as a ``(2, n)`` array.

    Row 0 holds the nodes x**2 and row 1 the weights 2 x w, so that an integrand behaving as a square
    root at 0 is integrated as a regular function of x.
    """
    x, w = roots_legendre(n)
    x = 0.5 * (x + 1.0)
    return array([x ** 2, x * w])


def harmonic_rule(n: int) -> ndarray:
    """The angular quadrature for the harmonics of the intensity, as a ``(2 + NHARM, n)`` array.

    Row 0 holds the cosines of the nodes in u, row 1 the weights of the constant term, and the rest
    the weights of the odd harmonics, which include the integral of the harmonic over the half circle.
    The nodes cluster towards u = 0, the point of the ring closest to the limb.
    """
    x, w = gauss_rule(n)
    u = pi * x
    rule = zeros((2 + NHARM, n))
    rule[0] = cos(u)
    rule[1] = pi * w
    for j in range(NHARM):
        m = 2 * j + 1
        rule[2 + j] = 2.0 * w * cos(m * u) * (2.0 if j % 2 == 0 else -2.0) / m
    return rule


@njit(fastmath=True)
def half_ring_table(ka: float, kb: float, nz: int, rrad: ndarray, hrule: ndarray,
                    pt0: float, pdt: float, pcoef: ndarray) -> ndarray:
    """Cubic coefficients of the constant and odd harmonics for a half-ring fully on the stellar disk.

    Returns a ``(nz - 1, 1 + NHARM, 4)`` array for `half_ring_disk`. `rrad` comes from `gauss_rule` and
    `hrule` from `harmonic_rule`, `nz` must be at least four, and `pt0`, `pdt` and `pcoef` are the
    tabulated profile, see `intensity_at`.
    """
    zc = 1.0 - kb
    tab = zeros((1 + NHARM, nz))
    for iz in range(nz):
        s = iz / (nz - 1)
        # The odd terms are divided by z, so the last node is moved off the disk centre.
        z = zc * max(sqrt(1.0 - s * s), 1e-3)
        for ir in range(rrad.shape[1]):
            r = kb - (kb - ka) * rrad[0, ir]        # Clustered towards the edge closest to the limb
            wr = rrad[1, ir] * (kb - ka) * r
            m2 = 1.0 - z * z - r * r
            # The intensity at u = pi / 2 has no odd harmonics. Subtracting it keeps its quadrature
            # error from being amplified by the division by z.
            i0 = intensity_at(m2, pt0, pdt, pcoef)
            for q in range(hrule.shape[1]):
                di = wr * (intensity_at(m2 - 2.0 * z * r * hrule[0, q], pt0, pdt, pcoef) - i0)
                for j in range(1 + NHARM):
                    tab[j, iz] += di * hrule[1 + j, q]
            tab[0, iz] += wr * pi * i0
        for j in range(1, 1 + NHARM):
            tab[j, iz] /= z

    coef = empty((nz - 1, 1 + NHARM, 4))
    c = empty((nz - 1, 4))
    for j in range(1 + NHARM):
        cubic_coefficients_into(tab[j], c)
        coef[:, j, :] = c
    return coef


@njit(fastmath=True)
def half_ring_disk(px: float, py: float, cp: float, sp: float, kb: float, coef: ndarray) -> float:
    """Flux behind a half-ring fully on the stellar disk, from the table of `half_ring_table`."""
    z2 = px * px + py * py
    zc = 1.0 - kb
    nc = coef.shape[0]
    u = sqrt(max(1.0 - z2 / (zc * zc), 0.0)) * nc
    i = min(int(u), nc - 1)
    a = u - i

    # t1 = z cos(m d) for the current m, stepped by the Chebyshev recurrence.
    t1 = t0 = px * cp + py * sp
    step = 4.0 * t1 * t1 / z2 - 2.0 if z2 > 0.0 else -2.0
    f = coef[i, 0, 0] + a * (coef[i, 0, 1] + a * (coef[i, 0, 2] + a * coef[i, 0, 3]))
    for j in range(1, 1 + NHARM):
        f += t1 * (coef[i, j, 0] + a * (coef[i, j, 1] + a * (coef[i, j, 2] + a * coef[i, j, 3])))
        t1, t0 = step * t1 - t0, t1
    return f


@njit(fastmath=True)
def half_arc(z: float, r: float, d: float, rang: ndarray, pt0: float, pdt: float, pcoef: ndarray) -> float:
    """Intensity integrated in angle over the visible part of a half circle with radius r.

    `d` in [0, pi] is the angle between the direction the half circle faces and the direction pointing
    away from the star's centre. The half circle folds into two pieces in u, which overlap when it
    faces away from the star, and the part of it with u < h is outside the star.
    """
    m2 = 1.0 - z * z - r * r
    zr2 = 2.0 * z * r
    if m2 >= zr2:
        h = 0.0
    elif m2 <= -zr2:
        return 0.0
    else:
        h = arccos(m2 / zr2)

    if d <= 0.5 * pi:
        lo1, hi1 = 0.0, 0.5 * pi - d
        lo2, hi2 = 0.0, 0.5 * pi + d
    else:
        lo1, hi1 = d - 0.5 * pi, pi
        lo2, hi2 = 1.5 * pi - d, pi
    lo1, lo2 = max(lo1, h), max(lo2, h)

    f = 0.0
    for lo, hi in ((lo1, hi1), (lo2, hi2)):
        if hi > lo:
            s = 0.0
            for q in range(rang.shape[1]):
                mu2 = m2 - zr2 + zr2 * one_minus_cos(lo + (hi - lo) * rang[0, q])
                s += rang[1, q] * intensity_at(mu2, pt0, pdt, pcoef)
            f += (hi - lo) * s
    return f


@njit(fastmath=True)
def half_ring_segment(z: float, d: float, r0: float, r1: float, rrad: ndarray, rang: ndarray,
                      pt0: float, pdt: float, pcoef: ndarray) -> float:
    """Flux behind the half-ring between two radii in either order, with the nodes clustered towards `r0`."""
    dr = r1 - r0
    f = 0.0
    if dr != 0.0:
        for i in range(rrad.shape[1]):
            r = r0 + dr * rrad[0, i]
            f += rrad[1, i] * r * half_arc(z, r, d, rang, pt0, pdt, pcoef)
    return abs(dr) * f


@njit(fastmath=True)
def half_ring_limb(px: float, py: float, ka: float, kb: float, cp: float, sp: float, rrad: ndarray, rang: ndarray,
                   pt0: float, pdt: float, pcoef: ndarray) -> float:
    """Flux behind a half-ring at any position, by quadrature. Used when the ring crosses the limb.

    `rrad` and `rang` come from `gauss_rule`. The arcs touch the limb first at r = |1 - z|, where their
    visible length has a square-root kink, and it has another kink at the radii where an end of the
    dividing line crosses the limb. The radial integral is split at these radii, and the nodes are
    clustered towards the end of each segment closest to the first contact.
    """
    z = sqrt(px * px + py * py)
    if z >= 1.0 + kb or kb <= ka:
        return 0.0
    cd = min(max((px * cp + py * sp) / z, -1.0), 1.0) if z > 0.0 else 1.0
    d = arccos(cd)
    rt = min(max(abs(1.0 - z), ka), kb)

    # The dividing line meets the limb at r = -+ z sin(d) + sqrt(1 - z**2 cos(d)**2). The two radii
    # are ordered, and always at or beyond the first contact when z <= 1.
    e1 = e2 = kb
    q = 1.0 - z * z * cd * cd
    if q > 0.0:
        zs = z * sqrt(1.0 - cd * cd)
        q = sqrt(q)
        e1 = min(max(abs(q - zs), rt), kb)
        e2 = min(max(q + zs, rt), kb)

    f = 0.0
    if z < 1.0:
        f += half_ring_segment(z, d, rt, ka, rrad, rang, pt0, pdt, pcoef)
    f += half_ring_segment(z, d, rt, e1, rrad, rang, pt0, pdt, pcoef)
    f += half_ring_segment(z, d, e1, e2, rrad, rang, pt0, pdt, pcoef)
    f += half_ring_segment(z, d, e2, kb, rrad, rang, pt0, pdt, pcoef)
    return f


# ----------------------------------------------------------------------------------------------
# Transit model
# ----------------------------------------------------------------------------------------------

@njit
def blocked_flux(px: float, py: float, ka: float, kb: float, cp: float, sp: float, n1: int,
                 ccoef: ndarray, rcoef: ndarray, pcoef: ndarray, rrad: ndarray, rang: ndarray,
                 pt0: float, pdt: float) -> float:
    """Flux behind a planet at (px, py): a circle with radius `ka` plus a half-ring from `ka` to `kb`."""
    z2 = px * px + py * py
    za = (1.0 - ka) ** 2
    if z2 < za:
        f = ldm_lookup_full(z2, 1.0 / za, n1, ccoef) * pi * ka * ka
    else:
        z = sqrt(z2)
        f = ldm_lookup(z / (1.0 + ka), split_point(ka), n1, ccoef) * ccia(1.0, ka, z)[0]
    if ka < kb:
        if z2 < (1.0 - kb) ** 2:
            f += half_ring_disk(px, py, cp, sp, kb, rcoef)
        else:
            f += half_ring_limb(px, py, ka, kb, cp, sp, rrad, rang, pt0, pdt, pcoef)
    return f


@njit
def al_full(times: ndarray, k1: ndarray, k2: ndarray, phi: ndarray, t0: ndarray, p: ndarray, a: ndarray,
            i: ndarray, e: ndarray, w: ndarray, parallelize: bool,
            lcids: ndarray, pbids: ndarray, epids: ndarray, nsamples: ndarray, exptimes: ndarray,
            ldp: ndarray, istar: ndarray, pt0: float, pdt: float, rules: ndarray, ng: int,
            rrad: ndarray, rang: ndarray, hrule: ndarray, nz: int):
    """Asymmetric limb model for heterogeneous light curves.

    The radius ratios `k1` and `k2` are ``(npv, npb)`` arrays, and the shapes of the other parameters
    are as in `rr_full`. The evaluation is split into a per-parameter-vector precompute stage and a
    flux stage over all (parameter vector, time sample) pairs, both compiled in serial and in parallel.
    A single light curve has its own flux stage, which is about twice as fast.
    """
    if k1.size == 1 and nsamples.size == 1:
        # A single light curve evaluated for a single parameter vector.
        good, kas, kbs, dirs, ccoef, rcoef, pcoef, xyc, bbs = al_precompute(
            k1, k2, phi, p, a, i, e, w, exptimes, ldp, pt0, pdt, rules, ng, rrad, hrule, nz)
        if not good[0] or isnan(t0[0, 0]):
            return full((1, times.size), nan)
        args = (times, t0[0, 0], p[0], kas[0, 0], kbs[0, 0], (dirs[0, 0, 0], dirs[0, 0, 1]), ccoef[0, 0],
                rcoef[0, 0], pcoef[0, 0], xyc[0], (bbs[0, 0, 0], bbs[0, 0, 1]), nsamples[0], exptimes[0],
                istar[0, 0], pt0, pdt, rrad, rang)
        if parallelize:
            return al_flux_single_parallel(*args).reshape((1, -1))
        return al_flux_single_serial(*args).reshape((1, -1))

    if parallelize:
        pre = al_precompute_parallel(k1, k2, phi, p, a, i, e, w, exptimes, ldp, pt0, pdt, rules, ng,
                                     rrad, hrule, nz)
        return al_flux_parallel(times, t0, p, *pre, lcids, pbids, epids, nsamples, exptimes, istar,
                                pt0, pdt, rrad, rang)
    else:
        pre = al_precompute(k1, k2, phi, p, a, i, e, w, exptimes, ldp, pt0, pdt, rules, ng,
                            rrad, hrule, nz)
        return al_flux_serial(times, t0, p, *pre, lcids, pbids, epids, nsamples, exptimes, istar,
                              pt0, pdt, rrad, rang)


@njit
def al_precompute_pv(k1: ndarray, k2: ndarray, phi: float, p: float, a: float, i: float, e: float, w: float,
                     exptimes: ndarray, ldp: ndarray, pt0: float, pdt: float, rules: ndarray, ng: int,
                     rrad: ndarray, hrule: ndarray, nz: int, kas: ndarray, kbs: ndarray, dirs: ndarray,
                     ccoef: ndarray, rcoef: ndarray, pcoef: ndarray, xyc: ndarray, bbs: ndarray) -> bool:
    """Precompute the quantities of a single parameter vector.

    Fills the vector's rows of the output arrays and returns whether the vector is valid.
    """
    if (isnan(p) or isnan(a) or (a <= 1.0) or isnan(i) or isnan(e) or (e < 0.0) or isnan(w) or not isfinite(phi)
            or isnan(ldp[0, 0]) or not valid_radius_ratios(k1) or not valid_radius_ratios(k2)):
        return False

    npb = k1.size
    nq = rules.shape[2]
    mu = empty((ng, 2 * nq))
    wf = zeros((ng, 2 * nq))
    ldm = empty(ng)

    kmax = 0.0
    for ipb in range(npb):
        # The planet is a circle with the smaller radius plus a half-ring facing the larger limb.
        kas[ipb] = min(k1[ipb], k2[ipb])
        kbs[ipb] = max(k1[ipb], k2[ipb])
        kmax = max(kmax, kbs[ipb])
        side = 1.0 if k1[ipb] >= k2[ipb] else -1.0
        dirs[ipb, 0] = side * cos(phi)
        dirs[ipb, 1] = side * sin(phi)

        # The planet's angular extent is lost to rounding for radius ratios below about 1e-6, which would
        # leave the mean intensity undefined. The table of a slightly larger circle serves as well there,
        # since the circle blocks a negligible flux.
        if ipb == 0 or kas[ipb] != kas[ipb - 1]:
            kt = max(kas[ipb], KMIN)
            gs, n1 = g_nodes(kt, ng)
            ldm_nodes(kt, gs, rules, mu, wf)
        ldm_table(mu, wf, pt0, pdt, ldp[ipb], ldm)
        split_cubic_coefficients(ldm, n1, ccoef[ipb])
        if kas[ipb] < kbs[ipb]:
            cubic_coefficients_into(ldp[ipb], pcoef[ipb])
            if kbs[ipb] < 1.0:
                rcoef[ipb] = half_ring_table(kas[ipb], kbs[ipb], nz, rrad, hrule, pt0, pdt, pcoef[ipb])

    xyc[:, :] = solve2d(0.0, p, a, i, e, w)
    bt1, bt4 = bounding_box(kmax, xyc)
    for ilc in range(exptimes.size):
        bbs[ilc, 0] = bt1 - (0.003 + exptimes[ilc])
        bbs[ilc, 1] = bt4 + (0.003 + exptimes[ilc])
    return True


def _al_precompute(k1: ndarray, k2: ndarray, phi: ndarray, p: ndarray, a: ndarray, i: ndarray,
                   e: ndarray, w: ndarray, exptimes: ndarray, ldp: ndarray, pt0: float, pdt: float,
                   rules: ndarray, ng: int, rrad: ndarray, hrule: ndarray, nz: int):
    """Precompute the per-parameter-vector quantities needed by the flux stage.

    Compiled both in serial and in parallel; in the parallel version the loop over the parameter
    vectors is distributed over the numba threads.
    """
    npv, npb = k1.shape
    good = full(npv, True)
    kas = zeros((npv, npb))                             # Radius of the full circle
    kbs = zeros((npv, npb))                             # Outer radius of the half-ring
    dirs = zeros((npv, npb, 2))                         # Direction the half-ring faces
    ccoef = zeros((npv, npb, ng - 3, 4))                # Mean intensity tables of the circles
    rcoef = zeros((npv, npb, nz - 1, 1 + NHARM, 4))     # On-disk tables of the half-rings
    pcoef = zeros((npv, npb, ldp.shape[2] - 1, 4))      # Intensity profiles
    xyc = zeros((npv, 2, 5))                            # Taylor series coefficients of the position
    bbs = zeros((npv, exptimes.size, 2))                # Transit windows

    for ipv in prange(npv):
        good[ipv] = al_precompute_pv(k1[ipv], k2[ipv], phi[ipv], p[ipv], a[ipv], i[ipv], e[ipv], w[ipv],
                                     exptimes, ldp[ipv], pt0, pdt, rules, ng, rrad, hrule, nz,
                                     kas[ipv], kbs[ipv], dirs[ipv], ccoef[ipv], rcoef[ipv], pcoef[ipv], xyc[ipv], bbs[ipv])
    return good, kas, kbs, dirs, ccoef, rcoef, pcoef, xyc, bbs


al_precompute = njit(parallel=False)(_al_precompute)
al_precompute_parallel = njit(parallel=True)(_al_precompute)


def _al_flux(times: ndarray, t0: ndarray, p: ndarray, good: ndarray, kas: ndarray, kbs: ndarray, dirs: ndarray,
             ccoef: ndarray, rcoef: ndarray, pcoef: ndarray, xyc: ndarray, bbs: ndarray,
             lcids: ndarray, pbids: ndarray, epids: ndarray, nsamples: ndarray, exptimes: ndarray,
             istar: ndarray, pt0: float, pdt: float, rrad: ndarray, rang: ndarray) -> ndarray:
    """Calculate the model fluxes for all (parameter vector, time sample) pairs.

    Compiled both in serial and in parallel; in the parallel version the flat loop over
    the (parameter vector, time sample) pairs is distributed over the numba threads.
    """
    # Numba generates faster code for the flux loop with locally allocated arrays, see `_rr_flux`.
    kas, kbs, dirs = kas.copy(), kbs.copy(), dirs.copy()
    ccoef, rcoef, pcoef, xyc, bbs = ccoef.copy(), rcoef.copy(), pcoef.copy(), xyc.copy(), bbs.copy()

    npv = kas.shape[0]
    npt = times.size
    n1 = table_sizes(ccoef.shape[2] + 3)[0]

    flux = zeros((npv, npt))
    for j in prange(npv * npt):
        ipv = j // npt
        ipt = j - ipv * npt
        ilc = lcids[ipt]
        ipb = pbids[ilc]
        tz = t0[ipv, epids[ilc]]

        if not good[ipv] or isnan(tz):
            flux[ipv, ipt] = nan
            continue

        tc = times[ipt] - (tz + floor((times[ipt] - tz) / p[ipv] + 0.5) * p[ipv])
        if not (bbs[ipv, ilc, 0] <= tc <= bbs[ipv, ilc, 1]):
            flux[ipv, ipt] = 1.0
            continue

        dt = exptimes[ilc] / nsamples[ilc]
        t_first = tc + 0.5 * (dt - exptimes[ilc])
        fsum = 0.0
        for isample in range(nsamples[ilc]):
            px, py = pos_c(t_first + isample * dt, xyc[ipv])
            fsum += blocked_flux(px, py, kas[ipv, ipb], kbs[ipv, ipb], dirs[ipv, ipb, 0], dirs[ipv, ipb, 1], n1,
                                 ccoef[ipv, ipb], rcoef[ipv, ipb], pcoef[ipv, ipb], rrad, rang, pt0, pdt)
        flux[ipv, ipt] = 1.0 - fsum / (istar[ipv, ipb] * nsamples[ilc])
    return flux


al_flux_serial = njit(parallel=False)(_al_flux)
al_flux_parallel = njit(parallel=True)(_al_flux)


def _al_flux_single(times: ndarray, t0: float, p: float, ka: float, kb: float, direction: tuple,
                    ccoef: ndarray, rcoef: ndarray, pcoef: ndarray, xyc: ndarray, bbs: tuple,
                    nsamples: int, exptime: float, istar: float, pt0: float, pdt: float,
                    rrad: ndarray, rang: ndarray) -> ndarray:
    """Calculate the model fluxes of a single light curve. Compiled both in serial and in parallel."""
    ccoef, rcoef, pcoef, xyc = ccoef.copy(), rcoef.copy(), pcoef.copy(), xyc.copy()
    n1 = table_sizes(ccoef.shape[0] + 3)[0]
    cp, sp = direction
    bt1, bt4 = bbs
    inv_p = 1.0 / p
    scale = 1.0 / (istar * nsamples)
    dt = exptime / nsamples
    t_first = 0.5 * (dt - exptime)

    npt = times.size
    flux = zeros(npt)
    for ipt in prange(npt):
        tc = times[ipt] - (t0 + floor((times[ipt] - t0) * inv_p + 0.5) * p)
        if not (bt1 <= tc <= bt4):
            flux[ipt] = 1.0
            continue
        fsum = 0.0
        for isample in range(nsamples):
            px, py = pos_c(tc + t_first + isample * dt, xyc)
            fsum += blocked_flux(px, py, ka, kb, cp, sp, n1, ccoef, rcoef, pcoef, rrad, rang, pt0, pdt)
        flux[ipt] = 1.0 - fsum * scale
    return flux


al_flux_single_serial = njit(parallel=False)(_al_flux_single)
al_flux_single_parallel = njit(parallel=True)(_al_flux_single)
