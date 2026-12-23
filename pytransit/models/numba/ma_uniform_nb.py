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
from math import fabs

from numba import njit, prange
from numpy import pi, sqrt, arccos, abs, zeros_like, sign, sin, cos, abs, zeros, atleast_1d, isnan, inf, \
    nan, copysign, fmax, floor

from meepmeep.backends.numba.point2d import solve2d, sep_c, bounding_box
from meepmeep.backends.numba.utils import eclipse_time_offset

from .ma_quadratic_nb import bounding_box_padding, largest_radius_ratio
from .validity import all_finite, finite_values, valid_orbit

#: Margin added to both sides of the transit bounding box [d], on top of half the longest exposure.
WINDOW_MARGIN = 0.025

TWO_PI = 2.0 * pi
HALF_PI = 0.5 * pi
FOUR_PI = 4.0 * pi
INV_PI = 1 / pi


@njit(cache=False, fastmath=True)
def uniform_z_v(zs, k, zsign=1.0):
    flux = zeros_like(zs)

    for i in range(len(zs)):
        z = zs[i] * zsign

        # Out of transit
        # --------------
        if (copysign(1.0, z) < 0.0) or z >= 1.0 + k:
            flux[i] = 1.0

        # Full transit by a larger object
        # -------------------------------
        elif k > 1.0 and z < k - 1.0:
            flux[i] = 0.0

        # Full transit
        # ------------
        elif z <= 1.0 - k:
            flux[i] = 1.0 - k * k

        # Ingress and egress
        # ------------------
        else:
            kap1 = arccos(min((1.0 - k * k + z * z) / 2.0 / z, 1.0))
            kap0 = arccos(min((k * k + z * z - 1.0) / 2.0 / k / z, 1.0))
            lambdae = k * k * kap0 + kap1
            lambdae = (lambdae - 0.5 * sqrt(max(4.0 * z * z - (1.0 + z * z - k * k) ** 2, 0.0))) / pi
            flux[i] = 1.0 - lambdae

    return flux


@njit(fastmath=True)
def uniform_z_s(z, k, zsign):
    z *= zsign

    # Out of transit
    # --------------
    if (copysign(1.0, z) < 0.0) or z >= 1.0 + k:
        flux = 1.0

    # Full transit by a larger object
    # -------------------------------
    elif k > 1.0 and z < k - 1.0:
        flux = 0.0

    # Full transit
    # ------------
    elif z <= 1.0 - k:
        flux = 1.0 - k * k

    # Ingress and egress
    # ------------------
    else:
        kap1 = arccos(min((1.0 - k * k + z * z) / 2.0 / z, 1.0))
        kap0 = arccos(min((k * k + z * z - 1.0) / 2.0 / k / z, 1.0))
        lambdae = k * k * kap0 + kap1
        lambdae = (lambdae - 0.5 * sqrt(max(4.0 * z * z - (1.0 + z * z - k * k) ** 2, 0.0))) / pi
        flux = 1.0 - lambdae

    return flux


@njit(fastmath=True)
def folded_time(t, t0, p):
    epoch = floor((t - t0 + 0.5 * p) / p)
    return t - (t0 + epoch * p)


@njit
def dfdz(z, r1, r2):
    """Circle-circle intersection derivative givena scalar z."""
    if r1 < z - r2:
        return 0.0
    elif r1 >= z + r2:
        return 0.0
    elif z - r2 <= -r1:
        return 0.0
    else:
        a = z**2 + r2**2 - r1**2
        b = z**2 + r1**2 - r2**2
        t1 = - r2**2 * (1/r2 - a / (2*r2*z**2))  /  sqrt(1 - a**2 / (4*r2**2*z**2))
        t2 = - r1**2 * (1/r1 - b / (2*r1*z**2))  /  sqrt(1 - b**2 / (4*r1**2*z**2))
        t3 = z*(r1**2 + r2**2 - z**2) / sqrt((-z + r2 + r1) * (z + r2 - r1) * (z - r2 + r1) * (z + r2 + r1))
        return (t1 + t2 - t3) / pi


# @njit
# def xuniform_model_v(times, k, t0, p, a, i, e, w, with_derivatives):
#     npt = times.size
#     flux = zeros(npt)
#     dflux = zeros((6, npt)) if with_derivatives else None
#     ds = zeros(6)
#
#     if a <= 1.0 or e >= 0.99:
#         flux[:] = nan
#         return flux, dflux
#
#     half_window_width = 0.025 + 0.5 * d_from_pkaiews(p, k, a, i, e, w, 1.)
#
#     # ---------------------------------------------------------------------
#     # Solve the Taylor series coefficients for the planet's (x, y) location
#     # and its derivatives if they're requested.
#     # ---------------------------------------------------------------------
#     cf = solve_xy_p5s(0.0, p, a, i, e, w)
#     if with_derivatives:
#         dcf = xy_derivative_coeffs(diffs(p, a, i, e, w, 1e-4), 1e-4, cf)
#     else:
#         dcf = None
#
#     # -----------------------------------------------
#     # Calculate the transit model and its derivatives
#     # -----------------------------------------------
#     for j in range(npt):
#         t = folded_time(times[j], t0, p)
#         if fabs(t) > half_window_width:
#             flux[j] = 1.0
#         else:
#             x, y, d = xyd_t15s(t, cf)
#             if d <= 1.0 + k:
#                 flux[j] += uniform_z_s(d, k, 1.0)
#                 if with_derivatives:
#                     ds = pd_derivatives_s(t, x, y, dcf, ds)
#                     dflux[:, j] += -dfdz(d, k, 1.0) * ds
#             else:
#                 flux[j] += 1.
#     return flux, dflux


@njit(parallel=True, fastmath=False)
def uniform_model_v(t, k, t0, p, a, i, e, w, lcids, pbids, nsamples, exptimes, zsign):
    """The model for a population, with the zero epochs `t0` given as an ``(npv, nlc)`` array."""
    npv = k.shape[0]
    npt = t.size
    flux = zeros((npv, npt))
    pad = bounding_box_padding(nsamples, exptimes, WINDOW_MARGIN)
    for ipv in prange(npv):
        if not (valid_orbit(p[ipv], a[ipv], i[ipv], e[ipv], w[ipv]) and all_finite(k[ipv])) or e[ipv] >= 0.96:
            flux[ipv, :] = nan
            continue

        if zsign >= 0:
            et = 0.0
            c = solve2d(0.0, p[ipv], a[ipv], i[ipv], e[ipv], w[ipv])
            bt1, bt4 = bounding_box(largest_radius_ratio(k[ipv]), c)
        else:
            et = eclipse_time_offset(p[ipv], i[ipv], e[ipv], w[ipv])
            c = solve2d(et, p[ipv], a[ipv], i[ipv], e[ipv], w[ipv])
            bt1, bt4 = bounding_box(largest_radius_ratio(k[ipv]), c)
        bt1 -= pad
        bt4 += pad

        epoch_is_good = finite_values(t0[ipv])
        for j in range(npt):
            ilc = lcids[j]
            if not epoch_is_good[ilc]:
                flux[ipv, j] = nan
                continue

            tz = t0[ipv, ilc]
            epoch = floor((t[j] - tz - et + 0.5 * p[ipv]) / p[ipv])
            tc = t[j] - (tz + et + epoch * p[ipv])
            if not (bt1 <= tc <= bt4):
                flux[ipv, j] = 1.0
            else:
                ipb = pbids[ilc]

                if k.shape[1] == 1:
                    _k = k[ipv, 0]
                else:
                    _k = k[ipv, ipb]

                for isample in range(1, nsamples[ilc] + 1):
                    time_offset = exptimes[ilc] * ((isample - 0.5) / nsamples[ilc] - 0.5)
                    z = sep_c(tc + time_offset, c)
                    if z > 1.0 + _k:
                        flux[ipv, j] += 1.
                    else:
                        flux[ipv, j] += uniform_z_s(z, _k, 1.0)
                flux[ipv, j] /= nsamples[ilc]
    return flux


@njit(parallel=False, fastmath=False)
def uniform_model_s(t, k, t0, p, a, i, e, w, lcids, pbids, nsamples, exptimes, zsign):
    """The model for a single parameter vector, with the zero epochs `t0` given as an ``(nlc,)`` array."""
    k = atleast_1d(k)
    npt = t.size
    flux = zeros(npt)

    if not (valid_orbit(p, a, i, e, w) and all_finite(k)):
        flux[:] = nan
        return flux

    pad = bounding_box_padding(nsamples, exptimes, WINDOW_MARGIN)

    if zsign >= 0:
        et = 0.0
        c = solve2d(0.0, p, a, i, e, w)
        bt1, bt4 = bounding_box(largest_radius_ratio(k), c)
    else:
        et = eclipse_time_offset(p, i, e, w)
        c = solve2d(et, p, a, i, e, w)
        bt1, bt4 = bounding_box(largest_radius_ratio(k), c)
    bt1 -= pad
    bt4 += pad

    epoch_is_good = finite_values(t0)
    for j in range(npt):
        ilc = lcids[j]
        if not epoch_is_good[ilc]:
            flux[j] = nan
            continue

        tz = t0[ilc]
        epoch = floor((t[j] - tz - et + 0.5 * p) / p)
        tc = t[j] - (tz + et + epoch * p)
        if not (bt1 <= tc <= bt4):
            flux[j] = 1.0
        else:
            ipb = pbids[ilc]
            _k = k[0] if k.size == 1 else k[ipb]

            for isample in range(1, nsamples[ilc] + 1):
                time_offset = exptimes[ilc] * ((isample - 0.5) / nsamples[ilc] - 0.5)
                z = sep_c(tc + time_offset, c)
                if z > 1.0 + _k:
                    flux[j] += 1.
                else:
                    flux[j] += uniform_z_s(z, _k, 1.0)
            flux[j] /= nsamples[ilc]
    return flux
