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

"""Plotting helpers for the asymmetric limb model page.

The page needs to show what the three shape parameters mean, and how the planet is divided into a
circle and a half-ring for the calculation. The planets are drawn far larger and more asymmetric than
real ones so that the shapes can be seen, but the tables and quadrature nodes are the ones the model
uses.
"""

from matplotlib.patches import Arc, Circle, Wedge
from matplotlib.pyplot import subplots, setp
from numpy import arccos, array, concatenate, cos, degrees, hypot, linspace, nan, pi, sin, sqrt, where

from meepmeep.backends.numba.point2d import pos_c, solve2d

from pytransit.models.roadrunner.almodel_full import gauss_rule, half_ring_table, harmonic_rule
from pytransit.models.roadrunner.common import cubic_coefficients, profile_grid

__all__ = ['plot_geometry', 'plot_calculation']

BLUE, ORANGE = '#2a78d6', '#eb6834'
STAR = dict(fc='0.94', ec='0.5', lw=0.8, zorder=0)
LDC = (0.4, 0.25)


def _despine(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _draw_planet(ax, x, y, k1, k2, phi):
    """Draw the two half-disks, the k1 limb facing `phi`."""
    d = degrees(phi)
    ax.add_patch(Wedge((x, y), k1, d - 90, d + 90, fc=ORANGE, ec='none', zorder=3))
    ax.add_patch(Wedge((x, y), k2, d + 90, d + 270, fc=BLUE, ec='none', zorder=3))


def _arrow(ax, start, end, **kwargs):
    ax.annotate('', end, start, zorder=6, arrowprops=dict(arrowstyle='-|>', shrinkA=0, shrinkB=0, **kwargs))


def plot_geometry(k1=0.30, k2=0.20, phi=pi / 5):
    """Show the planet crossing the star, and the meaning of the model's three shape parameters.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axs = subplots(1, 2, figsize=(9, 4), width_ratios=(1.25, 1))

    # The transit, with the limbs facing along the orbital motion.
    ax = axs[0]
    ax.add_patch(Circle((0, 0), 1.0, **STAR))
    a, b = 8.0, 0.35
    xyc = solve2d(0.0, 1.0, a, arccos(b / a), 0.0, 0.0)
    x, y = array([pos_c(t, xyc) for t in linspace(-0.032, 0.032, 100)]).T
    ax.plot(x, y, c='0.6', lw=0.8, ls='--', zorder=1)
    _arrow(ax, (x[-6], y[-6]), (x[-1], y[-1]), color='0.4')
    ax.text(x[-1], y[-1] - 0.07, 'Orbital motion', ha='right', va='top', fontsize='small', color='0.4')
    yc = pos_c(0.0, xyc)[1]
    _draw_planet(ax, 0.0, yc, k1, k2, 0.0)
    ax.annotate('Leading limb\n$k_1$', (0.65 * k1, yc + 0.6 * k1), (0.38, 0.28), color=ORANGE, ha='center',
                arrowprops=dict(arrowstyle='-', color=ORANGE, shrinkB=0))
    ax.annotate('Trailing limb\n$k_2$', (-0.65 * k2, yc + 0.6 * k2), (-0.38, 0.28), color=BLUE, ha='center',
                arrowprops=dict(arrowstyle='-', color=BLUE, shrinkB=0))
    ax.set_title('$\\phi = 0$', fontsize='medium')
    setp(ax, xlim=(-1.65, 1.65), ylim=(-1.08, 1.08))

    # The shape parameters.
    ax = axs[1]
    _draw_planet(ax, 0.0, 0.0, k1, k2, phi)
    line = 1.35 * k1
    ax.plot([line * sin(phi), -line * sin(phi)], [-line * cos(phi), line * cos(phi)], c='k', lw=1, ls=':', zorder=5)
    ax.text(-line * sin(phi) - 0.015, line * cos(phi), 'Dividing line', ha='right', va='center', fontsize='small')
    _arrow(ax, (0, 0), (0.52, 0), color='0.4')
    _arrow(ax, (0, 0), (0, 0.40), color='0.4')
    ax.text(0.53, 0, '$x$', va='center', color='0.4')
    ax.text(0.0, 0.41, '$y$', ha='center', va='bottom', color='0.4')
    _arrow(ax, (0, 0), (k1 * cos(phi), k1 * sin(phi)), color='k')
    _arrow(ax, (0, 0), (-k2 * cos(phi), -k2 * sin(phi)), color='k')
    ax.plot([k1 * cos(phi), 0.46 * cos(phi)], [k1 * sin(phi), 0.46 * sin(phi)], c='k', lw=1, ls=':')
    ax.text(0.16 * cos(phi) - 0.025, 0.16 * sin(phi) + 0.025, '$k_1$', ha='center', va='bottom', zorder=6)
    ax.text(-0.10 * cos(phi) - 0.02, -0.10 * sin(phi) + 0.02, '$k_2$', ha='center', va='bottom', zorder=6)
    ax.add_patch(Arc((0, 0), 0.80, 0.80, theta1=0, theta2=degrees(phi), color='k', lw=1))
    ax.text(0.425 * cos(0.5 * phi), 0.425 * sin(0.5 * phi), '$\\phi$', va='center')
    ax.plot(0, 0, 'o', c='k', ms=4, zorder=7)
    ax.set_title('$\\phi > 0$', fontsize='medium')
    setp(ax, xlim=(-0.48, 0.58), ylim=(-0.40, 0.48))

    for ax in axs:
        ax.set_aspect('equal')
        ax.axis('off')
    fig.tight_layout()
    return fig


def _limb_quadrature(x, y, ka, kb, phi, nrad=3, nang=4):
    """The nodes `half_ring_limb` integrates a half-ring with, by radial segment.

    Returns the segment edges, and for every segment a list of ``(r, u, w)`` tuples with the radius of an
    arc, its nodes as signed angles from the direction pointing away from the star's centre, and the
    weights of the nodes.
    """
    z = hypot(x, y)
    cd = (x * cos(phi) + y * sin(phi)) / z
    d = arccos(cd)
    rt = min(max(abs(1.0 - z), ka), kb)
    q, zs = sqrt(1.0 - (z * cd) ** 2), z * sqrt(1.0 - cd ** 2)
    e1, e2 = min(max(abs(q - zs), rt), kb), min(max(q + zs, rt), kb)
    rrad, rang = gauss_rule(nrad), gauss_rule(nang)

    segments = []
    for r0, r1 in ((rt, ka), (rt, e1), (e1, e2), (e2, kb)):
        if r0 == r1:
            continue
        arcs = []
        for xr, wr in rrad.T:
            r = r0 + (r1 - r0) * xr
            c = (1.0 - z * z - r * r) / (2.0 * z * r)
            h = 0.0 if c >= 1.0 else arccos(max(c, -1.0))
            if d <= 0.5 * pi:
                pieces = ((-1, 0.0, 0.5 * pi - d), (1, 0.0, 0.5 * pi + d))
            else:
                pieces = ((1, d - 0.5 * pi, pi), (-1, 1.5 * pi - d, pi))
            for side, lo, hi in pieces:
                lo = max(lo, h)
                if hi > lo:
                    arcs.append((r, side * (lo + (hi - lo) * rang[0]), abs(r1 - r0) * wr * r * (hi - lo) * rang[1]))
        segments.append(arcs)
    return (rt, e1, e2), segments


def plot_calculation(ka=0.22, kb=0.36, phi=0.30 * pi, x=0.63, y=0.32, ldc=LDC):
    """Show the division into a circle and a half-ring, and how the flux behind the half-ring is calculated.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axs = subplots(1, 3, figsize=(9, 3.4))
    d = degrees(phi)

    # The division of the planet.
    ax = axs[0]
    ax.add_patch(Circle((x, y), ka, fc='0.65', ec='k', lw=1, zorder=2))
    ax.add_patch(Wedge((x, y), kb, d - 90, d + 90, width=kb - ka, fc=BLUE, ec='k', lw=1, zorder=3))
    ax.text(x, y, 'Circle', ha='center', va='center', zorder=4)
    rm, th = 0.5 * (ka + kb), phi + 0.28 * pi
    ax.text(x + rm * cos(th), y + rm * sin(th), 'Half-ring', ha='center', va='center', color='w', zorder=4,
            rotation=degrees(th) - 90, fontsize='small')
    ax.set_title('Circle and half-ring', fontsize='medium')

    # The table for the planet on the disk, for a realistic planet.
    ax = axs[1]
    ta, tb, nz = 0.09, 0.10, 16
    mu, pt0, pdt = profile_grid()
    profile = cubic_coefficients(1.0 - ldc[0] * (1.0 - mu) - ldc[1] * (1.0 - mu) ** 2)
    table = half_ring_table(ta, tb, nz, gauss_rule(3), harmonic_rule(16), pt0, pdt, profile)
    istar = pi * (1.0 - ldc[0] / 3.0 - ldc[1] / 6.0)
    s = linspace(0.0, 1.0, 400)
    u = s * (nz - 1)
    i = u.astype(int).clip(0, nz - 2)
    f = u - i
    z = (1.0 - tb) * sqrt(1.0 - s ** 2)
    zn = (1.0 - tb) * sqrt(1.0 - linspace(0.0, 1.0, nz) ** 2)
    for j, (color, label) in enumerate(((BLUE, '$z\\,c_1$'), (ORANGE, '$z\\,c_3$'), ('0.5', '$z\\,c_5$')), 1):
        c = table[i, j]
        values = c[:, 0] + f * (c[:, 1] + f * (c[:, 2] + f * c[:, 3]))
        nodes = concatenate([table[:, j, 0], [table[-1, j].sum()]])
        ax.plot(z, 1e6 * z * values / istar, c=color, label=label)
        ax.plot(zn, 1e6 * zn * nodes / istar, 'o', c=color, ms=3)
    ax.axvline(1.0 - tb, c='0.75', ls='--', lw=1, zorder=-1)
    setp(ax, xlabel='Distance from the disk centre, $z$', ylabel='Asymmetric flux [ppm]', xlim=(0, 1))
    ax.legend(fontsize='small', frameon=False, loc='lower left')
    ax.set_title('On the disk: table', fontsize='medium')
    _despine(ax)

    # The quadrature nodes for the planet crossing the limb.
    ax = axs[2]
    away = arccos(x / hypot(x, y))
    turn = 1.0 if (phi - away) >= 0.0 else -1.0
    (rt, e1, _), segments = _limb_quadrature(x, y, ka, kb, phi)
    psi = phi + linspace(-0.5 * pi, 0.5 * pi, 400)
    for arcs, color in zip(segments, (BLUE, ORANGE, '0.4')):
        for r, un, _ in arcs:
            ax_, ay_ = x + r * cos(psi), y + r * sin(psi)
            visible = hypot(ax_, ay_) < 1.0
            ax.plot(where(visible, ax_, nan), where(visible, ay_, nan), c=color, lw=0.6, alpha=0.6, zorder=3)
            ax.plot(x + r * cos(away + turn * un), y + r * sin(away + turn * un), 'o', c=color, ms=2.6, mew=0, zorder=4)
    ax.add_patch(Wedge((x, y), kb, d - 90, d + 90, width=kb - ka, fc='w', ec='k', lw=1, zorder=2))
    ax.add_patch(Circle((x, y), ka, fc='0.85', ec='k', lw=1, zorder=2))
    ax.set_title('Crossing the limb: quadrature', fontsize='medium')

    for ax in axs[[0, 2]]:
        ax.add_patch(Circle((0, 0), 1.0, **STAR))
        t = linspace(-0.3, 1.4, 200)
        ax.plot(cos(t), sin(t), c='0.4', lw=1, zorder=5)
        setp(ax, xlim=(x - 0.30, x + 0.45), ylim=(y - 0.30, y + 0.45))
        ax.set_aspect('equal')
        ax.axis('off')
    fig.tight_layout()
    return fig
