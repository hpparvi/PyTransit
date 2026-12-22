Asymmetric limb model
=====================

:class:`~pytransit.models.roadrunner.almodel.AsymmetricLimbModel` is the RoadRunner model for a planet whose
morning and evening limbs have different radii.

.. plot::
    :context: close-figs

    from _figures.almodel import plot_geometry, plot_calculation
    plot_geometry()

The planet consists of two half-disks. On the left, the ``k1`` limb faces the direction of orbital motion. On the
right, the planet is turned by the angle ``phi``. The planet and the difference between its limbs are drawn far
larger than they are in reality.

Why the limbs differ
--------------------

A transit measures the size of a planet along its terminator, the ring that separates its day and night sides.
On a tidally locked planet, one half of this ring is turning from night to day and the other from day to night.
The two halves can have different temperatures, chemistry, and clouds, and so different effective radii. The
difference gives the light curve a small asymmetry, which transmission spectroscopy with JWST is precise enough
to measure.

The model describes the planet as two half-disks with different radii that share a centre and a straight dividing
line. This description was introduced by `von Paris et al. (A&A 589, A52, 2016)
<https://doi.org/10.1051/0004-6361/201527894>`_, who calculated the light curves numerically and used them to search
for uneven cloud cover in Kepler and HST transits. `Espinoza & Jones (AJ 162, 165, 2021)
<https://doi.org/10.3847/1538-3881/ac134d>`_ added the rotation of the dividing line and a faster semi-analytic
solution, and studied how well TESS and JWST can detect the effect. Their solution is available in the ``catwoman``
package (`Jones & Espinoza, JOSS 5, 2382, 2020 <https://doi.org/10.21105/joss.02382>`_).

The model has three parameters in place of the usual radius ratio:

``k1``
    The radius ratio of the limb facing the direction ``phi``.

``k2``
    The radius ratio of the opposite limb.

``phi``
    The direction the ``k1`` limb faces, in radians, measured from the sky-plane x-axis -- the direction of orbital
    motion at mid-transit -- towards the y-axis. The direction stays fixed on the sky during the transit.
    For inclinations below 90 degrees the planet crosses the star at negative y, so ``phi = pi / 2`` points the ``k1``
    limb towards the star's centre at mid-transit.

With ``phi = 0``, ``k1`` is the leading limb and ``k2`` the trailing limb. For a tidally locked planet on a
prograde orbit these are the morning and evening limbs. The limbs contribute ``k1**2 / 2`` and ``k2**2 / 2`` to the
transit depth.

Usage
-----

.. code-block:: python

    from numpy import pi, linspace
    from pytransit import AsymmetricLimbModel

    time = linspace(-0.1, 0.1, 1000)

    tm = AsymmetricLimbModel('quadratic')
    tm.set_data(time)

    flux = tm.evaluate(k1=0.100, k2=0.095, phi=0.0, ldc=[0.2, 0.1],
                       t0=0.0, p=3.0, a=8.0, i=0.49*pi)

The radius ratios can be given per passband and the parameters for many parameter vectors at once, as in
:doc:`RoadRunnerModel <roadrunner>`.

Fitting the model
-----------------

.. warning::

    The asymmetry is nearly degenerate with the transit centre. For ``k1 = 0.1`` and ``k2 = 0.0949``, a difference
    of 500 ppm between the limb depths, a symmetric planet transiting 17 seconds earlier gives the same light curve
    to about 10 ppm on an orbit with a period of three days and ``a = 8``. The limb radii are well constrained
    only if the transit centre is known independently, or shared between light curves with different asymmetries.

Von Paris et al. (2016) already noted this degeneracy, and the simulations by Espinoza & Jones (2021) show how
strongly it limits a detection from a single white light curve. They point to spectroscopy as the way around it: the
limb radii change with wavelength, but the transit centre does not.

The parameters ``(k1, k2, phi)`` and ``(k2, k1, phi + pi)`` describe the same planet, so ``phi`` should be
restricted to a half circle when it is a free parameter.

How it works
------------

Two half-disks with radii :math:`k_1` and :math:`k_2` are the same shape as a full circle with the smaller radius
and a half-ring that fills the space between the two radii on the larger side. The flux behind the circle comes
from RoadRunner's mean intensity table and the circle-circle overlap area. Only the half-ring needs new
calculations, and because it is thin, its relative error matters little. The solution by Espinoza & Jones (2021) is
different: it divides the star into narrow rings of constant intensity, and sums the area that the half-disks cover in
each ring for every exposure.

.. plot::
    :context: close-figs

    plot_calculation()

The left panel shows the division, again with an exaggerated planet. The other two panels show how the flux behind
the half-ring is calculated, first for a planet that is fully on the stellar disk and then for one that crosses the
limb.

**Planet fully on the disk.** The larger half covers more of the star, but it also covers a slightly brighter or
fainter part of it, and this part of the asymmetry lasts the whole transit. The flux behind the half-ring depends
on the planet's distance from the disk centre, :math:`z`, and on the angle :math:`d` between the planet's position
and the direction the half-ring faces,

.. math::

    R(z, d) = C_0(z) + z \sum_{m} c_m(z) \cos(m d), \qquad m = 1, 3, 5, 7.

Only odd harmonics appear, because the even ones cancel over a half circle. The coefficients are tabulated once per
evaluation and read once per exposure. The middle panel shows the first three asymmetric terms for a planet with
radii of 0.09 and 0.10, with the table nodes as dots. The dashed line marks where the planet
touches the limb. The first term dominates, and it grows towards the limb,
where the stellar intensity changes fastest.

**Planet crossing the limb.** The half-ring is integrated by Gaussian quadrature over its visible part. The
integral has kinks at the radii where the ring first touches the limb and where an end of the dividing line crosses
it. The integral is split at these radii, which keeps the number of nodes small. The right panel shows the nodes: the
blue arcs are fully on the stellar disk, and the orange ones are cut by the limb. The nodes on each arc are packed
towards the limb, where the intensity falls as a square root.

Accuracy and speed
------------------

The largest errors with the default settings, for the uniform, quadratic, and power-2 laws, impact parameters from
zero to 0.95, and four values of ``phi``:

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - ``k1``, ``k2``
      - Largest error [ppm]
    * - 0.100, 0.0949
      - 0.2
    * - 0.10, 0.09
      - 0.3
    * - 0.05, 0.04
      - 0.2
    * - 0.15, 0.10
      - 1.2

The number of quadrature nodes is set with ``nrad`` and ``nang``. Increase them if the limbs differ by more than
about 0.05. An evaluation takes roughly two to four times as long as
with :doc:`RoadRunnerModel <roadrunner>`, and most of the difference comes from the exposures where the planet crosses
the limb. The difference is larger for many passbands that share the same radii, because the model does not reuse
the half-ring calculations between passbands.

.. note::

    The accuracy is validated in ``tests/test_almodel.py`` against an independent numerical integration in
    star-centred coordinates.

Limitations
-----------

- The radius changes abruptly at the dividing line, while the terminator of a real atmosphere can change smoothly, as
  Espinoza & Jones (2021) point out for their model.
- The direction ``phi`` is fixed on the sky, while ``catwoman`` keeps its angle fixed to the direction of motion. For a
  planet with ``a = 10`` the direction of motion turns by less than a degree during a transit. The angles also have a
  different zero point: ``phi`` equals the ``catwoman`` angle plus 90 degrees when ``k1`` is its first radius.
- Radius ratios above one are not supported.

API
---

.. autoclass:: pytransit.models.roadrunner.almodel.AsymmetricLimbModel
    :members: evaluate
    :special-members: __init__
