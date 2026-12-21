Eclipse models
==============

A *secondary eclipse*, or occultation, happens when the planet passes behind its star and its
thermal emission and reflected light are removed from the total flux. The geometry is the transit
geometry with the roles reversed, and the depth measures the planet-star flux ratio rather than the
radius ratio.

PyTransit has three eclipse models: :class:`~pytransit.models.eclipse_model.EclipseModel` for
broadband photometry, :class:`~pytransit.models.eclipse_area_model.EclipseAreaModel` for building
planetary emission and reflection models, and
:class:`~pytransit.models.roadrunner.esmodel.EclipseSpectroscopyModel` (``ESModel``) for
spectroscopic time series.

None of them takes limb darkening coefficients. The occulted body is the planet, whose dayside is close
enough to uniform for the purpose, and the star's limb darkening does not enter at all.

.. note::

    :class:`~pytransit.models.ma_uniform.UniformModel` also models an eclipse when created with
    ``eclipse=True``. It gives the bare occultation profile; `EclipseModel` adds the brightness ratio,
    which is normally what you want.

EclipseModel
------------

The depth is set by the radius ratio `k` and the `fr` argument. With `fr` given, the model returns
a light curve normalised to unity out of eclipse and dipping to ``1 - k**2 * fr`` at the bottom, so
it multiplies straight into a transit model. Without `fr`, it returns the raw uniform-disk
occultation profile with a depth of ``k**2``, which is useful when the brightness ratio is applied
later or fitted per passband.

.. important::

    Despite its name, `fr` is the planet-star *surface brightness* ratio, the ratio of the fluxes
    per unit disk area, and not the ratio of the disk-integrated fluxes. The eclipse depth is
    ``k**2 * fr``, so a disk-integrated flux ratio ``f`` corresponds to ``fr = f / k**2``.

.. code-block:: python

    from numpy import pi, linspace
    from pytransit import EclipseModel

    time = linspace(0.4, 0.6, 1000)

    em = EclipseModel()
    em.set_data(time)

    flux = em.evaluate(k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi, fr=0.1)  # Eclipse depth k**2 * fr = 1e-3

The ``multiplicative=True`` option returns the fraction of the planet disk that is visible instead
of a flux, which is the natural quantity to multiply an arbitrary planetary emission model by.

The model can apply the light travel time correction between the transit and the eclipse, which
delays the eclipse by roughly :math:`2 a R_\star / c`. The correction is off by default, and is
turned on by giving `evaluate` the stellar radius in solar radii:

.. code-block:: python

    flux = em.evaluate(k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi, fr=0.1, rstar=1.2)

.. autoclass:: pytransit.models.eclipse_model.EclipseModel
    :members: evaluate
    :special-members: __init__

EclipseAreaModel
----------------

`EclipseAreaModel` returns the geometric part of the eclipse signal on its own: the sky-projected
area of the planet disk that is not hidden behind the star, in units of the squared stellar radius.
The value is :math:`\pi k^2` out of eclipse and zero when the planet is fully behind the star.

The area is not normalised, because it is meant to be multiplied by the planet-star surface
brightness ratio :math:`S_\mathrm{p}/S_\star`. The stellar disk has an area of :math:`\pi` in the
same units, so the planet flux relative to the stellar flux is

.. math::

    \frac{F_\mathrm{p}(t)}{F_\star} = \frac{S_\mathrm{p}(t)}{S_\star} \frac{A(t)}{\pi},

where :math:`A` is the area the model returns. The eclipse depth, :math:`k^2 S_\mathrm{p}/S_\star`,
then follows from the radius ratio and the brightness ratio, and no separate flux ratio parameter
is needed. The brightness ratio can be a constant, a value per passband, or a function of time such
as a phase curve.

.. code-block:: python

    from numpy import pi, linspace
    from pytransit import EclipseAreaModel

    time = linspace(0.4, 0.6, 1000)

    em = EclipseAreaModel()
    em.set_data(time)

    area = em.evaluate(k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi, rstar=1.2)

    sbratio = 0.05                      # Planet-star surface brightness ratio
    flux = 1.0 + sbratio * area / pi    # Light curve normalised to the stellar flux

The model differs from `EclipseModel` in a few other ways:

- The stellar radius `rstar` is a single float, not a value per parameter vector. As with
  `EclipseModel`, the light travel time correction is off by default and turned on by giving `rstar`.
- The radius ratio is a scalar or a 1D vector with one value per parameter vector, not per passband.
  The wavelength dependence belongs to the surface brightness ratio.
- The transit centre can differ between epochs set with the `epids` argument of `set_data`.

.. autoclass:: pytransit.models.eclipse_area_model.EclipseAreaModel
    :members: evaluate
    :special-members: __init__

EclipseSpectroscopyModel
------------------------

The eclipse counterpart of
:class:`~pytransit.models.roadrunner.tsmodel.TransmissionSpectroscopyModel`. It models many
wavelength bins that share a single eclipse, computing the geometry once and reusing it across all
the bins.

The wavelength-dependent brightness of the planet relative to the star is the quantity of interest
in eclipse spectroscopy, so it is the *first* argument of `evaluate` rather than a trailing keyword.
It is given as a 1D array with one value per wavelength bin, or as a 2D array with shape
``(npv, npb)`` when evaluating the model for many parameter vectors. The model always returns a 3D
array with shape ``(npv, npb, npt)``.

.. important::

    The argument `f` is the planet-star *surface brightness* ratio, the ratio of the fluxes per unit
    disk area, and not the ratio of the disk-integrated fluxes, which is ``f * k**2``. The light
    curve is normalised to the combined out-of-eclipse flux of the star and the planet, so the
    eclipse depth is ``f * k**2 / (1 + f * k**2)``. A disk-integrated flux ratio ``fr`` corresponds
    to ``f = fr / k**2``.

.. code-block:: python

    from numpy import pi, linspace, full
    from pytransit import ESModel

    time = linspace(0.4, 0.6, 1000)
    npb = 100

    em = ESModel()
    em.set_data(time)

    sbratios = full(npb, 0.1)  # Eclipse depth of about k**2 * f = 1e-3 in every bin
    flux = em.evaluate(f=sbratios, k=0.1, t0=0.0, p=1.0, a=3.0, i=0.5*pi, rstar=1.2)

.. important::

    The model can apply the **light travel time correction** between the transit and the secondary
    eclipse. The eclipse is observed late by roughly :math:`2 a R_\star / c`, about 40 s for a hot
    Jupiter -- comparable to the timing precision of a good eclipse measurement, so it is not
    negligible. The correction needs a physical stellar radius, given through `rstar` in solar
    radii. It is off by default (``rstar=0``), as in the other eclipse models, so give `rstar` to
    turn it on.

.. autoclass:: pytransit.models.roadrunner.esmodel.EclipseSpectroscopyModel
    :members: evaluate
    :special-members: __init__
