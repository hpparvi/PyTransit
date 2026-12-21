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

"""Deprecated module: the model lives in `pytransit.models.eclipse_area_model` as `EclipseAreaModel`."""

import warnings

from astropy.utils.exceptions import AstropyDeprecationWarning

__all__ = ['EclipseModel']


def __getattr__(name):
    if name == 'EclipseModel':
        from .eclipse_area_model import EclipseAreaModel
        warnings.warn('pytransit.models.new_eclipse_model.EclipseModel is deprecated since PyTransit 2.14 and will be '
                      'removed in PyTransit 3.0. Use pytransit.EclipseAreaModel instead.',
                      AstropyDeprecationWarning, stacklevel=2)
        return EclipseAreaModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
