# Changelog

## [Unreleased]

### Added

- `AsymmetricLimbModel`, a RoadRunner-type transit model for a planet with different morning and evening limb radii.
- `precision` argument to `QuadraticModelCL`, `UniformModelCL`, and `QPower2ModelCL`, which selects between single
  (the default) and double precision as in `RoadRunnerModelCL`.
- Epoch-dependent transit centres in `RoadRunnerModelCL`, `UniformModel`, `QPower2Model`, `EclipseModel`,
  `ChromosphereModel`, and `GeneralModel`, given with `epids` and an `(npv, nep)` `t0` as in `RoadRunnerModel`.

### Changed

- `QuadraticModelCL`, `UniformModelCL`, and `QPower2ModelCL` use the same MeepMeep orbit as the Numba models.
- `QuadraticModel` accepts a `t0` shared by all the epochs, and scalar parameters in a population.
- **Breaking**: the RoadRunner-type models, `RoadRunnerModelCL`, and `GeneralModel` raise a `ValueError` if the number of
  zero epochs in `t0` does not match the data. A population needs `p` as an array.
- `TransitModel.set_data` raises a `ValueError` for `epids` without an index for each light curve.

### Removed

- `OCLTDVLPF`, which called a nonexistent transit model method and could not be evaluated.

### Fixed

- `GravityDarkenedModel` reading past the end of its flux table for surface temperatures at or above `tmax`.
- `GravityDarkenedModel` reading invalid limb darkening coefficients for the second and later passbands, and for a model
  with more filters than the data has passbands.
- `GravityDarkenedModel` using the radius ratio of the first passband for the mean brightness behind the planet, and for
  the whole model in `evaluate_brute`, and reading out of bounds when the planet misses the star.
- `GravityDarkenedModel.visualize` failing with a label parsing error.
- `RoadRunnerModel`, `RoadRunnerModelCL`, `OblatePlanetModel`, and `GravityDarkenedModel` transits clipped for a
  passband with a larger radius ratio than the first one.
- `RoadRunnerModel` and `OblatePlanetModel` reading invalid zero epochs for a `t0` shared by several epochs, and
  `TSModel` for a scalar `t0` shared by several parameter vectors.
- `RoadRunnerModel` and `OblatePlanetModel` raising a `ZeroDivisionError` for radius ratios below 1e-6, and
  `RoadRunnerModelCL` returning NaN for radius ratios of about 1e-4 and below.
- `RoadRunnerModel`, `OblatePlanetModel`, and `TSModel` raise a `ValueError` for orbital parameter arrays whose size
  does not match the number of parameter vectors, instead of reading past their ends.
- `QuadraticModelCL`, `UniformModelCL`, and `QPower2ModelCL` errors of up to hundreds of ppm on wide or eccentric
  orbits, returning fluxes for the old data after `set_data`, and reading out of bounds for NaN parameters.
- `RoadRunnerModelCL` returning finite fluxes for a NaN `p` or `e`, and the OpenCL models failing for a zero period.
- Numba models returning a light curve without a transit, or raising a `ZeroDivisionError`, for NaN or infinite
  parameters, a zero period, or an invalid orbit (`a <= 1`, `e < 0`, or `e >= 1`). They now return NaN or infinite fluxes.
- `RoadRunnerModelCL` returning NaN for `e` given without `w`, and failing for a scalar `t0` with other parameters as arrays.
- `QuadraticModel`, `QPower2Model`, and `GeneralModel` reading invalid limb darkening coefficients for a population given
  only one set of them. They now raise a `ValueError`.
- `GeneralModel` using the first transit centre for all the light curves when given several.
- `QuadraticModelCL.evaluate_pv_ttv` failing with `tdv=True`, and using the coefficients of the first passband for all.
- `QPower2ModelCL` giving wrong fluxes next to the last contact.
- `BaseLPF.remove_outliers` leaving the likelihoods, baselines, and the transit indices of `TTVLPF` with the old data, which
  gave invalid likelihoods or an exception.
- `BaseLPF.remove_transits` raising a `TypeError`. It also creates the likelihood and baseline models again, keeps the
  priors where possible, and raises a `ValueError` if a passband would be left without data.
- `OCLBaseLPF`, `OCLTTVLPF`, and `TESSCLTTVLPF`, which could not be evaluated. `OCLTTVLPF.transit_model` now returns the
  fluxes with a shape `(npv, npt)`, as the other LPFs do.
- `LegendreBaseline` writing past the end of its work array.
- `UniformModelCL` errors of up to 500 ppm for radius ratios within 0.001 of 0.5.

## [2.14.0] - 2026-12-21

### Added

- `rstar` argument to `EclipseModel.evaluate`, which delays the eclipse by the light travel time. The default,
  0, applies no delay.

### Changed

- `EclipseSpectroscopyModel.evaluate` accepts a 1D `f` and broadcasts scalar orbital parameters over the
  parameter vectors.
- `pytransit.models.new_eclipse_model.EclipseModel` is renamed `EclipseAreaModel`, moved to
  `pytransit.models.eclipse_area_model`, and exported from `pytransit`.
- **Breaking**: The `rstar` default of `EclipseSpectroscopyModel.evaluate` and `EclipseAreaModel.evaluate` changed
  from 1.0 to 0.0, which applies no light travel time delay.

### Fixed

- `EclipseAreaModel` indexing `t0` through the passband indices instead of the epoch indices, and returning wrong
  values for scalar orbital parameters combined with a vector of radius ratios.
- `EclipseModel.evaluate` failing for an integer `t0`, a vector `fr`, and a per-passband `k` combined with `fr` or
  `multiplicative`; `fr` can now also be given per passband.
- `EclipseAreaModel` and `EclipseSpectroscopyModel` returning finite values for an eccentricity of one or above.

### Deprecated

- `pytransit.models.new_eclipse_model.EclipseModel`; use `pytransit.EclipseAreaModel`.

## [2.13.1] - 2026-12-20

### Changed

- MeepMeep >= 1.2.2 is now required.
- `RoadRunnerModel`, `TSModel`, `OblatePlanetModel`, and `RoadRunnerModelCL` raise a `TypeError` at creation for a
  custom limb darkening function that is not Numba-compiled, instead of a Numba typing error at evaluation.
- `GeneralModel` uses the same orbit calculation as the other models: errors for eccentric orbits drop from up to
  a few hundred ppm to below 1 ppm, and out-of-transit points are much faster to evaluate.

### Fixed

- `GeneralModel` returning NaN on the far side of the orbit and a transit at secondary eclipse, clipping
  supersampled exposures, and giving finite flux for a NaN `t0`, `p`, `e`, or `w`.
- `UniformModel`, `EclipseModel`, and `QPower2Model` supersampled transits clipped for exposures longer than
  0.05 d, and for a passband with a larger radius ratio than the first one.
- `LDTkLDModel` turning transits into brightenings (since 2.9.2), swapping `teff` and `logg` in the intensity
  profile lookup (since 2.6), and reading invalid profiles at or above the upper edges of the stellar grid.
- `QuadraticModel` and `UniformModel` clipping long events, such as eclipses with a radius ratio above one, to a
  part of their duration.

## [2.13.0] - 2026-11-26

### Added

- `nthreads` argument to `QuadraticModel` and `ChromosphereModel`, which evaluates a single light curve in parallel.

### Changed

- `QuadraticModel` is 20-35% faster and computes its elliptic integrals to double precision (was 1e-8).
- `QuadraticModel` with `nthreads > 1` scales to about 7x on 8 threads (was 3.5x) and no longer slows down
  short light curves.
- `ChromosphereModel` is 2-3.5 times faster per thread and accurate to double precision (was 1e-8), but runs on
  one thread unless `nthreads` is set (it used all of them).

### Fixed

- `RoadRunnerModel`, `TSModel`, `OblatePlanetModel`, and `RoadRunnerModelCL` transits too shallow for radius
  ratios above 0.5, and errors of up to 0.1% between 0.45 and 0.5.
- `QuadraticModel` errors of up to 45 ppm next to `z = k`, 15 ppm next to `z = 1 - k`, and 100 ppm for radius
  ratios within 1e-4 of 0.5, and a `ZeroDivisionError` or wrong flux at exactly `z = 1 - k`.
- `QuadraticModel` supersampled transits clipped for exposures longer than 0.05 d, and for a passband with a
  larger radius ratio than the first one.
- `QuadraticModel` raising a `ZeroDivisionError` or returning NaN instead of infinite flux for a NaN parameter.
- `ChromosphereModel` returning no transit at exactly `z = 1 - k`, NaN at `z = k` and for radius ratios above one,
  and errors of up to 140 ppm for eccentric orbits.

## [2.12.0] - 2026-11-20

### Added

- `pytransit.models.limb_darkening.ld_evaluator`, a cached compiled evaluator of a limb darkening law and its integral.

### Changed

- `RoadRunnerModel`, `TSModel`, `OblatePlanetModel`, and `RoadRunnerModelCL` space the mean intensity
  table in the square root of the distance to the limb contacts; fluxes change at the ppm level and `ng` must be >= 12.
- The default `ng` of `RoadRunnerModel`, `TSModel`, `OblatePlanetModel`, and `RoadRunnerModelCL` is 39
  (was 100).
- `RoadRunnerModel` is about twice as fast for a short light curve.
- `RoadRunnerModel` and `OblatePlanetModel` build their per-parameter-vector tables in parallel with `nthreads > 1`.

## [2.11.0] - 2026-11-19

### Added

- `BFModel`, a brute-force transit model that integrates the stellar brightness numerically, for testing the other
  models. It supports oblate planets and stars, radial profiles or arbitrary 2D brightness functions, and an exact
  Keplerian orbit.
- `covariate_names` for `LCData`, `LCDataGroup`, `RVData`, and `RVDataGroup`, naming the covariate columns.

### Changed

- `celerite` is an optional dependency, imported only when a Gaussian process log-likelihood
  (`CeleriteLogLikelihood`, `lnlikelihood='celerite'`) is created.
- `downsample_time_1d`, `downsample_time_2d`, and `tesslpf.downsample_time` are plain Python functions that can no
  longer be called from Numba-compiled code, and the first two raise a `ValueError` for invalid input.
- `DiffEvol` accepts a NumPy `Generator` as `seed`.
- The `pytransit.utils` docstrings follow the numpydoc format and document the units and approximations.

### Fixed

- `ellipsoidal_variation_amplitude` dividing by `3 - g` instead of `3 - u` (Morris 1985).
- The default `r` of `reflected_fr`, `flux_ratio`, `solve_teq`, and `solve_ab` being the Lambertian phase integral
  (1.5) instead of its inverse (2/3), which overestimated the reflected light by a factor of 2.25.
- `thermal_fr` and `solve_teq` adding the internal temperature `ti` to the equilibrium temperature linearly instead
  of as `(Teq**4 + ti**4)**(1/4)`.
- `solve_redistribution` always raising a `TypeError`. It now accepts `r` and `ti`, and returns NaN when no
  redistribution factor between 1/4 and 2/3 matches the flux ratio.
- `phasecurves.emission` failing for every `Filter`. The passband integration is now photon-weighted.
- `downsample_time_1d` and `downsample_time_2d` writing past the end of their output arrays, including points outside
  `tmin`-`tmax`, giving empty bins a zero value, and failing for 1D values in `downsample_time_2d`.
- `DiffEvol(seed=...)` and `numpy.random.seed` not making `DiffEvol` and `optimize_global` reproducible, since the
  trial vectors used Numba's separate generator. `DiffEvol` now has its own generator and leaves the global one alone.
- `DiffEvol.optimize` raising `UnboundLocalError` when the population converged in the first generation, and
  `DiffEvol` evaluating the initial population without the pool.
- `KeplerLC` removing the wrong orbits when the orbit numbers have gaps, giving NaN fluxes for transits without
  out-of-transit points, and mis-slicing unsorted data; and `KeplerLC.remove_common_orbits` failing with NumPy 2.
- `pytransit.utils.constants` assigning the Neptune radius uncertainties to `mnep_e` instead of `rnep_e` and
  `rnep_eq_e`.

## [2.10.1] - 2026-10-20

### Added

- `GravityDarkenedModel.evaluate`, the supported replacement for the deprecated `evaluate_ps`. It also accepts a
  scalar `k` and a list `ldc`.

### Changed

- **Breaking**: The `GravityDarkenedModel` default resolution is now `sres=160, pres=20` (was `sres=80, pres=5`),
  reducing the model error from about 165 ppm to 30-50 ppm at about five times the cost.

### Fixed

- `GravityDarkenedModel` computing the planet-star overlap as if the flattened star were circular, which delayed the
  contacts of paths crossing near the stellar poles and gave errors of up to ~300 ppm for misaligned orbits.
- `GravityDarkenedModel.evaluate_brute(plot=True)` drawing the star upside down relative to the planet's path.

## [2.10.0] - 2026-10-19

### Changed

- `TSModel` is about four times faster with many wavelength bins, and with `nthreads > 1` parallelises over the bins
  instead of the exposures.

### Fixed

- `TSModel` with `nthreads > 1` summing each in-transit exposure once per wavelength bin, giving fluxes near `npb`.

## [2.9.3] - 2026-10-15

### Changed

- The package version is now derived from Git tags with `setuptools-scm` instead of being hard-coded.
- Updated the RoadRunner documentation for the quadrature-based model, with new figures of the quadrature nodes and
  the mean intensity table.

### Fixed

- The Read the Docs build, which pointed at the old `doc/` directory and lacked some Sphinx extensions.
- A `SyntaxWarning` from an invalid escape sequence in the `BaseLPF.add_as_prior` docstring.

## [2.9.2] - 2026-09-08

### Added

- `LCDataGroup.plot` for plotting light curves in a filterable, annotated grid.
- Robust running-median outlier removal: `LCData.outlier_mask`, `LCData.remove_outliers`, and
  `LCDataGroup.remove_outliers`.
- Interactive marking and removal of bad light curves in `LCDataGroup` (`mark_for_removal`, `remove_marked`, etc.).
- `add_time_covariates` for `LCData` and `LCDataGroup` to model polynomial time trends via the covariates.
- `LCData.linear_model` and `LCDataGroup.lcslices`.
- `ncores` and `start_method` arguments to `optimize_global` and `sample_mcmc` for automatic, fork-safe process pools.

### Changed

- The RoadRunner models now use Gauss quadrature instead of stellar disk annuli. The new accuracy parameter is `nq`;
  `nz`, `nzin`, `nzlimb`, `zcut`, `precompute_weights`, `klims`, and `nk` are deprecated and ignored.
- `RoadRunnerModelCL` uses the same quadrature and the MeepMeep orbit as the Numba model, and accepts a `precision`
  argument (`'single'` or `'double'`).
- 1D radius ratio arrays are interpreted consistently by the Numba and OpenCL RoadRunner models.
- `optimize_global` and `sample_mcmc` raise a `ValueError` when a pool is combined with `vectorize=True`, and attach
  the pool only for the duration of the call.

### Fixed

- RoadRunner models now return NaN instead of raising for invalid radius ratios.
- RoadRunner population evaluation with 1D radius ratio arrays, scalar `e` and `w`, and 1D `t0` vectors.
- RoadRunner radius ratio weight table indexing and small-planet profile lookup.
- Single sample counts and exposure times are now broadcast to all light curves.
- The OpenCL models defaulted the exposure times to one day instead of zero.
- Importing an OpenCL model no longer silences PyOpenCL compiler warnings process-wide.
- NumPy 2 incompatibilities in `pytransit.lpf`.
- `ParameterSet` and `LogPosteriorFunction` pickling, which made pool-based runs hang.

## [2.9.1] - 2026-08-24

### Added

- `LCData` and `LCDataGroup` light curve containers in `pytransit.utils.io`.
- `RVData` and `RVDataGroup` radial velocity containers in `pytransit.utils.io`.

## [2.9.0] - 2026-08-18

### Added

- `LSTSQBaseline`, a parameterless baseline fitted by linear least squares at every evaluation.
- Analytic disk-integrated intensity functions for all limb darkening models.
- `exact_areas`, `exact_ld`, and `nannuli` options to `OblatePlanetModel`.
- Exact and θ-sampled ellipse-circle intersection area routines.
- Support for non-transiting planets in `RVLPF`.

### Changed

- **Breaking**: `RVLPF` and `RVModel` require `rvis` and `is_transiting` arguments, `tc_{i}` is renamed `t0_{i}`,
  and the reference time is now `floor(min(times))`.
- The limb darkening models moved from `pytransit.models.numba.ldmodels` to `pytransit.models.limb_darkening`.
- The `RoadRunnerModel` `small_planet_limit` default changed from 0.05 to 0.01.
- Improved the RoadRunner model parallelization and thread count handling.
- Improved the `OblatePlanetModel` weight calculations and bounding box handling.

### Fixed

- Incorrect scanline ellipse-circle intersection areas for some geometries.
- `BaseLPF.remove_outliers` left the covariates inconsistent with the clipped data.
- `BaseLPF` covariate standardisation.

### Deprecated

- `pytransit.models.numba.ldmodels`, in favour of `pytransit.models.limb_darkening`.

## [2.8.1] - 2026-06-21

### Fixed

- Broken tests.

## [2.8.0] - 2026-06-19

### Changed

- **Breaking**: The Numba `QuadraticModel`, `UniformModel`, `QPower2Model`, `ChromosphereModel`, and `EclipseModel`
  no longer have an `evaluate_pv` method; use `evaluate` instead.
- All the models use the MeepMeep 1.0 API.
- The RoadRunner-family models use transit bounding boxes.

### Fixed

- Eclipse model bounding box calculations.

## [2.7.1] - 2026-05-07

### Added

- `pytransit.models.new_eclipse_model.EclipseModel`, a multiplicative secondary eclipse model.

## [2.7.0] - 2026-04-27

### Added

- `EclipseSpectroscopyModel` for modelling eclipse spectroscopy.

## [2.6.19] - 2026-03-18

### Changed

- NumPy >= 2.0 is now required.

## [2.6.18] - 2026-01-28

### Changed

- Package data is accessed with `importlib.resources` instead of the deprecated `pkg_resources`.

### Fixed

- `RoadRunnerModel` flux array indexing and bounding box handling, broken in 2.6.17.

## [2.6.17] - 2025-11-27

### Changed

- Improved the `RoadRunnerModel` transit bounding box calculation for eccentric orbits.

## [2.6.16] - 2025-10-29

### Fixed

- NumPy 2.0 incompatibilities.

## [2.6.9] - 2025-07-22

### Changed

- Improved `TSModel` accuracy by using a first-order Taylor series expansion of the planet-star intersection area. The
  error in transit depth estimates should now be ~1 ppm for Jupiter-sized planets and below this for smaller planets.
- Fixed issues with Numpy 2.0.

## [2.6.0] - 2024-02-01

### Added

- *TSModel:* An extremely fast transit model for transmission spectroscopy. The model is based on the RoadRunnerModel and can use any 
  rotationally symmetric function to model stellar limb darkening.
- *LDTkLDM:* A RoadRunnerModel limb darkening model that uses directly stellar intensity profiles created by the LDTk. The model is
  parameterised by the effective stellar temperature, surface gravity, and metallicity. This should be quite valuable for transmission
  spectroscopy since the number of limb darkening parameters is independent of the number of passbands.

## [2.4.0] - 2020-10-14

### Added

- *EclipseModel:* an easy-to-use secondary eclipse model.

## [2.3.0] - 2020-09-16

### Added

 - *OblateStarModel:* transit model to model transits over rapidly rotating gravity-darkened stars by Barnes (2009).
   This is an initial release of the model (only a CPU version works at the moment) but I expect to 
   have it on-par with the rest of the models by v2.4.
 
### Changed

 - Renamed the *Swift* transit model introduced in v2.1 to *RoadRunner* transit model.
 - Fixed several *RoadRunner* model issues caused by the transition to calculating the
   projected distances using Taylor series expansion.
 - Changed several of the OpenCL models use the Taylor series expansion approach to calculate
   the projected distances.
 - Lots of minor bug fixes.

## [2.2.0] - 2020-09-13

PyTransit version 2.2 now calculates the normalized planet-star distances using a Taylor series expansion
of the x, and y positions in the sky plane (Parviainen and Korth, 2020, submitted to MNRAS). This gives a 
significant speed boost in transit model evaluation that is especially noticeable for eccentric orbits. 

## [2.1.0] - 2020-07-07

PyTransit version 2.1 adds a new transit model named *swift* that can use any Python callable to model the stellar
limb darkening while still giving equal or better performance than the analytical quadratic transit
model.

### Added

- *Swift* transit model (Parviainen, submitted) to allow fast and flexible transit modelling with
  any radially symmetric limb darkening model.

## [2.0.0] - 2020-07-07

PyTransit Version 2 removes the Fortran dependencies in v1 by implementing all the transit models
in *numba*-accelerated Python. Version 2 also adds a number of new transit models, and implements
most models both in CPU and GPU versions.

### Added
- New API that is consistent across all transit models.

### Changed
- Nearly everything.

## [1.0.0 beta] - 2014-09-02

PyTransit 1.0 implements the quadratic model by Mandel & Agol and the general model by 
Giménez with special optimisation that significantly improve the model evaluation speed.

## Early history - 2010

The first version of PyTransit saw light in 2010. It implemented the transit model for general
limb darkening law by Giménez and was used in 20-30 papers before the public release of v1.0.