/*  The orbit shared by the uniform, quadratic, and power-2 models.
 *
 *  The planet's position is a Taylor expansion around the transit centre. The host solves the
 *  expansion and the transit window for every parameter vector with MeepMeep in double precision, and
 *  the device evaluates the expansion with MeepMeep's `sep_c2`, as the RoadRunner model does.
 *
 *  Requires MeepMeep's `common.cl` and `point2d.cl`, which the host prepends. They supply `sep_c2`, the
 *  fp64 pragma, and the constant `PI_R`. The floating point type is set by a -DREAL= build option, with
 *  USE_FP64 defined alongside -DREAL=double. Every floating point literal is cast to REAL, because a
 *  bare literal is a double in C.
 */

/* Time from the closest transit centre. The supersampling offsets are added to the folded time, so a
   sample never lands in a neighbouring epoch. */
inline REAL folded_time(REAL t, REAL t0, REAL p){
    return t - (t0 + floor((t - t0 + (REAL)0.5 * p) / p) * p);
}

/* Time of a supersample from the centre of the exposure. */
inline REAL sample_offset(uint i, uint ns, REAL exptime){
    return exptime * (((REAL) i + (REAL)0.5) / (REAL) ns - (REAL)0.5);
}
