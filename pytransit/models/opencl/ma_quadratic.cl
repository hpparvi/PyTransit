/*  Requires MeepMeep's `common.cl` and `point2d.cl`, and `orbits.cl`, which the host prepends. */

REAL eval_ma_ip(const REAL z, __global const REAL *u,
		 __global const REAL *edt, __global const REAL *let, __global const REAL *ldt,
		 const REAL k, const REAL k0, const REAL k1,
		 const uint nk, const uint nz, const REAL dk, const REAL dz){

  REAL ak, az, omega, ed, le, ld;
  uint ik, iz, it;
  uint i00,i10,i01,i11;

  const REAL u1 = u[0];
  const REAL u2 = u[1];

  if (sign(z) < (REAL)0.0){
    return (REAL)1.0;
  }

  if (k<k0 | k>k1 | z >= (REAL)1.0+k){
    return (REAL)1.0;
  }
  else {
    omega = (REAL)1.0 - u1/(REAL)3.0 - u2/(REAL)6.0;

    ik = floor((k-k0)/dk);
    ak = (k-(k0+ik*dk))/dk;
    iz = floor(z/dz);
    az = (z-(iz*dz))/dz;

    i00 = (ik  )*nz + iz;
    i10 = (ik+1)*nz + iz;
    i01 = (ik  )*nz + (iz+1);
    i11 = (ik+1)*nz + (iz+1);

    ed = edt[i00]*((REAL)1.0-ak)*((REAL)1.0-az)
       + edt[i10]*((REAL)1.0-az)*ak
       + edt[i01]*((REAL)1.0-ak)*az
       + edt[i11]*ak*az;

    le = let[i00]*((REAL)1.0-ak)*((REAL)1.0-az)
       + let[i10]*((REAL)1.0-az)*ak
       + let[i01]*((REAL)1.0-ak)*az
       + let[i11]*ak*az;

    ld = ldt[i00]*((REAL)1.0-ak)*((REAL)1.0-az)
       + ldt[i10]*((REAL)1.0-az)*ak
       + ldt[i01]*((REAL)1.0-ak)*az
       + ldt[i11]*ak*az;

    return (REAL)1.0-(((REAL)1.0-u1-(REAL)2.0*u2)*le + (u1+(REAL)2.0*u2)*ld + u2*ed)/omega;
  }
}

/* The transit model for a population of parameter vectors with a global size (npv, npt).

   The rows of `pv_pop` are [k_0, ..., k_(nk-1), t0, p, a, i, e, w]. */
__kernel void ma_eccentric_pop(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
                     __global const REAL *pv_pop,
                     __global const REAL *ldc_pop,  /* (npv, 2 * npb) */
                     __global const REAL *edt, __global const REAL *let, __global const REAL *ldt,
                     const REAL k0, const REAL k1, const uint nk, const uint nz, const REAL dk, const REAL dz,
                     __global const uint *nss, __global const REAL *exptimes,
                     __global const REAL *xyc,      /* (npv, 2, 5)   */
                     __global const REAL *bbs,      /* (npv, nlc, 2) */
                     const uint pv_length, const uint nlc, const uint npb,
                     __global REAL *flux){
    const uint i_pv = get_global_id(0);        /* parameter vector index */
    const uint i_tm = get_global_id(1);        /* time vector index      */
    const uint gid  = i_pv * get_global_size(1) + i_tm;
    const uint lcid = lcids[i_tm];             /* light curve index      */
    const uint pbid = pbids[lcid];             /* passband index         */
    const uint nks  = pv_length - 6;           /* number of radius ratios */

    __global const REAL *ks = pv_pop + i_pv * pv_length;
    __global const REAL *pv = ks + nks;
    __global const REAL *c  = xyc + i_pv * 10;
    __global const REAL *bb = bbs + (i_pv * nlc + lcid) * 2;
    __global const REAL *ldc = ldc_pop + 2 * (npb * i_pv + pbid);

    /* The window of an invalid parameter vector is NaN. */
    if (isnan(bb[0]) || (nks > 1 && pbid >= nks)){
        flux[gid] = NAN;
        return;
    }

    /* The expansion is valid only near the transit, and must not be evaluated outside the window. */
    const REAL t = folded_time(times[i_tm], pv[0], pv[1]);
    if (!(t >= bb[0] && t <= bb[1])){
        flux[gid] = isnan(t) ? NAN : (REAL)1.0;
        return;
    }

    const REAL k = (nks > 1) ? ks[pbid] : ks[0];
    const uint ns = nss[lcid];
    REAL f = (REAL)0.0;
    for (uint i = 0; i < ns; i++){
        const REAL z = sep_c2(t + sample_offset(i, ns, exptimes[lcid]), c);
        f += eval_ma_ip(z, ldc, edt, let, ldt, k, k0, k1, nk, nz, dk, dz);
    }
    flux[gid] = f / (REAL) ns;
}

/* The transit model with a separate transit centre and period for each light curve.

   The orbits are given per parameter vector and light curve, and `epochs` holds their transit centres
   and periods. */
__kernel void ma_eccentric_pop_ttv(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
                     __global const REAL *ks,       /* (npv,)             */
                     __global const REAL *epochs,   /* (npv, nlc, 2)      */
                     __global const REAL *ldc_pop,  /* (npv, 2 * npb) */
                     __global const REAL *edt, __global const REAL *let, __global const REAL *ldt,
                     const REAL k0, const REAL k1, const uint nk, const uint nz, const REAL dk, const REAL dz,
                     __global const uint *nss, __global const REAL *exptimes,
                     __global const REAL *xyc,      /* (npv, nlc, 2, 5)   */
                     __global const REAL *bbs,      /* (npv, nlc, 2)      */
                     const uint nlc, const uint npb,
                     __global REAL *flux){
    const uint i_pv = get_global_id(0);        /* parameter vector index */
    const uint i_tm = get_global_id(1);        /* time vector index      */
    const uint gid  = i_pv * get_global_size(1) + i_tm;
    const uint lcid = lcids[i_tm];             /* light curve index      */
    const uint pbid = pbids[lcid];             /* passband index         */
    const uint iorb = i_pv * nlc + lcid;       /* orbit index            */

    __global const REAL *c  = xyc + iorb * 10;
    __global const REAL *bb = bbs + iorb * 2;
    __global const REAL *ldc = ldc_pop + 2 * (npb * i_pv + pbid);

    if (isnan(bb[0])){
        flux[gid] = NAN;
        return;
    }

    const REAL t = folded_time(times[i_tm], epochs[2 * iorb], epochs[2 * iorb + 1]);
    if (!(t >= bb[0] && t <= bb[1])){
        flux[gid] = isnan(t) ? NAN : (REAL)1.0;
        return;
    }

    const REAL k = ks[i_pv];
    const uint ns = nss[lcid];
    REAL f = (REAL)0.0;
    for (uint i = 0; i < ns; i++){
        const REAL z = sep_c2(t + sample_offset(i, ns, exptimes[lcid]), c);
        f += eval_ma_ip(z, ldc, edt, let, ldt, k, k0, k1, nk, nz, dk, dz);
    }
    flux[gid] = f / (REAL) ns;
}
