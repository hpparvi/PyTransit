/*  Requires MeepMeep's `common.cl` and `point2d.cl`, and `orbits.cl`, which the host prepends. */

REAL ma_uniform(REAL z, REAL k){
    /* Out of transit */
    if ((z < (REAL)0.0) || (z >= (REAL)1.0 + k)){
        return (REAL)1.0;
    }
    /* Full transit by a larger object */
    if ((k > (REAL)1.0) && (z < k - (REAL)1.0)){
        return (REAL)0.0;
    }
    /* Full transit */
    if (z <= (REAL)1.0 - k){
        return (REAL)1.0 - k*k;
    }
#ifndef USE_FP64
    /* The overlap area of the smallest planets is lost to rounding in single precision. */
    if (k < (REAL)0.002){
        return (REAL)1.0;
    }
#endif
    /* Ingress and egress */
    const REAL kap1 = acos(min(((REAL)1.0 - k*k + z*z) / (REAL)2.0 / z, (REAL)1.0));
    const REAL kap0 = acos(min((k*k + z*z - (REAL)1.0) / (REAL)2.0 / k / z, (REAL)1.0));
    const REAL area = sqrt(max((REAL)4.0*z*z - pown((REAL)1.0 + z*z - k*k, 2), (REAL)0.0));
    return (REAL)1.0 - (k*k*kap0 + kap1 - (REAL)0.5 * area) / PI_R;
}

/* The transit model for a population of parameter vectors with a global size (npv, npt).

   The rows of `pv_pop` are [k_0, ..., k_(nk-1), t0, p, a, i, e, w]. */
__kernel void uniform_eccentric_pop(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
                     __global const REAL *pv_pop,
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
        f += ma_uniform(z, k);
    }
    flux[gid] = f / (REAL) ns;
}
