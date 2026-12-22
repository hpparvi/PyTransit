/*  Requires MeepMeep's `common.cl` and `point2d.cl`, and `orbits.cl`, which the host prepends. */

REAL q1n(REAL z, REAL p, REAL c, REAL alpha, REAL g, REAL I_0){
    REAL s = (REAL)1.0-z*z;
    REAL c0 = ((REAL)1.0-c+c*pow(s,g));
    REAL c2 = (REAL)0.5*alpha*c*pow(s, g-(REAL)2.0)*((alpha-(REAL)1.0)*z*z - (REAL)1.0);
    return (REAL)1.0 - I_0*PI_R*p*p*(c0 + (REAL)0.25*p*p*c2 - (REAL)0.125*alpha*c*p*p*pow(s, g-1));
}

REAL q2n(REAL z, REAL p, REAL c, REAL alpha, REAL g, REAL I_0){
    /* The formula depends on 1 - d, 1 - ra, 1 - rb, and 1 - q, which vanish at the last contact and
       would be lost to rounding if calculated from d, ra, rb, and q. They are formed from the
       distance to the contact, x, instead. */
    const REAL x = p - (z - (REAL)1.0);
    const REAL omd = x * (p + (z - (REAL)1.0)) / ((REAL)2.0 * z);
    const REAL omra = (REAL)0.5 * (x + omd);
    const REAL omrb = (REAL)0.5 * omd;
    const REAL omq = clamp((x - omd) / p, (REAL)0.0, (REAL)2.0);
    if (x <= (REAL)0.0 || omd <= (REAL)0.0){
        return (REAL)1.0;
    }

    const REAL d = (REAL)1.0 - omd;
    const REAL ra = (REAL)1.0 - omra;
    const REAL rb = (REAL)1.0 - omrb;
    const REAL q = (REAL)1.0 - omq;
    const REAL sa = omra * ((REAL)2.0 - omra);      /* 1 - ra**2 */
    const REAL sb = omrb * ((REAL)2.0 - omrb);      /* 1 - rb**2 */
    const REAL sq = sqrt(omq * ((REAL)2.0 - omq));  /* sqrt(1 - q**2) */
    const REAL sd = sqrt(omd * ((REAL)2.0 - omd));  /* sqrt(1 - d**2) */
    const REAL aq = (REAL)2.0 * asin(sqrt((REAL)0.5 * omq));    /* acos(q) */
    const REAL ad = (REAL)2.0 * asin(sqrt((REAL)0.5 * omd));    /* acos(d) */
    const REAL w = p * sq;
    const REAL w2 = w * w;
    const REAL dz = -p * q;                         /* d - z */
    const REAL zr = omra - x + p;                   /* z - ra */
    const REAL p2 = p * p;

    const REAL b0 = (REAL)1.0 - c + c * pow(sa, g);
    const REAL b1 = -alpha * c * ra * pow(sa, g - (REAL)1.0);
    const REAL b2 = (REAL)0.5 * alpha * c * pow(sa, g - (REAL)2.0) * ((alpha - (REAL)1.0) * ra * ra - (REAL)1.0);
    const REAL a0 = b0 + b1 * zr + b2 * zr * zr;
    const REAL a1 = b1 + (REAL)2.0 * b2 * zr;
    const REAL J1 = (a0 * dz - ((REAL)2.0 / (REAL)3.0) * a1 * w2
                     + (REAL)0.25 * b2 * dz * ((REAL)2.0 * dz * dz - p2)) * w
                    + (a0 * p2 + (REAL)0.25 * b2 * p2 * p2) * aq;
    const REAL J2 = alpha * c * pow(sa, g - (REAL)1.0) * p2 * p2
                    * ((REAL)0.125 * aq + ((REAL)1.0 / (REAL)12.0) * q * (q * q - (REAL)2.5) * sq);
    const REAL d0 = (REAL)1.0 - c + c * pow(sb, g);
    const REAL d1 = -alpha * c * rb * pow(sb, g - (REAL)1.0);
    const REAL K1 = (d0 - rb * d1) * ad + ((rb * d + ((REAL)2.0 / (REAL)3.0) * sd * sd) * d1 - d * d0) * sd;
    const REAL K2 = ((REAL)1.0 / (REAL)3.0) * c * alpha * pow(sb, g + (REAL)0.5) * omd;
    return (REAL)1.0 - I_0 * (J1 - J2 + K1 - K2);
}

REAL eval_qpower2(REAL z, REAL k, __global const REAL *u){
    REAL I_0 = (u[1] + (REAL)2.0) / (PI_R * (u[1] - u[0] * u[1] + (REAL)2.0));
    REAL g = (REAL)0.5 * u[1];
    REAL flux = (REAL)1.0;
    if (z >= (REAL)0.0){
        if (z <= (REAL)1.0 - k){
            flux = q1n(z, k, u[0], u[1], g, I_0);
        }
        else if(fabs(z - (REAL)1.0) < k){
            flux = q2n(z, k, u[0], u[1], g, I_0);
        }
    }
    return flux;
}

/* The transit model for a population of parameter vectors with a global size (npv, npt).

   The rows of `pv_pop` are [k_0, ..., k_(nk-1), t0, p, a, i, e, w]. */
__kernel void qpower2_eccentric_pop(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
                     __global const REAL *pv_pop,
                     __global const REAL *ldc_pop,  /* (npv, 2 * npb) */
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
        f += eval_qpower2(z, k, ldc);
    }
    flux[gid] = f / (REAL) ns;
}
