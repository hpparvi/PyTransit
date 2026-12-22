/*  Requires MeepMeep's `common.cl`, which the host prepends: it supplies the fp64 pragma, the
 *  constants `PI_R`, `TWO_PI_R`, and `HALF_PI_R`, and the Kepler solver. The floating point type is
 *  set by a -DREAL= build option, with USE_FP64 defined alongside -DREAL=double. Every floating
 *  point literal is cast to REAL, because a bare literal is a double in C.
 */

REAL mean_anomaly_offset(const REAL e, const REAL w){
    REAL offset = atan2(sqrt((REAL)1.0-e*e) * sin(HALF_PI_R - w), e + cos(HALF_PI_R - w));
    return offset - e*sin(offset);
}

REAL z_iter(const REAL t, const REAL t0, const REAL p, const REAL a,
             const REAL i, const REAL e,  const REAL w, const REAL ma_offset,
             const REAL eclipse){
    REAL Ma, Ea, sta, cta, Ta;

    Ma = fmod(TWO_PI_R * (t - (t0 - ma_offset * p / TWO_PI_R)) / p, TWO_PI_R);
    Ea = ea_from_ma(Ma, e);
    sta = sqrt((REAL)1.0-e*e) * sin(Ea)/((REAL)1.0-e*cos(Ea));
    cta = (cos(Ea)-e)/((REAL)1.0-e*cos(Ea));
    Ta  = atan2(sta, cta);

    if (eclipse * sign(sin(w+Ta)) > (REAL)0.0){
        return a*((REAL)1.0-e*e)/((REAL)1.0+e*cos(Ta)) * sqrt((REAL)1.0 - pow(sin(w+Ta)*sin(i), 2));
    }
    else{
        return -(REAL)1.0;
    }
}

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


__kernel void qpower2_eccentric_pop(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
         __global const REAL *pv_pop, __global const REAL *ldc_pop,
		 __global const uint *nss, __global const REAL *exptimes,
         uint pv_length, uint nlc, uint npb,
         __global REAL *flux){

      uint i_tm = get_global_id(1);    // time vector index
      uint n_tm = get_global_size(1);  // time vector size
      uint i_pv = get_global_id(0);    // parameter vector index
      uint n_pv = get_global_size(0);  // parameter vector population size
      uint gid  = i_pv*n_tm + i_tm;    // global linear index
      uint lcid = lcids[i_tm];         // light curve index
      uint pbid = pbids[lcid];         // passband index
      uint nks = pv_length - 6;

      __global const REAL *ks  = &pv_pop[i_pv*pv_length];
      __global const REAL *pv  = &pv_pop[i_pv*pv_length + nks];
      __global const REAL *ldc = &ldc_pop[2*npb*i_pv + 2*pbid];

      uint ns = nss[lcid];
      REAL exptime = exptimes[lcid];
      REAL toffset, z;
      REAL ma_offset = mean_anomaly_offset(pv[4], pv[5]);
      REAL k = ks[0];

      if (nks > 1){
          if (pbid < nks){
              k = ks[pbid];
            }
            else{
                flux[gid] = NAN;
                return;
            }
      }

      flux[gid] = (REAL)0.0;
      for(int i=1; i<ns+1; i++){
        toffset = exptime * (((REAL) i - (REAL)0.5)/ (REAL) ns - (REAL)0.5);
        z = z_iter(times[i_tm]+toffset, pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], ma_offset, (REAL)1.0);
        flux[gid] += eval_qpower2(z, k, ldc);
      }
      flux[gid] /= (REAL) ns;
}
