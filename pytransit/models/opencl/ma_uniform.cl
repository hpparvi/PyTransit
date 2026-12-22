/*  Requires MeepMeep's `common.cl`, which the host prepends: it supplies the fp64 pragma, the
 *  constants `PI_R`, `TWO_PI_R`, and `HALF_PI_R`, and the Kepler solver. The floating point type is
 *  set by a -DREAL= build option, with USE_FP64 defined alongside -DREAL=double. Every floating
 *  point literal is cast to REAL, because a bare literal is a double in C.
 */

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

__kernel void uniform_eccentric_pop(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
         __global const REAL *pv_pop, __global const uint *nss, __global const REAL *exptimes, __global const REAL *vajs,
         const uint pv_length, const uint nlc, const uint npb,
         __global REAL *flux){

      uint i_tm = get_global_id(1);    // time vector index
      uint n_tm = get_global_size(1);  // time vector size
      uint i_pv = get_global_id(0);    // parameter vector index
      uint n_pv = get_global_size(0);  // parameter vector population size
      uint gid  = i_pv*n_tm + i_tm;    // global linear index
      uint lcid = lcids[i_tm];         // light curve index
      uint pbid = pbids[lcid];         // passband index
      uint nks = pv_length - 6;        // Number of radius ratios

      __global const REAL *ks = &pv_pop[i_pv*pv_length];
      __global const REAL *pv = &pv_pop[i_pv*pv_length + nks];
      __global const REAL *tt = &vajs[i_pv*9];

      uint ns = nss[lcid];
      REAL exptime = exptimes[lcid];
      REAL toffset, z;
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

      REAL half_window_width = fmax((REAL)0.125, ((REAL)2.0 + k) / tt[1]);
      REAL epoch = floor((times[i_tm] - pv[0] + (REAL)0.5 * pv[1]) / pv[1]);
      REAL t = times[i_tm] - (pv[0] + epoch * pv[1]);

      if (fabs(t) > half_window_width){
          flux[gid] = (REAL)1.0;
      }
      else{
          flux[gid] = (REAL)0.0;
          for(int i=1; i<ns+1; i++){
            toffset = exptime * (((REAL) i - (REAL)0.5)/ (REAL) ns - (REAL)0.5);
            z = z_taylor_tc(t+toffset, tt[0], tt[1], tt[2], tt[3], tt[4], tt[5], tt[6], tt[7], tt[8]);
            flux[gid] += ma_uniform(z, k);
          }
          flux[gid] /= (REAL) ns;
      }
}
