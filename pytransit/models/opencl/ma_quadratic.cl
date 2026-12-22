/*  Requires MeepMeep's `common.cl`, which the host prepends: it supplies the fp64 pragma, the
 *  constants `PI_R`, `TWO_PI_R`, and `HALF_PI_R`, and the Kepler solver. The floating point type is
 *  set by a -DREAL= build option, with USE_FP64 defined alongside -DREAL=double. Every floating
 *  point literal is cast to REAL, because a bare literal is a double in C.
 */

REAL z_circular(const REAL t, const REAL t0, const REAL p, const REAL a, const REAL i, const REAL eclipse){
    // ``eclipse`` should be -(REAL)1.0 for an eclipse and (REAL)1.0 for a transit
    REAL cosph = cos(TWO_PI_R*(t-t0)/p);
    REAL sini = sin(i);
    if (eclipse * sign(cosph) > (REAL)0.0){
        return sign(cosph) * a*sqrt((REAL)1.0 - cosph*cosph*sini*sini);
    }
    else{
        return -(REAL)1.0;
    }
}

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


__kernel void ma_eccentric_pop(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
         __global const REAL *pv_pop, __global const REAL *ldc_pop,
		 __global const REAL *edt, __global const REAL *let, __global const REAL *ldt,
		 __global const uint *nss, __global const REAL *exptimes,  __global const REAL *vajs,
         REAL k0, REAL k1, uint nk, uint nz, REAL dk, REAL dz,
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
            flux[gid] += eval_ma_ip(z, ldc, edt, let, ldt, k, k0, k1, nk, nz, dk, dz);
        }
        flux[gid] /= (REAL) ns;
    }
}


__kernel void ma_eccentric_pop_ttv(__global const REAL *times, __global const uint *lcids, __global const uint *pbids,
         __global const REAL *pv_pop, __global const REAL *ldc_pop,
		 __global const REAL *edt, __global const REAL *let, __global const REAL *ldt,
         __global const uint *nss, __global const REAL *exptimes,
        REAL k0, REAL k1, uint nk, uint nz, REAL dk, REAL dz,
        uint pv_length, uint nlc, uint npb,
        __global REAL *flux){

      uint i_tm = get_global_id(1);    // time vector index
      uint n_tm = get_global_size(1);  // time vector size
      uint i_pv = get_global_id(0);    // parameter vector index
      uint n_pv = get_global_size(0);  // parameter vector population size
      uint gid  = i_pv*n_tm + i_tm;    // global linear index
      uint lcid = lcids[i_tm];         // light curve index
      uint pbid = pbids[lcid];         // passband index

      __global const REAL *pv  = &pv_pop[i_pv*pv_length];
      __global const REAL *ldc = &ldc_pop[2*i_pv];
      __global const REAL *pvo = &pv[1+nlc];

      REAL toffset, z;
      uint ns = nss[lcid];
      REAL exptime = exptimes[lcid];
      REAL k  = pv[0];
      REAL tc = pv[1 + lcids[i_tm]];

      flux[gid] = (REAL)0.0;
      for(int i=1; i<ns+1; i++){
        toffset = exptime * (((REAL) i - (REAL)0.5)/ (REAL) ns - (REAL)0.5);
        z = z_circular(times[i_tm]+toffset, tc, pvo[0], pvo[1], pvo[2], (REAL)1.0);
        flux[gid] += eval_ma_ip(z, ldc, edt, let, ldt, k, k0, k1, nk, nz, dk, dz);
      }
      flux[gid] /= (REAL) ns;
}

__kernel void ma_eccentric_pop_tdv(__global const REAL *times, __global const REAL *pv_pop,
         __global const REAL *ldc_pop, __global const int *tid, const int ntr,
		 __global const REAL *edt, __global const REAL *let, __global const REAL *ldt,
		 const int nss, const REAL exptime, const REAL k0, const REAL k1,
		 const uint nk, const uint nz, const REAL dk, const REAL dz, const uint pv_length, __global REAL *flux){

      uint i_tm = get_global_id(1);    // time vector index
      uint n_tm = get_global_size(1);  // time vector size
      uint i_pv = get_global_id(0);    // parameter vector index
      uint n_pv = get_global_size(0);  // parameter vector population size
      uint gid  = i_pv*n_tm + i_tm;    // global linear index

      __global const REAL *pv  = &pv_pop[i_pv*pv_length];
      __global const REAL *ldc = &ldc_pop[2*i_pv];

      REAL toffset, z;
      REAL k   = pv[0];
      REAL tc  = pv[1 + tid[i_tm]];
      REAL pr  = pv[1 + ntr + tid[i_tm]];
      REAL as  = pv[1 + 2*ntr];
      REAL inc = pv[1 + 2*ntr + 1];

      flux[gid] = (REAL)0.0;
      for(int i=1; i<nss+1; i++){
        toffset = exptime * (((REAL) i - (REAL)0.5)/ (REAL) nss - (REAL)0.5);
        z = z_circular(times[i_tm]+toffset, tc, pr, as, inc, (REAL)1.0);
        flux[gid] += eval_ma_ip(z, ldc, edt, let, ldt, k, k0, k1, nk, nz, dk, dz);
      }
      flux[gid] /= (REAL) nss;
}
