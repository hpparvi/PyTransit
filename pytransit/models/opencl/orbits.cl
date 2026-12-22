/*  Requires MeepMeep's `common.cl`, which the host prepends: it supplies the fp64 pragma, the
 *  constants `PI_R`, `TWO_PI_R`, and `HALF_PI_R`, and the Kepler solver. The floating point type is
 *  set by a -DREAL= build option, with USE_FP64 defined alongside -DREAL=double. Every floating
 *  point literal is cast to REAL, because a bare literal is a double in C.
 */

REAL mean_anomaly_offset(REAL e, REAL w){
    REAL offset = atan2(sqrt((REAL)1.0-e*e) * sin(HALF_PI_R - w), e + cos(HALF_PI_R - w));
    return offset - e*sin(offset);
}

REAL ta_newton(REAL t, REAL t0, REAL p, REAL e, REAL w, REAL ma_offset){
    REAL ma, ea, sta, cta;
    ma = fmod(TWO_PI_R * (t - (t0 - ma_offset * p / TWO_PI_R)) / p, TWO_PI_R);
    ea = ea_from_ma(ma, e);

    sta = sqrt((REAL)1.0-e*e) * sin(ea)/((REAL)1.0-e*cos(ea));
    cta = (cos(ea)-e)/((REAL)1.0-e*cos(ea));
    return atan2(sta, cta);
}

void vajs_from_paiew(REAL p, REAL a, REAL i, REAL e, REAL w, __global REAL *cc){
    REAL f0, f1, f2, f3, f4, f5, f6;
    REAL r0, r1, r2, r3, r4, r5, r6;
    REAL x0, x1, x2, x3, x4, x5, x6;
    REAL y0, y1, y2, y3, y4, y5, y6;
    REAL g, b, c, d;

    REAL dt = (REAL)0.02;
    REAL ae = a*((REAL)1.0 - e*e);
    REAL ci = cos(i);

    REAL mao = mean_anomaly_offset(e, w);

    f0 = ta_newton(-3*dt, (REAL)0.0, p, e, w, mao);
    f1 = ta_newton(-2*dt, (REAL)0.0, p, e, w, mao);
    f2 = ta_newton(  -dt, (REAL)0.0, p, e, w, mao);
    f3 = ta_newton( (REAL)0.0, (REAL)0.0, p, e, w, mao);
    f4 = ta_newton(   dt, (REAL)0.0, p, e, w, mao);
    f5 = ta_newton( 2*dt, (REAL)0.0, p, e, w, mao);
    f6 = ta_newton( 3*dt, (REAL)0.0, p, e, w, mao);

    r0 = ae/((REAL)1.0 + e*cos(f0));
    r1 = ae/((REAL)1.0 + e*cos(f1));
    r2 = ae/((REAL)1.0 + e*cos(f2));
    r3 = ae/((REAL)1.0 + e*cos(f3));
    r4 = ae/((REAL)1.0 + e*cos(f4));
    r5 = ae/((REAL)1.0 + e*cos(f5));
    r6 = ae/((REAL)1.0 + e*cos(f6));

    x0 = -r0*cos(w + f0);
    x1 = -r1*cos(w + f1);
    x2 = -r2*cos(w + f2);
    x3 = -r3*cos(w + f3);
    x4 = -r4*cos(w + f4);
    x5 = -r5*cos(w + f5);
    x6 = -r6*cos(w + f6);

    y0 = -r0*sin(w + f0)*ci;
    y1 = -r1*sin(w + f1)*ci;
    y2 = -r2*sin(w + f2)*ci;
    y3 = -r3*sin(w + f3)*ci;
    y4 = -r4*sin(w + f4)*ci;
    y5 = -r5*sin(w + f5)*ci;
    y6 = -r6*sin(w + f6)*ci;

    cc[0] = y3;

    // First time derivative of position: velocity
    // -------------------------------------------
    g = (REAL)1.0/(REAL)60.0; b = (REAL)9.0/(REAL)60.0; c = (REAL)45.0/(REAL)60.0;

    cc[1] = (g*(x6 - x0) + b*(x1 - x5) + c*(x4 - x2))/dt;
    cc[2] = (g*(y6 - y0) + b*(y1 - y5) + c*(y4 - y2))/dt;

    // Second time derivative of position: acceleration
    // ------------------------------------------------
    g = (REAL)1.0/(REAL)90.0; b = (REAL)3.0/(REAL)20.0; c = (REAL)3.0/(REAL)2.0; d = (REAL)49.0/(REAL)18.0;
    cc[3] = (g*(x0 + x6) - b*(x1 + x5) + c*(x2 + x4) - d*x3)/pown(dt, 2);
    cc[4] = (g*(y0 + y6) - b*(y1 + y5) + c*(y2 + y4) - d*y3)/pown(dt, 2);

    // Third time derivative of position: jerk
    // ---------------------------------------
    g = (REAL)1.0/(REAL)8.0; b = (REAL)1.0; c = (REAL)13.0/(REAL)8.0;
    cc[5] = (g*(x0 - x6) + b*(x5 - x1) + c*(x2 - x4))/pown(dt, 3);
    cc[6] = (g*(y0 - y6) + b*(y5 - y1) + c*(y2 - y4))/pown(dt, 3);

    // Fourth time derivative of position: snap
    // ----------------------------------------
    g = (REAL)1.0/(REAL)6.0; b = (REAL)2.0; c = (REAL)13.0/(REAL)2.0; d = (REAL)28.0/(REAL)3.0;
    cc[7] = (-g*(x0 + x6) + b*(x1 + x5) - c*(x2 + x4) + d*x3)/pown(dt, 4);
    cc[8] = (-g*(y0 + y6) + b*(y1 + y5) - c*(y2 + y4) + d*y3)/pown(dt, 4);
}

__kernel void vajs_from_paiew_v(int pv_length, __global const REAL *pv_pop, __global REAL *vajs){
    uint ipv = get_global_id(0);     // parameter vector index
    uint npv = get_global_size(0);   // parameter vector population size
    uint nks = pv_length - 6;        // Number of radius ratios

    __global const REAL *pv = &pv_pop[ipv*pv_length + nks];
    __global REAL *c = &vajs[ipv*9];

    vajs_from_paiew(pv[1], pv[2], pv[3], pv[4], pv[5], c);
}

REAL z_taylor_tc(const REAL t, const REAL y0, const REAL vx, const REAL vy,
               const REAL ax, const REAL ay, const REAL jx, const REAL jy, const REAL sx, const REAL sy){
    REAL t1, t2, t3, t4, x, y;

    t1 = t;
    t2 = t1 * t1;
    t3 = t2 * t1;
    t4 = t3 * t1;
    x =      vx * t1 + (REAL)0.5 * ax * t2 + jx * t3 / (REAL)6.0 + sx * t4 / (REAL)24.0;
    y = y0 + vy * t1 + (REAL)0.5 * ay * t2 + jy * t3 / (REAL)6.0 + sy * t4 / (REAL)24.0;
    return sqrt(x*x + y*y);
}
