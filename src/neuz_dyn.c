/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_dyn - dynamics of neurons.
 */

#include <neuz/neuz_dyn.h>

/* leaky integrator: tau dx/dt = -x + z. */

static void _nzDynLeakyInit(double *x, const double *prm){ x[0] = 0; }
static double _nzDynLeakyDTMax(const double *prm){ return prm[0]; }
static void _nzDynLeakyF(const double *x, double z, double *dx, const double *prm){
  dx[0] = ( z - x[0] ) / prm[0];
}
static void _nzDynLeakyJac(const double *x, double z, double *jx, double *jz, const double *prm){
  jx[0] = -1 / prm[0];
  jz[0] =  1 / prm[0];
}

const nzDynCom nz_dyn_leaky = {
  "leaky", 1, 1, { "tau" }, { 1.0 }, "tanh",
  _nzDynLeakyInit, _nzDynLeakyDTMax, _nzDynLeakyF, _nzDynLeakyJac,
};

/* Matsuoka's neural oscillator:
 * tau dx/dt = -x - b v + z, T dv/dt = -v + max(0,x). (prm: tau, T, b) */

static void _nzDynMatsuokaInit(double *x, const double *prm){ x[0] = x[1] = 0; }
static double _nzDynMatsuokaDTMax(const double *prm){ return 0.2 * zMin( prm[0], prm[1] ); }
static void _nzDynMatsuokaF(const double *x, double z, double *dx, const double *prm){
  dx[0] = ( -x[0] - prm[2] * x[1] + z ) / prm[0];
  dx[1] = ( -x[1] + ( x[0] > 0 ? x[0] : 0 ) ) / prm[1];
}
static void _nzDynMatsuokaJac(const double *x, double z, double *jx, double *jz, const double *prm){
  jx[0] = -1 / prm[0];
  jx[1] = -prm[2] / prm[0];
  jx[2] = ( x[0] > 0 ? 1 : 0 ) / prm[1];
  jx[3] = -1 / prm[1];
  jz[0] = 1 / prm[0];
  jz[1] = 0;
}

const nzDynCom nz_dyn_matsuoka = {
  "matsuoka", 2, 3, { "tau", "T", "b" }, { 0.05, 0.6, 2.5 }, "relu",
  _nzDynMatsuokaInit, _nzDynMatsuokaDTMax, _nzDynMatsuokaF, _nzDynMatsuokaJac,
};

/* FitzHugh-Nagumo model:
 * dv/dt = v - v^3/3 - w + z, tau dw/dt = v + a - b w. (prm: a, b, tau) */

/* the resting state is found by Newton's method on v - v^3/3 - (v+a)/b = 0. */
static void _nzDynFHNInit(double *x, const double *prm){
  int i;
  double v = -1, g, dg;

  for( i=0; i<ZM_MAX_ITER_NUM; i++ ){
    g = v - v*v*v/3 - ( v + prm[0] ) / prm[1];
    dg = 1 - v*v - 1 / prm[1];
    if( zIsTiny( dg ) || fabs( g ) < zTOL * 1.0e-3 ) break;
    v -= g / dg;
  }
  x[0] = v;
  x[1] = ( v + prm[0] ) / prm[1];
}
static double _nzDynFHNDTMax(const double *prm){ return 0.05; }
static void _nzDynFHNF(const double *x, double z, double *dx, const double *prm){
  dx[0] = x[0] - x[0]*x[0]*x[0]/3 - x[1] + z;
  dx[1] = ( x[0] + prm[0] - prm[1] * x[1] ) / prm[2];
}
static void _nzDynFHNJac(const double *x, double z, double *jx, double *jz, const double *prm){
  jx[0] = 1 - x[0]*x[0];
  jx[1] = -1;
  jx[2] = 1 / prm[2];
  jx[3] = -prm[1] / prm[2];
  jz[0] = 1;
  jz[1] = 0;
}

const nzDynCom nz_dyn_fhn = {
  "fhn", 2, 3, { "a", "b", "tau" }, { 0.7, 0.8, 12.5 }, "identity",
  _nzDynFHNInit, _nzDynFHNDTMax, _nzDynFHNF, _nzDynFHNJac,
};

/* Hodgkin-Huxley model (V [mV], t [ms]).
 * C dV/dt = z - gNa m^3 h (V-ENa) - gK n^4 (V-EK) - gL (V-EL), dq/dt = a_q(V) (1-q) - b_q(V) q (q=m,h,n).
 * (prm: C, gNa, gK, gL, ENa, EK, EL) */

/* u / ( 1 - exp(-u/10) ) and its derivative, which have a removable singularity at u = 0. */
static double _nzDynHHG(double u){
  return fabs( u ) < 1.0e-6 ? 10 + 0.5 * u : u / ( 1 - exp( -0.1*u ) );
}
static double _nzDynHHDG(double u){
  double e, d;
  if( fabs( u ) < 1.0e-6 ) return 0.5 + u / 60;
  e = exp( -0.1*u );
  d = 1 - e;
  return ( d - 0.1 * u * e ) / ( d * d );
}

/* rate constants and their derivatives with respect to V. */
static void _nzDynHHRate(double v, double a[3], double b[3], double da[3], double db[3]){
  double e;

  a[0] = 0.1 * _nzDynHHG( v + 40 );    da[0] = 0.1 * _nzDynHHDG( v + 40 );
  e = exp( -( v + 65 ) / 18 );
  b[0] = 4 * e;                        db[0] = -4 * e / 18;
  e = exp( -( v + 65 ) / 20 );
  a[1] = 0.07 * e;                     da[1] = -0.07 * e / 20;
  b[1] = 1 / ( 1 + exp( -( v + 35 ) / 10 ) );
                                       db[1] = 0.1 * b[1] * ( 1 - b[1] );
  a[2] = 0.01 * _nzDynHHG( v + 55 );   da[2] = 0.01 * _nzDynHHDG( v + 55 );
  e = exp( -( v + 65 ) / 80 );
  b[2] = 0.125 * e;                    db[2] = -0.125 * e / 80;
}

static void _nzDynHHInit(double *x, const double *prm){
  double a[3], b[3], da[3], db[3];
  int i;

  x[0] = -65;
  _nzDynHHRate( x[0], a, b, da, db );
  for( i=0; i<3; i++ ) x[i+1] = a[i] / ( a[i] + b[i] );
}
static double _nzDynHHDTMax(const double *prm){ return 0.01; }
static void _nzDynHHF(const double *x, double z, double *dx, const double *prm){
  double a[3], b[3], da[3], db[3], m3h, n4;
  int i;

  _nzDynHHRate( x[0], a, b, da, db );
  m3h = x[1]*x[1]*x[1]*x[2];
  n4 = x[3]*x[3]*x[3]*x[3];
  dx[0] = ( z - prm[1]*m3h*( x[0] - prm[4] ) - prm[2]*n4*( x[0] - prm[5] ) - prm[3]*( x[0] - prm[6] ) ) / prm[0];
  for( i=0; i<3; i++ )
    dx[i+1] = a[i] * ( 1 - x[i+1] ) - b[i] * x[i+1];
}
static void _nzDynHHJac(const double *x, double z, double *jx, double *jz, const double *prm){
  double a[3], b[3], da[3], db[3], m2, n3;
  int i;

  _nzDynHHRate( x[0], a, b, da, db );
  memset( jx, 0, sizeof(double)*16 );
  m2 = x[1]*x[1];
  n3 = x[3]*x[3]*x[3];
  jx[0] = -( prm[1]*m2*x[1]*x[2] + prm[2]*n3*x[3] + prm[3] ) / prm[0];
  jx[1] = -3 * prm[1]*m2*x[2]*( x[0] - prm[4] ) / prm[0];
  jx[2] = -prm[1]*m2*x[1]*( x[0] - prm[4] ) / prm[0];
  jx[3] = -4 * prm[2]*n3*( x[0] - prm[5] ) / prm[0];
  for( i=0; i<3; i++ ){
    jx[(i+1)*4]       = da[i] * ( 1 - x[i+1] ) - db[i] * x[i+1];
    jx[(i+1)*4+(i+1)] = -( a[i] + b[i] );
  }
  jz[0] = 1 / prm[0];
  jz[1] = jz[2] = jz[3] = 0;
}

const nzDynCom nz_dyn_hh = {
  "hh", 4, 7, { "C", "gNa", "gK", "gL", "ENa", "EK", "EL" }, { 1, 120, 36, 0.3, 50, -77, -54.387 }, "identity",
  _nzDynHHInit, _nzDynHHDTMax, _nzDynHHF, _nzDynHHJac,
};

static const nzDynCom *_nz_dyn_list[] = {
  &nz_dyn_leaky, &nz_dyn_matsuoka, &nz_dyn_fhn, &nz_dyn_hh, NULL,
};

/* find built-in dynamics by its name. */
const nzDynCom *nzDynQuery(const char *name)
{
  const nzDynCom **dp;

  for( dp=_nz_dyn_list; *dp; dp++ )
    if( strcmp( (*dp)->typestr, name ) == 0 ) return *dp;
  ZRUNERROR( NZ_ERR_UNKNOWN_DYN, name );
  return NULL;
}

/* set dynamics with parameters. */
nzDyn *nzDynSet(nzDyn *dyn, const nzDynCom *com, const double *prm)
{
  int i;

  dyn->com = com;
  for( i=0; i<NZ_DYN_PRM_MAX; i++ )
    dyn->prm[i] = !com ? 0 : prm && i < com->prm_num ? prm[i] : com->prm_default[i];
  return dyn;
}

/* number of Euler substeps. */
int nzDynSubstepNum(const nzDyn *dyn, double dt)
{
  int n;

  n = (int)ceil( dt / dyn->com->dtmax( dyn->prm ) - zTOL );
  return n < 1 ? 1 : n;
}

/* size of the work array. */
int nzDynWorkSize(const nzDyn *dyn, double dt)
{
  return ( nzDynSubstepNum( dyn, dt ) + 4 ) * dyn->com->state_num + dyn->com->state_num * dyn->com->state_num;
}

/* one time step of dynamics. */
void nzDynStep(const nzDyn *dyn, const double *x, double z, double dt, double *xn)
{
  double dx[NZ_DYN_STATE_MAX], h;
  int i, j, n;

  n = nzDynSubstepNum( dyn, dt );
  h = dt / n;
  if( xn != x ) memcpy( xn, x, sizeof(double)*dyn->com->state_num );
  for( i=0; i<n; i++ ){
    dyn->com->f( xn, z, dx, dyn->prm );
    for( j=0; j<dyn->com->state_num; j++ ) xn[j] += h * dx[j];
  }
}

/* states at the substeps are stored in the work array. */
static int _nzDynSubsteps(const nzDyn *dyn, const double *x, double z, double dt, double *work, double *h)
{
  double dx[NZ_DYN_STATE_MAX];
  int i, j, n, k;

  k = dyn->com->state_num;
  n = nzDynSubstepNum( dyn, dt );
  *h = dt / n;
  memcpy( work, x, sizeof(double)*k );
  for( i=0; i<n; i++ ){
    dyn->com->f( work+i*k, z, dx, dyn->prm );
    for( j=0; j<k; j++ ) work[(i+1)*k+j] = work[i*k+j] + *h * dx[j];
  }
  return n;
}

/* vector-Jacobian product of a time step. */
/* x_{s+1} = x_s + h f(x_s, z) gives g_s = g_{s+1} + h (df/dx)^T g_{s+1} and gz += h (df/dz)^T g_{s+1}. */
void nzDynStepVJP(const nzDyn *dyn, const double *x, double z, double dt, const double *gxn, double *gx, double *gz, double *work)
{
  double h, *jx, *jz, *g, *gn;
  int i, j, l, n, k;

  k = dyn->com->state_num;
  n = _nzDynSubsteps( dyn, x, z, dt, work, &h );
  jx = work + (n+1)*k;
  jz = jx + k*k;
  g = jz + k;
  gn = g + k;
  memcpy( gn, gxn, sizeof(double)*k );
  for( i=n-1; i>=0; i-- ){
    dyn->com->jac( work+i*k, z, jx, jz, dyn->prm );
    for( j=0; j<k; j++ ){
      g[j] = gn[j];
      for( l=0; l<k; l++ ) g[j] += h * jx[l*k+j] * gn[l];
      *gz += h * jz[j] * gn[j];
    }
    memcpy( gn, g, sizeof(double)*k );
  }
  for( j=0; j<k; j++ ) gx[j] += gn[j];
}

/* Jacobian-vector product of a time step. */
void nzDynStepJVP(const nzDyn *dyn, const double *x, double z, double dt, const double *dx, double dz, double *dxn, double *work)
{
  double h, *jx, *jz, *d, *dn;
  int i, j, l, n, k;

  k = dyn->com->state_num;
  n = _nzDynSubsteps( dyn, x, z, dt, work, &h );
  jx = work + (n+1)*k;
  jz = jx + k*k;
  d = jz + k;
  dn = d + k;
  memcpy( d, dx, sizeof(double)*k );
  for( i=0; i<n; i++ ){
    dyn->com->jac( work+i*k, z, jx, jz, dyn->prm );
    for( j=0; j<k; j++ ){
      dn[j] = d[j] + h * jz[j] * dz;
      for( l=0; l<k; l++ ) dn[j] += h * jx[j*k+l] * d[l];
    }
    memcpy( d, dn, sizeof(double)*k );
  }
  memcpy( dxn, d, sizeof(double)*k );
}

/* data for numerical differentiation of a time step along a direction. */
typedef struct{
  const nzDyn *dyn;
  const double *x, *dx;
  double z, dz, dt;
  int i;
} _nzDynDiffData;

static double _nzDynDiffEval(double e, void *data)
{
  _nzDynDiffData *d = (_nzDynDiffData *)data;
  double xt[NZ_DYN_STATE_MAX];
  int j;

  for( j=0; j<d->dyn->com->state_num; j++ ) xt[j] = d->x[j] + e * d->dx[j];
  nzDynStep( d->dyn, xt, d->z + e * d->dz, d->dt, xt );
  return xt[d->i];
}

/* check the consistency of the vector-Jacobian and Jacobian-vector products of dynamics. */
bool nzDynDotTest(const nzDyn *dyn, double dt, double tol)
{
  double x[NZ_DYN_STATE_MAX], u[NZ_DYN_STATE_MAX], v[NZ_DYN_STATE_MAX], gx[NZ_DYN_STATE_MAX], jv[NZ_DYN_STATE_MAX];
  double z, dz, gz = 0, d1 = 0, d2, err, nd, *work;
  _nzDynDiffData data;
  bool ret = true;
  int i, k;

  k = dyn->com->state_num;
  if( !( work = zAlloc( double, nzDynWorkSize( dyn, dt ) ) ) ) return false;
  dyn->com->init( x, dyn->prm );
  for( i=0; i<k; i++ ){
    x[i] += zRandF( -0.1, 0.1 ) * ( 1 + fabs( x[i] ) ) * ( i == 0 ? 1 : 0.1 );
    u[i] = zRandF( -1, 1 );
    v[i] = zRandF( -1, 1 );
    gx[i] = 0;
  }
  z = zRandF( -1, 1 );
  dz = zRandF( -1, 1 );
  nzDynStepVJP( dyn, x, z, dt, u, gx, &gz, work );
  nzDynStepJVP( dyn, x, z, dt, v, dz, jv, work );
  for( d2=gz*dz, i=0; i<k; i++ ){
    d1 += u[i] * jv[i];
    d2 += gx[i] * v[i];
  }
  if( fabs( d1 - d2 ) > tol * ( 1 + fabs( d1 ) ) ) ret = false;
  data.dyn = dyn; data.x = x; data.dx = v; data.z = z; data.dz = dz; data.dt = dt;
  for( i=0; i<k; i++ ){
    data.i = i;
    if( nzDiffHasKink( _nzDynDiffEval, &data, 0, 1.0e-4, 1.0e-3 ) ) continue;
    nd = nzDiffRidders( _nzDynDiffEval, &data, 0, 1.0e-4, &err );
    if( fabs( nd - jv[i] ) > tol * ( 1 + fabs( nd ) ) + err ) ret = false;
  }
  zFree( work );
  return ret;
}
