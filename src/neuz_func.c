/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_func - output functions of ganglia.
 */

#include <neuz/neuz_func.h>

/* element-wise functions are defined by the value and the derivative dy/dz, which is given as a
 * function of both z and y so that y need not be recomputed. */
#define NZ_FUNC_DEF_ELEM(name,expr_f,expr_df) \
static double _nzFunc##name##F(double z, const double *prm){ return (expr_f); } \
static double _nzFunc##name##D(double z, double y, const double *prm){ return (expr_df); } \
static void _nzFunc##name(int n, const double *z, double *y, int s, const double *prm){ \
  for( ; n>0; n--, z+=s, y+=s ) *y = _nzFunc##name##F( *z, prm ); \
} \
static void _nzFunc##name##VJP(int n, const double *z, const double *y, const double *gy, double *gz, int s, const double *prm){ \
  for( ; n>0; n--, z+=s, y+=s, gy+=s, gz+=s ) *gz = _nzFunc##name##D( *z, *y, prm ) * *gy; \
} \
static void _nzFunc##name##JVP(int n, const double *z, const double *y, const double *dz, double *dy, int s, const double *prm){ \
  for( ; n>0; n--, z+=s, y+=s, dz+=s, dy+=s ) *dy = _nzFunc##name##D( *z, *y, prm ) * *dz; \
}

/* softplus without overflow: log(1+exp(z)) = max(z,0) + log(1+exp(-|z|)). */
static double _nzSoftplus(double z){ return ( z > 0 ? z : 0 ) + log( 1.0 + exp( -fabs(z) ) ); }
/* sigmoid without overflow. */
static double _nzSigmoid(double z){
  double e;
  if( z >= 0 ) return 1.0 / ( 1.0 + exp( -z ) );
  e = exp( z );
  return e / ( 1.0 + e );
}

NZ_FUNC_DEF_ELEM( Identity,  z, 1 )
NZ_FUNC_DEF_ELEM( Sigmoid,   _nzSigmoid( z ), y * ( 1 - y ) )
NZ_FUNC_DEF_ELEM( Tanh,      tanh( z ), 1 - y * y )
NZ_FUNC_DEF_ELEM( ReLU,      z > 0 ? z : 0, z > 0 ? 1 : 0 )
NZ_FUNC_DEF_ELEM( LeakyReLU, z > 0 ? z : prm[0] * z, z > 0 ? 1 : prm[0] )
NZ_FUNC_DEF_ELEM( Softplus,  _nzSoftplus( z ), _nzSigmoid( z ) )

/* softmax over neurons. */
static void _nzFuncSoftmax(int n, const double *z, double *y, int s, const double *prm)
{
  int i;
  double zmax, sum = 0;

  if( n <= 0 ) return;
  for( zmax=z[0], i=1; i<n; i++ )
    if( z[i*s] > zmax ) zmax = z[i*s];
  for( i=0; i<n; i++ ) sum += ( y[i*s] = exp( z[i*s] - zmax ) );
  for( i=0; i<n; i++ ) y[i*s] /= sum;
}

/* vector-Jacobian product of softmax: gz_i = y_i ( gy_i - sum_j y_j gy_j ). */
static void _nzFuncSoftmaxVJP(int n, const double *z, const double *y, const double *gy, double *gz, int s, const double *prm)
{
  int i;
  double d = 0;

  for( i=0; i<n; i++ ) d += y[i*s] * gy[i*s];
  for( i=0; i<n; i++ ) gz[i*s] = y[i*s] * ( gy[i*s] - d );
}

/* Jacobian-vector product of softmax (the Jacobian is symmetric). */
static void _nzFuncSoftmaxJVP(int n, const double *z, const double *y, const double *dz, double *dy, int s, const double *prm)
{
  _nzFuncSoftmaxVJP( n, z, y, dz, dy, s, prm );
}

/* reciprocal of the standard deviation of neurons regularized by a parameter. */
static double _nzFuncLayerNormRSD(int n, const double *z, int s, double eps)
{
  int i;
  double mean = 0, var = 0;

  for( i=0; i<n; i++ ) mean += z[i*s];
  mean /= n;
  for( i=0; i<n; i++ ) var += zSqr( z[i*s] - mean );
  return 1.0 / sqrt( var / n + eps );
}

/* normalization over neurons: y_i = ( z_i - mean(z) ) / sqrt( var(z) + eps ). */
static void _nzFuncLayerNorm(int n, const double *z, double *y, int s, const double *prm)
{
  int i;
  double mean = 0, r;

  if( n <= 0 ) return;
  r = _nzFuncLayerNormRSD( n, z, s, prm[0] );
  for( i=0; i<n; i++ ) mean += z[i*s];
  mean /= n;
  for( i=0; i<n; i++ ) y[i*s] = ( z[i*s] - mean ) * r;
}

/* vector-Jacobian product of the normalization: gz_i = r ( gy_i - mean(gy) - y_i mean(y gy) ), where
 * r is the reciprocal of the regularized standard deviation (the Jacobian is symmetric). */
static void _nzFuncLayerNormVJP(int n, const double *z, const double *y, const double *gy, double *gz, int s, const double *prm)
{
  int i;
  double r, m = 0, my = 0;

  if( n <= 0 ) return;
  r = _nzFuncLayerNormRSD( n, z, s, prm[0] );
  for( i=0; i<n; i++ ){
    m += gy[i*s];
    my += y[i*s] * gy[i*s];
  }
  m /= n;
  my /= n;
  for( i=0; i<n; i++ ) gz[i*s] = r * ( gy[i*s] - m - y[i*s] * my );
}

static void _nzFuncLayerNormJVP(int n, const double *z, const double *y, const double *dz, double *dy, int s, const double *prm)
{
  _nzFuncLayerNormVJP( n, z, y, dz, dy, s, prm );
}

#define NZ_FUNC_COM(str,name) { str, 0, { NULL, NULL }, { 0, 0 }, _nzFunc##name, _nzFunc##name##VJP, _nzFunc##name##JVP }

const nzFuncCom nz_func_identity = NZ_FUNC_COM( "identity", Identity );
const nzFuncCom nz_func_sigmoid  = NZ_FUNC_COM( "sigmoid", Sigmoid );
const nzFuncCom nz_func_tanh     = NZ_FUNC_COM( "tanh", Tanh );
const nzFuncCom nz_func_relu     = NZ_FUNC_COM( "relu", ReLU );
const nzFuncCom nz_func_leakyrelu = {
  "leakyrelu", 1, { "slope", NULL }, { 0.01, 0 }, _nzFuncLeakyReLU, _nzFuncLeakyReLUVJP, _nzFuncLeakyReLUJVP };
const nzFuncCom nz_func_softplus = NZ_FUNC_COM( "softplus", Softplus );
const nzFuncCom nz_func_softmax  = NZ_FUNC_COM( "softmax", Softmax );
const nzFuncCom nz_func_layernorm = {
  "layernorm", 1, { "eps", NULL }, { 1e-5, 0 }, _nzFuncLayerNorm, _nzFuncLayerNormVJP, _nzFuncLayerNormJVP };

static const nzFuncCom *_nz_func_list[] = {
  &nz_func_identity, &nz_func_sigmoid, &nz_func_tanh, &nz_func_relu, &nz_func_leakyrelu,
  &nz_func_softplus, &nz_func_softmax, &nz_func_layernorm, NULL,
};

/* find a built-in output function by its name. */
const nzFuncCom *nzFuncQuery(const char *name)
{
  const nzFuncCom **fp;

  for( fp=_nz_func_list; *fp; fp++ )
    if( strcmp( (*fp)->typestr, name ) == 0 ) return *fp;
  ZRUNERROR( NZ_ERR_UNKNOWN_FUNC, name );
  return NULL;
}

/* set an output function with parameters. */
nzFunc *nzFuncSet(nzFunc *func, const nzFuncCom *com, const double *prm)
{
  int i;

  func->com = com;
  for( i=0; i<NZ_FUNC_PRM_NUM; i++ )
    func->prm[i] = prm && i < com->prm_num ? prm[i] : com->prm_default[i];
  return func;
}

/* data for numerical differentiation of an output function along a direction. */
typedef struct{
  const nzFunc *func;
  int n, i;
  const double *z, *dz;
  double *zt, *yt;
} _nzFuncDiffData;

static double _nzFuncDiffEval(double e, void *data)
{
  _nzFuncDiffData *d = (_nzFuncDiffData *)data;
  int j;

  for( j=0; j<d->n; j++ ) d->zt[j] = d->z[j] + e * d->dz[j];
  nzFuncF( d->func, d->n, d->zt, d->yt, 1 );
  return d->yt[d->i];
}

/* check the consistency of the vector-Jacobian and Jacobian-vector products of an output function. */
bool nzFuncDotTest(const nzFunc *func, int n, double tol)
{
  double *z, *y, *u, *v, *ju, *jv, *zt, *yt, d1, d2, err, nd;
  _nzFuncDiffData data;
  bool ret = true;
  int i;

  if( !( z = zAlloc( double, n*8 ) ) ) return false;
  y = z + n; u = y + n; v = u + n; ju = v + n; jv = ju + n; zt = jv + n; yt = zt + n;
  for( i=0; i<n; i++ ){
    z[i] = zRandF( 0.05, 2 ) * ( zRandI( 0, 1 ) ? 1 : -1 ); /* away from kinks at zero */
    u[i] = zRandF( -1, 1 );
    v[i] = zRandF( -1, 1 );
  }
  nzFuncF( func, n, z, y, 1 );
  nzFuncVJP( func, n, z, y, u, ju, 1 );
  nzFuncJVP( func, n, z, y, v, jv, 1 );
  for( d1=d2=0, i=0; i<n; i++ ){
    d1 += u[i] * jv[i];
    d2 += ju[i] * v[i];
  }
  if( fabs( d1 - d2 ) > tol * ( 1 + fabs( d1 ) ) ) ret = false;
  data.func = func; data.n = n; data.z = z; data.dz = v; data.zt = zt; data.yt = yt;
  for( i=0; i<n; i++ ){
    data.i = i;
    if( nzDiffHasKink( _nzFuncDiffEval, &data, 0, 1.0e-4, 1.0e-3 ) ) continue;
    nd = nzDiffRidders( _nzFuncDiffEval, &data, 0, 1.0e-4, &err );
    if( fabs( nd - jv[i] ) > tol * ( 1 + fabs( nd ) ) + err ) ret = false;
  }
  zFree( z );
  return ret;
}
