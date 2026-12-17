/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_combine - combinations of the contributions of nerves to a ganglion.
 */

#include <neuz/neuz_combine.h>

/* sum: z = c_0 + ... + c_{m-1}. */

static void _nzCombineSum(int m, const double *const c[], int n, double *z)
{
  int i, k;

  for( i=0; i<n; i++ ) z[i] = 0;
  for( k=0; k<m; k++ )
    for( i=0; i<n; i++ ) z[i] += c[k][i];
}

static void _nzCombineSumVJP(int m, const double *const c[], int k, int n, const double *gz, double *gc)
{
  int i;

  for( i=0; i<n; i++ ) gc[i] += gz[i];
}

static void _nzCombineSumJVP(int m, const double *const c[], int k, int n, const double *dc, double *dz)
{
  int i;

  for( i=0; i<n; i++ ) dz[i] += dc[i];
}

const nzCombineCom nz_combine_sum = {
  "sum", _nzCombineSum, _nzCombineSumVJP, _nzCombineSumJVP,
};

/* product: z = c_0 ... c_{m-1}. */

static void _nzCombineProd(int m, const double *const c[], int n, double *z)
{
  int i, k;

  for( i=0; i<n; i++ ) z[i] = 1;
  for( k=0; k<m; k++ )
    for( i=0; i<n; i++ ) z[i] *= c[k][i];
}

/* the product of the contributions except the k-th one at an element, which is not computed by z/c_k
 * so that it is correct even if c_k is zero. */
static double _nzCombineProdOthers(int m, const double *const c[], int k, int i)
{
  double p = 1;
  int j;

  for( j=0; j<m; j++ )
    if( j != k ) p *= c[j][i];
  return p;
}

static void _nzCombineProdVJP(int m, const double *const c[], int k, int n, const double *gz, double *gc)
{
  int i;

  for( i=0; i<n; i++ ) gc[i] += _nzCombineProdOthers( m, c, k, i ) * gz[i];
}

static void _nzCombineProdJVP(int m, const double *const c[], int k, int n, const double *dc, double *dz)
{
  int i;

  for( i=0; i<n; i++ ) dz[i] += _nzCombineProdOthers( m, c, k, i ) * dc[i];
}

const nzCombineCom nz_combine_prod = {
  "prod", _nzCombineProd, _nzCombineProdVJP, _nzCombineProdJVP,
};

static const nzCombineCom *_nz_combine_list[] = {
  &nz_combine_sum, &nz_combine_prod, NULL,
};

/* find a built-in combination by its name. */
const nzCombineCom *nzCombineQuery(const char *name)
{
  const nzCombineCom **cp;

  for( cp=_nz_combine_list; *cp; cp++ )
    if( strcmp( (*cp)->typestr, name ) == 0 ) return *cp;
  ZRUNERROR( NZ_ERR_UNKNOWN_COMBINE, name );
  return NULL;
}

/* data for numerical differentiation of a combination along a direction of a contribution. */
typedef struct{
  const nzCombineCom *com;
  int m, k, n, i;
  double **c;
  const double *c0, *dc;
  double *z;
} _nzCombineDiffData;

static double _nzCombineDiffEval(double e, void *data)
{
  _nzCombineDiffData *d = (_nzCombineDiffData *)data;
  int j;

  for( j=0; j<d->n; j++ ) d->c[d->k][j] = d->c0[j] + e * d->dc[j];
  nzCombineF( d->com, d->m, (const double *const *)d->c, d->n, d->z );
  return d->z[d->i];
}

/* check the consistency of the vector-Jacobian and Jacobian-vector products of a combination. */
bool nzCombineDotTest(const nzCombineCom *com, int m, int n, double tol)
{
  double **c, *buf, *c0, *z, *u, *v, *ju, *jv, d1, d2, err, nd;
  _nzCombineDiffData data;
  bool ret = true;
  int i, j, k;

  if( m < 1 || n < 1 ) return false;
  c = zAlloc( double*, m );
  buf = zAlloc( double, n*(m+6) );
  if( !c || !buf ){
    zFree( c );
    zFree( buf );
    return false;
  }
  for( j=0; j<m; j++ ) c[j] = buf + j*n;
  c0 = buf + m*n; z = c0 + n; u = z + n; v = u + n; ju = v + n; jv = ju + n;
  for( j=0; j<m; j++ )
    for( i=0; i<n; i++ ) c[j][i] = zRandF( -1, 1 );
  for( k=0; k<m; k++ ){
    for( i=0; i<n; i++ ){
      u[i] = zRandF( -1, 1 );
      v[i] = zRandF( -1, 1 );
      ju[i] = jv[i] = 0;
    }
    nzCombineVJP( com, m, (const double *const *)c, k, n, u, ju );
    nzCombineJVP( com, m, (const double *const *)c, k, n, v, jv );
    for( d1=d2=0, i=0; i<n; i++ ){
      d1 += u[i] * jv[i];
      d2 += ju[i] * v[i];
    }
    if( fabs( d1 - d2 ) > tol * ( 1 + fabs( d1 ) ) ) ret = false;
    memcpy( c0, c[k], sizeof(double)*n );
    data.com = com; data.m = m; data.k = k; data.n = n; data.c = c; data.c0 = c0; data.dc = v; data.z = z;
    for( i=0; i<n; i++ ){
      data.i = i;
      nd = nzDiffRidders( _nzCombineDiffEval, &data, 0, 1.0e-4, &err );
      if( fabs( nd - jv[i] ) > tol * ( 1 + fabs( nd ) ) + err ) ret = false;
    }
    memcpy( c[k], c0, sizeof(double)*n );
  }
  zFree( c );
  zFree( buf );
  return ret;
}
