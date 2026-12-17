/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_ganglion - ganglion.
 */

#include <neuz/neuz_ganglion_internal.h>

/* compute offsets of spatial positions of a ganglion. */
void _nzGanglionSetSpOff(nzGanglion *g)
{
  int p, q, a, off;

  for( p=0; p<g->_sp_num; p++ ){
    for( off=0, q=p, a=g->z->rank-1; a>=1; a-- ){
      off += ( q % g->z->shape[a] ) * g->z->stride[a];
      q /= g->z->shape[a];
    }
    g->_sp_off[p] = off;
  }
}

/* reset IDs of neurons of a ganglion. */
void _nzGanglionResetID(nzGanglion *g)
{
  int i;

  for( i=0; i<zIndexSizeNC(g->id); i++ ){
    zIndexSetElemNC( g->id, i, i );
    zIndexSetElemNC( g->disabled, i, 0 );
  }
  g->id_next = zIndexSizeNC(g->id);
}

/* allocate an index with a capacity. */
static zIndex _nzIndexAlloc(int size, int capacity)
{
  zIndex idx;

  if( !( idx = zAlloc( zIndexStruct, 1 ) ) ){
    ZALLOCERROR();
    return NULL;
  }
  zArrayAlloc( idx, int, capacity );
  if( capacity > 0 && !zIndexBufNC(idx) ){
    zFree( idx );
    return NULL;
  }
  zIndexSetSize( idx, size );
  return idx;
}

/* free a ganglion. */
void _nzGanglionFree(nzGanglion *g)
{
  if( !g ) return;
  zNameFree( g );
  zTensorFree( g->z );
  zTensorFree( g->y );
  zTensorFree( g->target );
  zTensorFree( g->loss_weight );
  zTensorFree( g->x );
  if( g->rls ){
    zTensorFree( g->rls->P );
    zTensorFree( g->rls->_phi );
    zTensorFree( g->rls->_pphi );
    zFree( g->rls );
  }
  zIndexFree( g->id );
  zIndexFree( g->disabled );
  zTensorRingFree( &g->_yh );
  zTensorRingFree( &g->_zh );
  zTensorRingFree( &g->_xh );
  zTensorRingFree( &g->_gyh );
  zTensorFree( g->_gz );
  zTensorFree( g->_dy );
  zTensorFree( g->_gx );
  zTensorFree( g->_gxn );
  zTensorFree( g->_mask );
  zTensorRingFree( &g->_mh );
  zTensorFree( g->_y0 );
  zTensorFree( g->_funcgrad );
  zTensorFree( g->_c );
  zFree( g->_cp );
  zFree( g->_sp_off );
  zFree( g->_in );
  zFree( g );
}

/* allocate a ganglion. */
nzGanglion *_nzGanglionAlloc(const char *name, int type, int n, int spatial_num, const int spatial[])
{
  nzGanglion *g;
  int *shape, i;

  if( n < 0 ){
    ZRUNERROR( NZ_ERR_INVALID_SIZE, n );
    return NULL;
  }
  for( i=0; i<spatial_num; i++ )
    if( spatial[i] <= 0 ){
      ZRUNERROR( NZ_ERR_INVALID_SIZE, spatial[i] );
      return NULL;
    }
  if( !( g = zAlloc( nzGanglion, 1 ) ) || !( shape = zAlloc( int, spatial_num+1 ) ) ){
    ZALLOCERROR();
    zFree( g );
    return NULL;
  }
  if( !zNameSet( g, name ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  g->type = type;
  shape[0] = n;
  for( i=0; i<spatial_num; i++ ) shape[i+1] = spatial[i];
  if( !( g->z = zTensorAlloc( spatial_num+1, shape ) ) ||
      !( g->y = zTensorAlloc( spatial_num+1, shape ) ) ||
      !( g->_gz = zTensorAlloc( spatial_num+1, shape ) ) ||
      !( g->_dy = zTensorAlloc( spatial_num+1, shape ) ) ||
      !( g->id = _nzIndexAlloc( n, n ) ) ||
      !( g->disabled = _nzIndexAlloc( n, n ) ) ) goto FAILURE;
  _nzGanglionResetID( g );
  g->_sp_num = zTensorElemNum( g->z ) / ( n > 0 ? n : 1 );
  if( n == 0 )
    for( g->_sp_num=1, i=0; i<spatial_num; i++ ) g->_sp_num *= spatial[i];
  if( !( g->_sp_off = zAlloc( int, g->_sp_num ) ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  _nzGanglionSetSpOff( g );
  nzFuncSet( &g->func, &nz_func_identity, NULL );
  g->combine = &nz_combine_sum;
  zFree( shape );
  return g;
 FAILURE:
  zFree( shape );
  _nzGanglionFree( g );
  return NULL;
}

/* position of a neuron of an ID. */
int nzGanglionNeuronPos(const nzGanglion *g, int id)
{
  int i;

  for( i=0; i<zIndexSizeNC(g->id); i++ )
    if( zIndexElemNC( g->id, i ) == id ) return i;
  return -1;
}

/* copy a vector to a tensor. */
static bool _nzTensorSetVec(zTensor t, const zVec v)
{
  int i, n, j, len;
  double *p, *e;

  if( zTensorElemNum( t ) != zVecSizeNC(v) ){
    ZRUNERROR( ZM_ERR_VEC_SIZEMISMATCH );
    return false;
  }
  len = zTensorRowLen( t );
  for( e=zVecBufNC(v), i=0, n=zTensorRowNum(t); i<n; i++ )
    for( p=zTensorRowBufNC(t,i), j=0; j<len; j++ ) *p++ = *e++;
  return true;
}

bool nzGanglionSetY(nzGanglion *g, const zVec v){ return _nzTensorSetVec( g->y, v ); }

bool nzGanglionSetTarget(nzGanglion *g, const zVec v)
{
  if( !g->target ){
    ZRUNERROR( NZ_ERR_UNKNOWN_LOSS, "(none)" );
    return false;
  }
  return _nzTensorSetVec( g->target, v );
}

bool nzGanglionGetY(const nzGanglion *g, zVec v)
{
  int i, n, j, len;
  double *p, *e;

  if( zTensorElemNum( g->y ) != zVecSizeNC(v) ){
    ZRUNERROR( ZM_ERR_VEC_SIZEMISMATCH );
    return false;
  }
  len = zTensorRowLen( g->y );
  for( e=zVecBufNC(v), i=0, n=zTensorRowNum(g->y); i<n; i++ )
    for( p=zTensorRowBufNC(g->y,i), j=0; j<len; j++ ) *e++ = *p++;
  return true;
}

/* gradient with respect to the outputs of a ganglion. */
zTensor nzGanglionGradY(const nzGanglion *g, zTensor view, int shape[], int stride[])
{
  return g->_gyh.data ? zTensorRingGet( &g->_gyh, 0, view, shape, stride ) : NULL;
}

/* set the internal states of a ganglion for the initial values. */
void nzGanglionInitState(nzGanglion *g)
{
  double x0[NZ_DYN_STATE_MAX];
  int q, i, p, ns;

  if( !nzGanglionHasDyn( g ) || !g->x ) return;
  nzDynInit( &g->dyn, x0 );
  ns = _nzGanglionNS( g );
  for( q=0; q<nzDynStateNum( &g->dyn ); q++ )
    for( i=0; i<nzGanglionNeuronNum(g); i++ )
      for( p=0; p<g->_sp_num; p++ )
        g->x->buf[q*g->x->stride[0]+i*ns+g->_sp_off[p]] = x0[q];
}

/* set the output function of a ganglion. */
bool _nzGanglionSetFunc(nzGanglion *g, const char *name, const double *prm)
{
  const nzFuncCom *func;

  if( !( func = nzFuncQuery( name ) ) ) return false;
  nzFuncSet( &g->func, func, prm );
  return true;
}

/* set a combination of the contributions of nerves to a ganglion by its name. */
bool _nzGanglionSetCombine(nzGanglion *g, const char *name)
{
  const nzCombineCom *com;

  if( !( com = nzCombineQuery( name ) ) ) return false;
  if( com != &nz_combine_sum && g->type != NZ_GANGLION_NORMAL ){
    ZRUNERROR( NZ_ERR_COMBINE_SOURCE, zName(g) );
    return false;
  }
  if( com != &nz_combine_sum && g->rls ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "combination is not the sum" );
    return false;
  }
  g->combine = com;
  return true;
}

/* set the dynamics of a ganglion. */
bool _nzGanglionSetDyn(nzGanglion *g, const char *name, const double *prm)
{
  const nzDynCom *dyn;

  if( !name ){
    nzDynSet( &g->dyn, NULL, NULL );
    return true;
  }
  if( g->type != NZ_GANGLION_NORMAL ){
    ZRUNERROR( NZ_ERR_NERVE_TO_SOURCE, zName(g) );
    return false;
  }
  if( !( dyn = nzDynQuery( name ) ) ) return false;
  if( dyn->state_num > NZ_DYN_STATE_MAX ){
    ZRUNERROR( NZ_ERR_TOO_MANY_STATES, name );
    return false;
  }
  nzDynSet( &g->dyn, dyn, prm );
  return true;
}

/* set the loss function of a ganglion. */
bool _nzGanglionSetLoss(nzGanglion *g, const char *name, const double *prm)
{
  const nzLossCom *loss;

  if( !name ){
    nzLossSet( &g->loss, NULL, NULL );
    zTensorFree( g->target ); g->target = NULL;
    zTensorFree( g->loss_weight ); g->loss_weight = NULL;
    return true;
  }
  if( g->type != NZ_GANGLION_NORMAL ){
    ZRUNERROR( NZ_ERR_LOSS_SOURCE, zName(g) );
    return false;
  }
  if( !( loss = nzLossQuery( name ) ) ) return false;
  if( !g->target && !( g->target = zTensorAllocCapacity( g->z->rank, g->z->shape, g->z->capacity ) ) ) return false;
  nzLossSet( &g->loss, loss, prm );
  return true;
}

/* set an RLS learner to a ganglion. */
bool _nzGanglionSetRLS(nzGanglion *g, double lambda, double delta)
{
  if( !g->rls && !( g->rls = zAlloc( nzRLS, 1 ) ) ){
    ZALLOCERROR();
    return false;
  }
  g->rls->lambda = lambda;
  g->rls->delta = delta;
  return true;
}

/* reset the inverse correlation matrix of an RLS learner. */
void _nzRLSReset(nzGanglion *g)
{
  int i;

  zTensorZero( g->rls->P );
  for( i=0; i<zTensorShape(g->rls->P,0); i++ )
    zTensorElem2NC( g->rls->P, i, i ) = 1.0 / g->rls->delta;
}

static const char *_nz_dropout_unit_str[] = { "elem", "neuron", "ganglion", NULL };

/* find a unit of dropout by its name. */
int _nzDropoutUnitQuery(const char *name)
{
  int i;

  for( i=0; _nz_dropout_unit_str[i]; i++ )
    if( strcmp( _nz_dropout_unit_str[i], name ) == 0 ) return i;
  ZRUNERROR( NZ_ERR_UNKNOWN_DROPOUT_UNIT, name );
  return -1;
}

/* name of a unit of dropout. */
const char *_nzDropoutUnitStr(int unit)
{
  return unit >= NZ_DROPOUT_ELEM && unit <= NZ_DROPOUT_GANGLION ? _nz_dropout_unit_str[unit] : "unknown";
}

/* disable and enable a neuron. */
static bool _nzGanglionSetDisabled(nzGanglion *g, int id, int flag)
{
  int pos;

  if( ( pos = nzGanglionNeuronPos( g, id ) ) < 0 ){
    ZRUNERROR( NZ_ERR_NEURON_NOT_FOUND, id, zName(g) );
    return false;
  }
  zIndexSetElemNC( g->disabled, pos, flag );
  return true;
}

bool nzGanglionDisableNeuron(nzGanglion *g, int id){ return _nzGanglionSetDisabled( g, id, 1 ); }

bool nzGanglionEnableNeuron(nzGanglion *g, int id){ return _nzGanglionSetDisabled( g, id, 0 ); }

/* renumber neurons. */
void nzGanglionRenumber(nzGanglion *g, int *map)
{
  int i;

  if( map ){
    for( i=0; i<g->id_next; i++ ) map[i] = -1;
    for( i=0; i<zIndexSizeNC(g->id); i++ ) map[zIndexElemNC(g->id,i)] = i;
  }
  for( i=0; i<zIndexSizeNC(g->id); i++ ) zIndexSetElemNC( g->id, i, i );
  g->id_next = zIndexSizeNC(g->id);
}

/* reset the statistics of the derivatives of the output function of a ganglion. */
void nzGanglionResetFuncGrad(nzGanglion *g)
{
  if( g->_funcgrad ) zTensorZero( g->_funcgrad );
  g->_funcgrad_count = 0;
}

/* the mean of the derivatives of the output function of neurons of a ganglion. */
bool nzGanglionGetFuncGrad(const nzGanglion *g, zVec v)
{
  int i;

  if( !g->_funcgrad ){
    ZRUNERROR( NZ_ERR_FUNCGRAD_NONE, zName(g) );
    return false;
  }
  if( zVecSizeNC(v) != nzGanglionNeuronNum(g) ){
    ZRUNERROR( NZ_ERR_INVALID_SIZE, zVecSizeNC(v) );
    return false;
  }
  for( i=0; i<zVecSizeNC(v); i++ )
    zVecSetElemNC( v, i, g->_funcgrad_count > 0 ? zTensorElem1NC( g->_funcgrad, i ) / g->_funcgrad_count : 0 );
  return true;
}

/* size of an axis of the result of a convolution (0 if the kernel is larger than the padded axis). */
int _nzConvLen(int len, int ksize, int stride, int pad)
{
  len += 2 * pad - ksize;
  return ksize > 0 && len >= 0 ? len / stride + 1 : 0;
}

/* spatial shape of the result of a convolution. */
bool nzGanglionConvSpatialSize(const nzGanglion *src, const int ksize[], const int stride[], const int pad[], int spatial[])
{
  int i, k;

  if( src->z->rank < 2 ){
    ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(src) );
    return false;
  }
  for( i=0; i<src->z->rank-1; i++ ){
    k = ksize && ksize[i] > 0 ? ksize[i] : 1;
    if( ( spatial[i] = _nzConvLen( src->z->shape[i+1], k,
          stride && stride[i] > 0 ? stride[i] : 1, pad && pad[i] > 0 ? pad[i] : 0 ) ) == 0 ){
      ZRUNERROR( NZ_ERR_CONV_KERNEL, k, i, zName(src) );
      return false;
    }
  }
  return true;
}

/* ********************************************************** */
/* forward computation
 * ********************************************************** */

/* apply the output function of a ganglion to inputs. */
void _nzGanglionOutput(nzGanglion *g, const double *z, double *y)
{
  int p, ns;

  ns = _nzGanglionNS( g );
  for( p=0; p<g->_sp_num; p++ )
    nzFuncF( &g->func, nzGanglionNeuronNum(g), z+g->_sp_off[p], y+g->_sp_off[p], ns );
}

/* set the outputs of disabled neurons for zero. */
void _nzGanglionMaskDisabled(nzGanglion *g, double *y)
{
  int i, p, ns;

  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( nzGanglionNeuronIsDisabled( g, i ) )
      for( p=0; p<g->_sp_num; p++ ) y[i*ns+g->_sp_off[p]] = 0;
}

/* draw a mask of dropout of a ganglion. */
void _nzGanglionDrawMask(nzGanglion *g)
{
  int i, p, ns;
  double s, m = 0;

  s = 1.0 / ( 1 - g->dropout );
  ns = _nzGanglionNS( g );
  if( g->dropout_unit == NZ_DROPOUT_GANGLION ) m = zRandF( 0, 1 ) < g->dropout ? 0 : s;
  for( i=0; i<nzGanglionNeuronNum(g); i++ ){
    if( g->dropout_unit == NZ_DROPOUT_NEURON ) m = zRandF( 0, 1 ) < g->dropout ? 0 : s;
    for( p=0; p<g->_sp_num; p++ ){
      if( g->dropout_unit == NZ_DROPOUT_ELEM ) m = zRandF( 0, 1 ) < g->dropout ? 0 : s;
      g->_mask->buf[i*ns+g->_sp_off[p]] = m;
    }
  }
}

/* multiply values of a ganglion by the mask of dropout. */
void _nzGanglionApplyMask(nzGanglion *g, double *y)
{
  int i, p, ns, off;

  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    for( p=0; p<g->_sp_num; p++ ){
      off = i*ns + g->_sp_off[p];
      y[off] *= g->_mask->buf[off];
    }
}

/* advance internal states of a ganglion. */
void _nzGanglionStep(nzGanglion *g, double dt)
{
  double x[NZ_DYN_STATE_MAX];
  int k, i, p, q, ns, off;

  k = nzDynStateNum( &g->dyn );
  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    for( p=0; p<g->_sp_num; p++ ){
      off = i*ns + g->_sp_off[p];
      for( q=0; q<k; q++ ) x[q] = g->x->buf[q*g->x->stride[0]+off];
      nzDynStep( &g->dyn, x, g->z->buf[off], dt, x );
      for( q=0; q<k; q++ ) g->x->buf[q*g->x->stride[0]+off] = x[q];
    }
}

/* ********************************************************** */
/* loss and backward computation
 * ********************************************************** */

/* loss of a ganglion at the current time; the gradient is added to gy if it is not the null pointer. */
double _nzGanglionLoss(const nzGanglion *g, double *gy)
{
  int i, p, ns, off;
  double l = 0, w = 1, y, t;

  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ ){
    if( nzGanglionNeuronIsDisabled( g, i ) ) continue;
    for( p=0; p<g->_sp_num; p++ ){
      off = i*ns + g->_sp_off[p];
      y = g->y->buf[off];
      t = g->target->buf[off];
      if( g->loss_weight ) w = g->loss_weight->buf[off];
      l += nzLossF( &g->loss, y, t, w );
      if( gy ) gy[off] += nzLossGrad( &g->loss, y, t, w );
    }
  }
  return l;
}

/* set the adjoint of disabled neurons for zero. */
void _nzGanglionMaskDisabledAdjoint(nzGanglion *g, double *gz)
{
  int i, p, ns;

  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( nzGanglionNeuronIsDisabled( g, i ) )
      for( p=0; p<g->_sp_num; p++ ) gz[i*ns+g->_sp_off[p]] = 0;
}

/* vector-Jacobian product of the output function of a ganglion at k steps before: gz = (dF/dz)^T gy.
 * For a ganglion with dropout, the outputs are y = m F(z) with the mask m, so that gz = (dF/dz)^T (m gy),
 * where F(z) is recomputed, since the history keeps the outputs after dropout. */
void _nzGanglionOutputVJP(nzGanglion *g, int k, const double *z, const double *y, const double *gy, double *gz)
{
  const double *m;
  int i, p, ns, off;

  ns = _nzGanglionNS( g );
  if( g->_mh.data ){
    m = _nzRingSlot( &g->_mh, k );
    for( p=0; p<g->_sp_num; p++ )
      nzFuncF( &g->func, nzGanglionNeuronNum(g), z+g->_sp_off[p], g->_y0->buf+g->_sp_off[p], ns );
    for( i=0; i<nzGanglionNeuronNum(g); i++ )
      for( p=0; p<g->_sp_num; p++ ){
        off = i*ns + g->_sp_off[p];
        g->_dy->buf[off] = m[off] * gy[off];
      }
    y = g->_y0->buf;
    gy = g->_dy->buf;
  }
  for( p=0; p<g->_sp_num; p++ )
    nzFuncVJP( &g->func, nzGanglionNeuronNum(g), z+g->_sp_off[p], y+g->_sp_off[p], gy+g->_sp_off[p], gz+g->_sp_off[p], ns );
  _nzGanglionMaskDisabledAdjoint( g, gz );
}

/* vector-Jacobian product of a step of dynamics of a ganglion at k steps before. */
void _nzGanglionStepVJP(nzGanglion *g, int k, double dt, double *work)
{
  double x[NZ_DYN_STATE_MAX], gxn[NZ_DYN_STATE_MAX], gx[NZ_DYN_STATE_MAX], *xb, *zb, gz;
  int ks, i, p, q, ns, off, xs;

  ks = nzDynStateNum( &g->dyn );
  ns = _nzGanglionNS( g );
  xs = g->x->stride[0];
  xb = _nzRingSlot( &g->_xh, k );
  zb = _nzRingSlot( &g->_zh, k );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    for( p=0; p<g->_sp_num; p++ ){
      off = i*ns + g->_sp_off[p];
      for( q=0; q<ks; q++ ){
        x[q] = xb[q*xs+off];
        gxn[q] = g->_gxn->buf[q*xs+off];
        gx[q] = 0;
      }
      gz = 0;
      nzDynStepVJP( &g->dyn, x, zb[off], dt, gxn, gx, &gz, work );
      for( q=0; q<ks; q++ ) g->_gx->buf[q*xs+off] += gx[q];
      g->_gz->buf[off] = gz;
    }
}

/* accumulate the derivatives of the output function of neurons of a ganglion at the latest inputs of the
 * output function (the internal states before the latest step for a ganglion with dynamics), averaged
 * over the spatial positions. */
void _nzGanglionAccumFuncGrad(nzGanglion *g)
{
  const double *u;
  double y, dy, one = 1, sum;
  int i, p, ns, off;

  u = nzGanglionHasDyn( g ) ? _nzRingSlot( &g->_xh, 0 ) : _nzRingSlot( &g->_zh, 0 ); /* as the backward pass */
  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ ){
    for( sum=0, p=0; p<g->_sp_num; p++ ){
      off = i*ns + g->_sp_off[p];
      nzFuncF( &g->func, 1, u+off, &y, 1 ); /* recomputed, since y may be dropped out */
      nzFuncJVP( &g->func, 1, u+off, &y, &one, &dy, 1 );
      sum += dy;
    }
    zTensorElem1NC( g->_funcgrad, i ) += sum / g->_sp_num;
  }
  g->_funcgrad_count++;
}
