/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net - construction of networks.
 */

#include "neuz_internal.h"

/* ********************************************************** */
/* helpers
 * ********************************************************** */

/* check if a name is valid ('/' is reserved for names of records in a binary file). */
bool _nzNameIsValid(const char *name)
{
  if( !name || !*name ){
    ZRUNERROR( NZ_ERR_NO_NAME );
    return false;
  }
  if( strchr( name, '/' ) ){
    ZRUNERROR( NZ_ERR_RESERVED_NAME, name );
    return false;
  }
  return true;
}

/* append a pointer to an array. */
static bool _nzPtrArrayAdd(void ***array, int *num, void *p)
{
  void **a;

  if( !( a = (void **)realloc( *array, sizeof(void*) * ( *num + 1 ) ) ) ){
    ZALLOCERROR();
    return false;
  }
  a[(*num)++] = p;
  *array = a;
  return true;
}

/* remove a pointer from an array. */
static void _nzPtrArrayRemove(void **array, int *num, void *p)
{
  int i;

  for( i=0; i<*num; i++ )
    if( array[i] == p ){
      memmove( array+i, array+i+1, sizeof(void*) * ( *num - i - 1 ) );
      (*num)--;
      return;
    }
}

/* check if the capacity of a network is locked. */
static bool _nzNetIsLocked(const nzNet *net, const char *op)
{
  if( net->_locked ){
    ZRUNERROR( NZ_ERR_LOCKED, op );
    return true;
  }
  return false;
}

/* ********************************************************** */
/* synapse
 * ********************************************************** */

/* allocate a synapse. */
nzSynapse *_nzSynapseAlloc(const char *name, int rank, const int shape[], const int capacity[])
{
  nzSynapse *syn;

  if( !( syn = zAlloc( nzSynapse, 1 ) ) ){
    ZALLOCERROR();
    return NULL;
  }
  if( name && !zNameSet( syn, name ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  if( !( syn->w = zTensorAllocCapacity( rank, shape, capacity ) ) ||
      !( syn->g = zTensorAllocCapacity( rank, shape, capacity ) ) ) goto FAILURE;
  syn->rate_scale = 1;
  return syn;
 FAILURE:
  _nzSynapseFree( syn );
  return NULL;
}

/* free a synapse. */
void _nzSynapseFree(nzSynapse *syn)
{
  if( !syn ) return;
  zNameFree( syn );
  zTensorFree( syn->w );
  zTensorFree( syn->g );
  zTensorFree( syn->m );
  zTensorFree( syn->v );
  zFree( syn );
}

/* allocate states of the optimizer of a synapse. */
bool _nzSynapsePrepareTrain(nzSynapse *syn, int nstate)
{
  if( nstate >= 1 ){
    if( !syn->m && !( syn->m = zTensorAllocCapacity( syn->w->rank, syn->w->shape, syn->w->capacity ) ) ) return false;
  } else{
    zTensorFree( syn->m ); syn->m = NULL;
  }
  if( nstate >= 2 ){
    if( !syn->v && !( syn->v = zTensorAllocCapacity( syn->w->rank, syn->w->shape, syn->w->capacity ) ) ) return false;
  } else{
    zTensorFree( syn->v ); syn->v = NULL;
  }
  return true;
}

/* initialize weights by Glorot's method. */
void nzSynapseInitGlorot(nzSynapse *syn, int fan_in, int fan_out)
{
  double a;

  a = fan_in + fan_out > 0 ? sqrt( 6.0 / ( fan_in + fan_out ) ) : 0;
  zTensorRandUniform( syn->w, -a, a );
}

/* initialize weights by He's method. */
void nzSynapseInitHe(nzSynapse *syn, int fan_in)
{
  double a;

  a = fan_in > 0 ? sqrt( 6.0 / fan_in ) : 0;
  zTensorRandUniform( syn->w, -a, a );
}

/* ********************************************************** */
/* ganglion
 * ********************************************************** */

/* compute offsets of spatial positions of a ganglion. */
static void _nzGanglionSetSpOff(nzGanglion *g)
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
static void _nzGanglionFree(nzGanglion *g)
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
  zFree( g->_sp_off );
  zFree( g->_in );
  zFree( g );
}

/* allocate a ganglion. */
static nzGanglion *_nzGanglionAlloc(const char *name, int type, int n, int spatial_num, const int spatial[])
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

/* set the output function of a ganglion. */
bool _nzGanglionSetFunc(nzGanglion *g, const char *name, const double *prm)
{
  const nzFuncCom *func;

  if( !( func = nzFuncQuery( name ) ) ) return false;
  nzFuncSet( &g->func, func, prm );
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

/* check the conditions of an RLS learner. */
bool _nzGanglionCheckRLS(const nzGanglion *g)
{
  int i;
  nzNerve *nerve;

  if( g->func.com != &nz_func_identity ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "output function is not identity" );
    return false;
  }
  if( nzGanglionHasDyn( g ) ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "ganglion has dynamics" );
    return false;
  }
  if( g->dropout > 0 ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "ganglion has dropout" );
    return false;
  }
  if( g->z->rank != 1 ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "ganglion has spatial axes" );
    return false;
  }
  if( g->loss.com != &nz_loss_squared && g->loss.com != &nz_loss_linear ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "loss is not squared or linear" );
    return false;
  }
  for( i=0; i<g->_in_num; i++ ){
    nerve = g->_in[i];
    if( !_nzSynapseIsTrainable( nerve->syn ) ) continue;
    if( nerve->type != NZ_NERVE_DENSE || nerve->src->z->rank != 1 || nerve->transpose ){
      ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "a trainable nerve is not a dense nerve from a ganglion without spatial axes" );
      return false;
    }
  }
  return true;
}

/* dimension of the inverse correlation matrix of an RLS learner. */
int _nzRLSDim(const nzGanglion *g, int *capacity)
{
  int i, n = 0;

  if( capacity ) *capacity = 0;
  for( i=0; i<g->_in_num; i++ )
    if( _nzSynapseIsTrainable( g->_in[i]->syn ) ){
      n += nzGanglionNeuronNum( g->_in[i]->src );
      if( capacity ) *capacity += nzGanglionNeuronCapacity( g->_in[i]->src );
    }
  return n;
}

/* reset the inverse correlation matrix of an RLS learner. */
void _nzRLSReset(nzGanglion *g)
{
  int i;

  zTensorZero( g->rls->P );
  for( i=0; i<zTensorShape(g->rls->P,0); i++ )
    zTensorElem2NC( g->rls->P, i, i ) = 1.0 / g->rls->delta;
}

/* ********************************************************** */
/* nerve
 * ********************************************************** */

/* free a nerve. */
static void _nzNerveFree(nzNerve *nerve)
{
  if( !nerve ) return;
  zNameFree( nerve );
  zFree( nerve->ksize );
  zFree( nerve->stride );
  zFree( nerve->pad );
  zFree( nerve->_wsp_off );
  zFree( nerve );
}

/* check if spatial shapes of two ganglia are the same. */
static bool _nzGanglionSpatialIsEqual(const nzGanglion *g1, const nzGanglion *g2)
{
  int i;

  if( g1->z->rank != g2->z->rank ) return false;
  for( i=1; i<g1->z->rank; i++ )
    if( g1->z->shape[i] != g2->z->shape[i] ) return false;
  return true;
}

/* size of an axis of the result of a convolution (0 if the kernel is larger than the padded axis). */
static int _nzConvLen(int len, int ksize, int stride, int pad)
{
  len += 2 * pad - ksize;
  return ksize > 0 && len >= 0 ? len / stride + 1 : 0;
}

/* the shape and the capacity of the weights of a nerve. */
bool _nzNerveWeightShape(const nzNerve *nerve, int *rank, int shape[], int capacity[])
{
  nzGanglion *src, *dst;
  int i, nsp, len;

  src = nerve->src;
  dst = nerve->dst;
  shape[0] = nzGanglionNeuronNum(dst);   capacity[0] = nzGanglionNeuronCapacity(dst);
  shape[1] = nzGanglionNeuronNum(src);   capacity[1] = nzGanglionNeuronCapacity(src);
  nsp = src->z->rank - 1;
  if( nerve->type == NZ_NERVE_CONV ){
    if( nsp == 0 || dst->z->rank != src->z->rank ){
      ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(dst) );
      return false;
    }
    for( i=0; i<nsp; i++ ){
      shape[i+2] = capacity[i+2] = nerve->ksize[i];
      len = _nzConvLen( src->z->shape[i+1], nerve->ksize[i], nerve->stride[i], nerve->pad[i] );
      if( len <= 0 || dst->z->shape[i+1] != len ){
        ZRUNERROR( NZ_ERR_CONV_SHAPE, zName(dst), zName(src) );
        return false;
      }
    }
    *rank = nsp + 2;
    return true;
  }
  if( _nzGanglionSpatialIsEqual( src, dst ) || src->z->rank == 1 ){ /* the latter broadcasts to dst */
    *rank = 2;
    if( nerve->transpose ){
      zSwap( int, shape[0], shape[1] );
      zSwap( int, capacity[0], capacity[1] );
    }
    return true;
  }
  if( dst->z->rank == 1 && !nerve->transpose ){
    for( i=0; i<nsp; i++ ) shape[i+2] = capacity[i+2] = src->z->shape[i+1];
    *rank = nsp + 2;
    return true;
  }
  ZRUNERROR( NZ_ERR_SHAPE_MISMATCH, zName(src), zName(dst) );
  return false;
}

/* fan-in of a nerve. */
int _nzNerveFanIn(const nzNerve *nerve)
{
  int i, n;

  n = nzGanglionNeuronNum( nerve->src );
  if( nerve->type == NZ_NERVE_CONV ){
    for( i=2; i<nerve->syn->w->rank; i++ ) n *= zTensorShape( nerve->syn->w, i );
  } else
  if( nerve->dst->z->rank == 1 ) n *= nerve->src->_sp_num;
  return n;
}

/* initialize weights of a synapse of a nerve. */
void _nzNerveInitWeight(nzNerve *nerve)
{
  int fan_out, i;

  if( _nzNerveIsBias( nerve ) ){ /* biases are initialized to zero */
    zTensorZero( nerve->syn->w );
    return;
  }
  fan_out = nzGanglionNeuronNum( nerve->dst );
  if( nerve->type == NZ_NERVE_CONV )
    for( i=2; i<nerve->syn->w->rank; i++ ) fan_out *= zTensorShape( nerve->syn->w, i );
  if( nerve->dst->func.com == &nz_func_relu || nerve->dst->func.com == &nz_func_leakyrelu )
    nzSynapseInitHe( nerve->syn, _nzNerveFanIn( nerve ) );
  else
    nzSynapseInitGlorot( nerve->syn, _nzNerveFanIn( nerve ), fan_out );
}

/* ********************************************************** */
/* network
 * ********************************************************** */

/* find a ganglion by name. */
nzGanglion *nzNetFindGanglion(const nzNet *net, const char *name)
{
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( strcmp( zName(net->ganglion[i]), name ) == 0 ) return net->ganglion[i];
  return NULL;
}

/* find a nerve by name. */
nzNerve *nzNetFindNerve(const nzNet *net, const char *name)
{
  int i;

  for( i=0; i<net->nerve_num; i++ )
    if( zNamePtr(net->nerve[i]) && strcmp( zNamePtr(net->nerve[i]), name ) == 0 ) return net->nerve[i];
  return NULL;
}

/* find a synapse by name. */
nzSynapse *nzNetFindSynapse(const nzNet *net, const char *name)
{
  int i;

  for( i=0; i<net->synapse_num; i++ )
    if( zNamePtr(net->synapse[i]) && strcmp( zNamePtr(net->synapse[i]), name ) == 0 ) return net->synapse[i];
  return NULL;
}

/* find a nerve corresponding to a nerve of another network. */
static nzNerve *_nzNetFindCorrespondingNerve(const nzNet *net, const nzNerve *nerve)
{
  nzNerve *n;
  int i;

  for( i=0; i<net->nerve_num; i++ ){
    n = net->nerve[i];
    if( n->type == nerve->type && n->delay == nerve->delay &&
        strcmp( zName(n->src), zName(nerve->src) ) == 0 &&
        strcmp( zName(n->dst), zName(nerve->dst) ) == 0 ) return n;
  }
  return NULL;
}

/* index of a synapse in a network. */
static int _nzNetSynapseIndex(const nzNet *net, const nzSynapse *syn)
{
  int i;

  for( i=0; i<net->synapse_num; i++ )
    if( net->synapse[i] == syn ) return i;
  return -1;
}

/* copy weights of synapses from a network to another. */
int nzNetCopySynapse(nzNet *dest, const nzNet *src)
{
  nzSynapse **map;
  nzNerve *nerve, *n;
  int i, k, count = 0;

  if( dest->synapse_num == 0 ) return 0;
  if( !( map = zAlloc( nzSynapse*, dest->synapse_num ) ) ){
    ZALLOCERROR();
    return -1;
  }
  for( i=0; i<dest->nerve_num; i++ ){
    nerve = dest->nerve[i];
    if( !( n = _nzNetFindCorrespondingNerve( src, nerve ) ) ) continue;
    k = _nzNetSynapseIndex( dest, nerve->syn );
    if( !zTensorShapeIs( nerve->syn->w, n->syn->w->rank, n->syn->w->shape ) ){
      ZRUNERROR( NZ_ERR_COPY_SHAPE, zName(nerve->dst), zName(nerve->src) );
      goto FAILURE;
    }
    if( map[k] && map[k] != n->syn ){
      ZRUNERROR( NZ_ERR_COPY_AMBIGUOUS, zName(nerve->dst), zName(nerve->src) );
      goto FAILURE;
    }
    map[k] = n->syn;
  }
  for( k=0; k<dest->synapse_num; k++ )
    if( map[k] ){
      zTensorCopyNC( map[k]->w, dest->synapse[k]->w );
      count++;
    }
  zFree( map );
  return count;
 FAILURE:
  zFree( map );
  return -1;
}

/* initialize a network. */
void nzNetInit(nzNet *net)
{
  zNameSetPtr( net, NULL );
  net->dt = 1;
  nzTrainerInit( &net->trainer );
  net->ganglion = NULL; net->ganglion_num = 0;
  net->nerve = NULL;    net->nerve_num = 0;
  net->synapse = NULL;  net->synapse_num = 0;
  net->_order = NULL;
  net->_work = NULL;
  net->_work_size = 0;
  net->_t = net->_grad_count = net->_dropout_t = 0;
  net->_loss_sum = 0;
  net->_dropout_hold = net->_locked = false;
}

/* destroy a network. */
void nzNetDestroy(nzNet *net)
{
  int i;

  for( i=0; i<net->nerve_num; i++ ) _nzNerveFree( net->nerve[i] );
  for( i=0; i<net->synapse_num; i++ ) _nzSynapseFree( net->synapse[i] );
  for( i=0; i<net->ganglion_num; i++ ) _nzGanglionFree( net->ganglion[i] );
  zFree( net->nerve );
  zFree( net->synapse );
  zFree( net->ganglion );
  zFree( net->_order );
  zFree( net->_work );
  zNameFree( net );
  nzNetInit( net );
}

/* add a ganglion without preparing the network. */
nzGanglion *_nzNetAddGanglion(nzNet *net, const char *name, int type, int n, int spatial_num, const int spatial[], const char *func)
{
  nzGanglion *g;

  if( _nzNetIsLocked( net, "adding a ganglion" ) || !_nzNameIsValid( name ) ) return NULL;
  /* the constant ganglion for biases is the first ganglion */
  if( net->ganglion_num == 0 && type != NZ_GANGLION_CONST &&
      !_nzNetAddGanglion( net, NZ_BIAS_NAME, NZ_GANGLION_CONST, 1, 0, NULL, "identity" ) ) return NULL;
  if( nzNetFindGanglion( net, name ) ){
    ZRUNERROR( NZ_ERR_DUP_NAME, name );
    return NULL;
  }
  if( !( g = _nzGanglionAlloc( name, type, n, spatial_num, spatial ) ) ) return NULL;
  if( type == NZ_GANGLION_CONST ) zTensorSetAll( g->y, 1 );
  if( ( func && !_nzGanglionSetFunc( g, func, NULL ) ) ||
      !_nzPtrArrayAdd( (void ***)&net->ganglion, &net->ganglion_num, g ) ){
    _nzGanglionFree( g );
    return NULL;
  }
  return g;
}

/* add a ganglion. */
nzGanglion *nzNetAddGanglion(nzNet *net, const char *name, int n, int spatial_num, const int spatial[], const char *func)
{
  nzGanglion *g;

  if( !( g = _nzNetAddGanglion( net, name, NZ_GANGLION_NORMAL, n, spatial_num, spatial, func ) ) ) return NULL;
  if( !_nzNetAddBias( net, g, NULL ) || !_nzNetPrepare( net ) ){
    nzNetDeleteGanglion( net, g );
    return NULL;
  }
  return g;
}

/* add an input ganglion. */
nzGanglion *nzNetAddInput(nzNet *net, const char *name, int n, int spatial_num, const int spatial[])
{
  nzGanglion *g;

  if( !( g = _nzNetAddGanglion( net, name, NZ_GANGLION_INPUT, n, spatial_num, spatial, "identity" ) ) ) return NULL;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteGanglion( net, g );
    return NULL;
  }
  return g;
}

/* set the output function of a ganglion. */
bool nzNetSetFunc(nzNet *net, nzGanglion *g, const char *name, const double *prm)
{
  if( !_nzGanglionSetFunc( g, name, prm ) ) return false;
  if( g->rls && !_nzGanglionCheckRLS( g ) ) return false;
  return true;
}

/* set the dynamics of a ganglion. */
bool nzNetSetDyn(nzNet *net, nzGanglion *g, const char *name, const double *prm)
{
  if( _nzNetIsLocked( net, "setting dynamics" ) ) return false;
  return _nzGanglionSetDyn( g, name, prm ) && _nzNetPrepare( net );
}

/* set the loss function of a ganglion. */
bool nzNetSetLoss(nzNet *net, nzGanglion *g, const char *name, const double *prm)
{
  if( _nzNetIsLocked( net, "setting a loss" ) ) return false;
  return _nzGanglionSetLoss( g, name, prm ) && _nzNetPrepare( net );
}

/* allocate the weights of elements of the loss of a ganglion. */
bool nzNetSetLossWeight(nzNet *net, nzGanglion *g)
{
  if( _nzNetIsLocked( net, "setting weights of a loss" ) ) return false;
  if( !nzGanglionHasLoss( g ) ){
    ZRUNERROR( NZ_ERR_UNKNOWN_LOSS, "(none)" );
    return false;
  }
  if( !g->loss_weight && !( g->loss_weight = zTensorAllocCapacity( g->z->rank, g->z->shape, g->z->capacity ) ) ) return false;
  zTensorSetAll( g->loss_weight, 1 );
  return true;
}

/* attach an RLS learner to a ganglion. */
bool nzNetSetRLS(nzNet *net, nzGanglion *g, double lambda, double delta)
{
  if( _nzNetIsLocked( net, "setting RLS" ) ) return false;
  if( !_nzGanglionCheckRLS( g ) ) return false;
  if( !_nzGanglionSetRLS( g, lambda, delta ) ) return false;
  if( !_nzNetPrepare( net ) ){
    nzNetUnsetRLS( net, g );
    return false;
  }
  return true;
}

/* detach an RLS learner from a ganglion. */
bool nzNetUnsetRLS(nzNet *net, nzGanglion *g)
{
  if( _nzNetIsLocked( net, "unsetting RLS" ) ) return false;
  if( g->rls ){
    zTensorFree( g->rls->P );
    zTensorFree( g->rls->_phi );
    zTensorFree( g->rls->_pphi );
    zFree( g->rls );
  }
  return _nzNetPrepare( net );
}

/* set the scale of the learning rate of a synapse. */
bool nzNetSetSynapseRateScale(nzNet *net, nzSynapse *syn, double r)
{
  double r_old;

  r_old = syn->rate_scale;
  if( ( r_old == 0 ) == ( r == 0 ) ){ /* trainability unchanged */
    syn->rate_scale = r;
    return true;
  }
  if( _nzNetIsLocked( net, r == 0 ? "freezing a synapse" : "unfreezing a synapse" ) ) return false;
  syn->rate_scale = r;
  if( !_nzNetPrepare( net ) ){
    syn->rate_scale = r_old;
    _nzNetPrepare( net );
    return false;
  }
  return true;
}

/* the nerve of the bias of a ganglion. */
nzNerve *_nzGanglionBiasNerve(const nzGanglion *g)
{
  int i;

  for( i=0; i<g->_in_num; i++ )
    if( _nzNerveIsBias( g->_in[i] ) ) return g->_in[i];
  return NULL;
}

/* the synapse of the bias of a ganglion. */
nzSynapse *nzGanglionBias(const nzGanglion *g)
{
  nzNerve *nerve;

  return ( nerve = _nzGanglionBiasNerve( g ) ) ? nerve->syn : NULL;
}

/* add the bias to a ganglion without preparing the network. */
nzNerve *_nzNetAddBias(nzNet *net, nzGanglion *g, const char *synname)
{
  nzNerve *nerve;

  if( ( nerve = _nzGanglionBiasNerve( g ) ) ) return nerve;
  return _nzNetConnectGanglia( net, NZ_NERVE_DENSE, _nzNetBias(net), g, 0, NULL, NULL, NULL, NULL, false, NULL, synname );
}

/* give or remove the bias of a ganglion. */
bool nzNetSetBias(nzNet *net, nzGanglion *g, bool bias)
{
  nzNerve *nerve;

  if( ( nerve = _nzGanglionBiasNerve( g ) ) )
    return bias ? true : nzNetDeleteNerve( net, nerve );
  if( !bias ) return true;
  if( !( nerve = _nzNetAddBias( net, g, NULL ) ) ) return false;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteNerve( net, nerve );
    return false;
  }
  return true;
}

/* enable the statistics of the derivatives of the output function of a ganglion. */
bool nzNetGanglionEnableFuncGrad(nzNet *net, nzGanglion *g)
{
  int shape, capacity;

  if( g->type != NZ_GANGLION_NORMAL ){
    ZRUNERROR( NZ_ERR_FUNCGRAD_SOURCE, zName(g) );
    return false;
  }
  if( g->func.com == &nz_func_softmax ){
    ZRUNERROR( NZ_ERR_FUNCGRAD_FUNC, nzFuncTypeStr( &g->func ), zName(g) );
    return false;
  }
  if( !g->_funcgrad ){
    if( _nzNetIsLocked( net, "enabling derivatives of the output function" ) ) return false;
    shape = nzGanglionNeuronNum( g );
    capacity = nzGanglionNeuronCapacity( g );
    if( !( g->_funcgrad = zTensorAllocCapacity( 1, &shape, &capacity ) ) ) return false;
  }
  nzGanglionResetFuncGrad( g );
  return true;
}

/* disable the statistics of the derivatives of the output function of a ganglion. */
void nzNetGanglionDisableFuncGrad(nzNet *net, nzGanglion *g)
{
  zTensorFree( g->_funcgrad );
  g->_funcgrad = NULL;
  g->_funcgrad_count = 0;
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

/* set dropout of a ganglion. */
bool nzNetSetDropout(nzNet *net, nzGanglion *g, double p, int unit)
{
  if( !( p > 0 && g->_mask ) && _nzNetIsLocked( net, "setting dropout" ) ) return false;
  if( !( p >= 0 && p < 1 ) ){
    ZRUNERROR( NZ_ERR_INVALID_DROPOUT, p );
    return false;
  }
  if( unit < NZ_DROPOUT_ELEM || unit > NZ_DROPOUT_GANGLION ){
    ZRUNERROR( NZ_ERR_UNKNOWN_DROPOUT_UNIT, "(invalid unit)" );
    return false;
  }
  if( p > 0 && g->type != NZ_GANGLION_NORMAL ){
    ZRUNERROR( NZ_ERR_DROPOUT_SOURCE, zName(g) );
    return false;
  }
  if( p > 0 && g->rls ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "ganglion has dropout" );
    return false;
  }
  g->dropout = p;
  g->dropout_unit = unit;
  return _nzNetPrepare( net );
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

/* add a synapse to a network. */
bool _nzNetAddSynapse(nzNet *net, nzSynapse *syn)
{
  if( zNamePtr(syn) && nzNetFindSynapse( net, zNamePtr(syn) ) ){
    ZRUNERROR( NZ_ERR_DUP_NAME, zNamePtr(syn) );
    return false;
  }
  return _nzPtrArrayAdd( (void ***)&net->synapse, &net->synapse_num, syn );
}

/* add a nerve without preparing the network. */
nzNerve *_nzNetConnectGanglia(nzNet *net, int type, nzGanglion *src, nzGanglion *dst, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, bool transpose, const char *name, const char *synname)
{
  nzNerve *nerve;
  int rank, *shape = NULL, *capacity = NULL, i, nsp;
  bool newsyn = false;

  if( _nzNetIsLocked( net, "adding a nerve" ) ) return NULL;
  if( dst->type != NZ_GANGLION_NORMAL ){
    ZRUNERROR( NZ_ERR_NERVE_TO_SOURCE, zName(dst) );
    return NULL;
  }
  if( delay < 0 ){
    ZRUNERROR( NZ_ERR_INVALID_DELAY, delay );
    return NULL;
  }
  if( name ){
    if( !_nzNameIsValid( name ) ) return NULL;
    if( nzNetFindNerve( net, name ) ){
      ZRUNERROR( NZ_ERR_DUP_NAME, name );
      return NULL;
    }
  }
  if( synname && !syn && !_nzNameIsValid( synname ) ) return NULL;
  if( !( nerve = zAlloc( nzNerve, 1 ) ) ){
    ZALLOCERROR();
    return NULL;
  }
  if( name && !zNameSet( nerve, name ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  nerve->type = type;
  nerve->src = src;
  nerve->dst = dst;
  nerve->delay = delay;
  nerve->transpose = type == NZ_NERVE_DENSE ? transpose : false;
  nsp = src->z->rank - 1;
  if( !( shape = zAlloc( int, nsp+2 ) ) || !( capacity = zAlloc( int, nsp+2 ) ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  if( type == NZ_NERVE_CONV ){
    if( nsp == 0 ){
      ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(src) );
      goto FAILURE;
    }
    if( !( nerve->ksize = zAlloc( int, nsp ) ) || !( nerve->stride = zAlloc( int, nsp ) ) || !( nerve->pad = zAlloc( int, nsp ) ) ){
      ZALLOCERROR();
      goto FAILURE;
    }
    for( i=0; i<nsp; i++ ){
      if( syn && syn->w->rank == nsp + 2 )
        nerve->ksize[i] = zTensorShape( syn->w, i+2 );
      else
        nerve->ksize[i] = ksize && ksize[i] > 0 ? ksize[i] : 1;
      nerve->stride[i] = stride && stride[i] > 0 ? stride[i] : 1;
      nerve->pad[i] = pad && pad[i] > 0 ? pad[i] : 0;
    }
  }
  if( syn ){
    nerve->syn = syn;
    if( !_nzNerveWeightShape( nerve, &rank, shape, capacity ) ) goto FAILURE;
    if( !zTensorShapeIs( syn->w, rank, shape ) ){
      ZRUNERROR( NZ_ERR_SYNAPSE_SHAPE, zName(syn) );
      goto FAILURE;
    }
  } else{
    if( !_nzNerveWeightShape( nerve, &rank, shape, capacity ) ) goto FAILURE;
    if( !( syn = _nzSynapseAlloc( synname, rank, shape, capacity ) ) ) goto FAILURE;
    if( !_nzNetAddSynapse( net, syn ) ){
      _nzSynapseFree( syn );
      goto FAILURE;
    }
    nerve->syn = syn;
    newsyn = true;
    if( !_nzSynapsePrepareTrain( syn, nzTrainerStateNum( &net->trainer ) ) ) goto FAILURE;
    _nzNerveInitWeight( nerve );
  }
  if( !_nzPtrArrayAdd( (void ***)&net->nerve, &net->nerve_num, nerve ) ) goto FAILURE;
  if( !_nzPtrArrayAdd( (void ***)&dst->_in, &dst->_in_num, nerve ) ){
    _nzPtrArrayRemove( (void **)net->nerve, &net->nerve_num, nerve );
    goto FAILURE;
  }
  syn->_ref++;
  zFree( shape );
  zFree( capacity );
  return nerve;
 FAILURE:
  if( newsyn ){
    _nzPtrArrayRemove( (void **)net->synapse, &net->synapse_num, nerve->syn );
    _nzSynapseFree( nerve->syn );
  }
  zFree( shape );
  zFree( capacity );
  _nzNerveFree( nerve );
  return NULL;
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

/* add a ganglion that receives a convolution. */
nzGanglion *nzNetAddGanglionConv(nzNet *net, const char *name, int n, nzGanglion *src, const int ksize[], const int stride[], const int pad[], const char *func)
{
  nzGanglion *g = NULL;
  int *spatial;

  if( src->z->rank < 2 ){
    ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(src) );
    return NULL;
  }
  if( !( spatial = zAlloc( int, src->z->rank-1 ) ) ){
    ZALLOCERROR();
    return NULL;
  }
  if( nzGanglionConvSpatialSize( src, ksize, stride, pad, spatial ) &&
      ( g = nzNetAddGanglion( net, name, n, src->z->rank-1, spatial, func ) ) &&
      !nzNetConnectGangliaConv( net, src, g, 0, ksize, stride, pad, NULL, NULL, NULL ) ){
    nzNetDeleteGanglion( net, g );
    g = NULL;
  }
  zFree( spatial );
  return g;
}

/* add a dense nerve. */
nzNerve *nzNetConnectGanglia(nzNet *net, nzGanglion *src, nzGanglion *dst, int delay, nzSynapse *syn, bool transpose, const char *name, const char *synname)
{
  nzNerve *nerve;

  if( src->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_NERVE_FROM_BIAS, zName(dst) );
    return NULL;
  }
  if( !( nerve = _nzNetConnectGanglia( net, NZ_NERVE_DENSE, src, dst, delay, NULL, NULL, NULL, syn, transpose, name, synname ) ) ) return NULL;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteNerve( net, nerve );
    return NULL;
  }
  return nerve;
}

/* add a convolution nerve. */
nzNerve *nzNetConnectGangliaConv(nzNet *net, nzGanglion *src, nzGanglion *dst, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, const char *name, const char *synname)
{
  nzNerve *nerve;

  if( src->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_NERVE_FROM_BIAS, zName(dst) );
    return NULL;
  }
  if( !( nerve = _nzNetConnectGanglia( net, NZ_NERVE_CONV, src, dst, delay, ksize, stride, pad, syn, false, name, synname ) ) ) return NULL;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteNerve( net, nerve );
    return NULL;
  }
  return nerve;
}

/* delete a nerve. */
bool nzNetDeleteNerve(nzNet *net, nzNerve *nerve)
{
  nzSynapse *syn;

  if( _nzNetIsLocked( net, "deleting a nerve" ) ) return false;
  syn = nerve->syn;
  _nzPtrArrayRemove( (void **)net->nerve, &net->nerve_num, nerve );
  _nzPtrArrayRemove( (void **)nerve->dst->_in, &nerve->dst->_in_num, nerve );
  _nzNerveFree( nerve );
  if( --syn->_ref <= 0 ){
    _nzPtrArrayRemove( (void **)net->synapse, &net->synapse_num, syn );
    _nzSynapseFree( syn );
  }
  return _nzNetPrepare( net );
}

/* delete a ganglion. */
bool nzNetDeleteGanglion(nzNet *net, nzGanglion *g)
{
  nzNerve *nerve;
  int i;

  if( _nzNetIsLocked( net, "deleting a ganglion" ) ) return false;
  if( g->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_RESERVED_NAME, zName(g) );
    return false;
  }
  for( i=0; i<net->nerve_num; i++ )
    if( ( net->nerve[i]->src == g || net->nerve[i]->dst == g ) && !_nzNerveIsBias( net->nerve[i] ) ){
      ZRUNERROR( NZ_ERR_GANGLION_IN_USE, zName(g) );
      return false;
    }
  if( ( nerve = _nzGanglionBiasNerve( g ) ) && !nzNetDeleteNerve( net, nerve ) ) return false;
  _nzPtrArrayRemove( (void **)net->ganglion, &net->ganglion_num, g );
  _nzGanglionFree( g );
  return _nzNetPrepare( net );
}

/* set the time step. */
bool nzNetSetDT(nzNet *net, double dt)
{
  if( _nzNetIsLocked( net, "setting the time step" ) ) return false;
  if( dt <= 0 ){
    ZRUNERROR( NZ_ERR_INVALID_DT, dt );
    return false;
  }
  net->dt = dt;
  return _nzNetPrepare( net );
}

/* set the setting of BPTT. */
bool nzNetSetBPTT(nzNet *net, int k, int h)
{
  if( _nzNetIsLocked( net, "setting BPTT" ) ) return false;
  if( k < 1 || h < 1 ){
    ZRUNERROR( NZ_ERR_INVALID_SIZE, k < 1 ? k : h );
    return false;
  }
  net->trainer.bptt_k = k;
  net->trainer.bptt_h = h;
  return _nzNetPrepare( net );
}

/* set the type of the optimizer. */
bool nzNetSetTrainType(nzNet *net, int type)
{
  if( _nzNetIsLocked( net, "setting the optimizer" ) ) return false;
  if( type < NZ_TRAIN_SGD || type > NZ_TRAIN_ARMIJO ){
    ZRUNERROR( NZ_ERR_UNKNOWN_OPT, "(invalid type)" );
    return false;
  }
  net->trainer.type = type;
  net->trainer.ls_rate = 0; /* the backtracking restarts */
  net->trainer.ls_shrink = 0;
  return _nzNetPrepare( net );
}

/* ********************************************************** */
/* preparation of workspace
 * ********************************************************** */

/* determine the order of evaluation of ganglia. */
/* Source ganglia and ganglia with dynamics come first, since their outputs are known at the beginning of
 * a step. The other ganglia are sorted topologically along nerves without delay (Kahn's algorithm). */
static bool _nzNetSortGanglia(nzNet *net)
{
  nzGanglion **order;
  int *indeg, i, j, n = 0, head;

  if( !( order = (nzGanglion **)realloc( net->_order, sizeof(nzGanglion*) * ( net->ganglion_num > 0 ? net->ganglion_num : 1 ) ) ) ){
    ZALLOCERROR();
    return false;
  }
  net->_order = order;
  if( !( indeg = zAlloc( int, net->ganglion_num > 0 ? net->ganglion_num : 1 ) ) ){
    ZALLOCERROR();
    return false;
  }
  for( i=0; i<net->ganglion_num; i++ ){
    net->ganglion[i]->_order = i; /* temporarily used as the index in the array */
    if( !_nzGanglionIsStatic( net->ganglion[i] ) ) order[n++] = net->ganglion[i];
  }
  for( i=0; i<net->nerve_num; i++ )
    if( net->nerve[i]->delay == 0 && _nzGanglionIsStatic( net->nerve[i]->src ) && _nzGanglionIsStatic( net->nerve[i]->dst ) )
      indeg[net->nerve[i]->dst->_order]++;
  for( i=0; i<net->ganglion_num; i++ )
    if( _nzGanglionIsStatic( net->ganglion[i] ) && indeg[i] == 0 ) order[n++] = net->ganglion[i];
  for( head=0; head<n; head++ ){
    if( !_nzGanglionIsStatic( order[head] ) ) continue;
    for( j=0; j<net->nerve_num; j++ )
      if( net->nerve[j]->src == order[head] && net->nerve[j]->delay == 0 && _nzGanglionIsStatic( net->nerve[j]->dst ) )
        if( --indeg[net->nerve[j]->dst->_order] == 0 ) order[n++] = net->nerve[j]->dst;
  }
  if( n < net->ganglion_num ){
    for( i=0; i<net->ganglion_num; i++ )
      if( indeg[i] > 0 ){
        ZRUNERROR( NZ_ERR_ALGEBRAIC_LOOP, zName(net->ganglion[i]) );
        break;
      }
    zFree( indeg );
    return false;
  }
  zFree( indeg );
  for( i=0; i<net->ganglion_num; i++ ) order[i]->_order = i;
  return true;
}

/* fit a ring buffer to a length and the shape of a tensor. */
static bool _nzRingFit(zTensorRing *ring, int len, const zTensorStruct *t)
{
  int i;

  if( ring->data ){
    if( ring->data->rank == t->rank + 1 ){
      for( i=0; i<t->rank; i++ )
        if( ring->data->shape[i+1] != t->shape[i] || ring->data->capacity[i+1] != t->capacity[i] ) break;
      if( i == t->rank ) return zTensorRingResize( ring, len );
    }
    zTensorRingFree( ring );
  }
  return zTensorRingAlloc( ring, len, t->rank, t->shape, t->capacity );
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

/* fit a tensor of internal states of a ganglion to its dynamics. */
static bool _nzGanglionFitState(nzGanglion *g, zTensor *x)
{
  int *shape, *capacity, i;
  bool ret = true;

  if( *x && zTensorShape(*x,0) == nzDynStateNum( &g->dyn ) && zTensorCapacity(*x,1) == nzGanglionNeuronCapacity(g) &&
      zTensorShape(*x,1) == nzGanglionNeuronNum(g) ) return true;
  zTensorFree( *x );
  if( !( shape = zAlloc( int, 2*(g->z->rank+1) ) ) ){
    ZALLOCERROR();
    return false;
  }
  capacity = shape + g->z->rank + 1;
  shape[0] = capacity[0] = nzDynStateNum( &g->dyn );
  for( i=0; i<g->z->rank; i++ ){
    shape[i+1] = g->z->shape[i];
    capacity[i+1] = g->z->capacity[i];
  }
  if( !( *x = zTensorAllocCapacity( g->z->rank+1, shape, capacity ) ) ) ret = false;
  zFree( shape );
  return ret;
}

/* prepare an RLS learner. */
static bool _nzGanglionPrepareRLS(nzGanglion *g)
{
  int n, cap, shape[2], capacity[2];
  nzRLS *rls;

  if( !( rls = g->rls ) ) return true;
  if( !_nzGanglionCheckRLS( g ) ) return false;
  n = _nzRLSDim( g, &cap );
  if( rls->P && zTensorShape(rls->P,0) == n && zTensorCapacity(rls->P,0) >= cap ) return true;
  zTensorFree( rls->P );
  zTensorFree( rls->_phi );
  zTensorFree( rls->_pphi );
  shape[0] = shape[1] = n;
  capacity[0] = capacity[1] = cap;
  if( !( rls->P = zTensorAllocCapacity( 2, shape, capacity ) ) ||
      !( rls->_phi = zTensorAllocCapacity( 1, shape, capacity ) ) ||
      !( rls->_pphi = zTensorAllocCapacity( 1, shape, capacity ) ) ) return false;
  _nzRLSReset( g );
  return true;
}

/* offsets of spatial positions of weights of a dense nerve from a spatial ganglion to a non-spatial one. */
static bool _nzNervePrepare(nzNerve *nerve)
{
  int p, q, a, off, nsp;
  zTensor w;

  if( nerve->type != NZ_NERVE_DENSE || nerve->dst->z->rank != 1 || nerve->src->z->rank == 1 ){
    zFree( nerve->_wsp_off );
    return true;
  }
  if( !nerve->_wsp_off && !( nerve->_wsp_off = zAlloc( int, nerve->src->_sp_num ) ) ){
    ZALLOCERROR();
    return false;
  }
  w = nerve->syn->w;
  nsp = nerve->src->z->rank - 1;
  for( p=0; p<nerve->src->_sp_num; p++ ){
    for( off=0, q=p, a=nsp-1; a>=0; a-- ){
      off += ( q % w->shape[a+2] ) * w->stride[a+2];
      q /= w->shape[a+2];
    }
    nerve->_wsp_off[p] = off;
  }
  return true;
}

/* prepare workspace of dropout of a ganglion. */
static bool _nzGanglionPrepareDropout(nzGanglion *g, int len)
{
  if( g->dropout <= 0 ){
    zTensorFree( g->_mask ); g->_mask = NULL;
    zTensorFree( g->_y0 ); g->_y0 = NULL;
    zTensorRingFree( &g->_mh );
    return true;
  }
  if( !g->_mask ){
    if( !( g->_mask = zTensorAllocCapacity( g->y->rank, g->y->shape, g->y->capacity ) ) ) return false;
    zTensorSetAll( g->_mask, 1 );
  }
  if( !g->_y0 && !( g->_y0 = zTensorAllocCapacity( g->y->rank, g->y->shape, g->y->capacity ) ) ) return false;
  return _nzRingFit( &g->_mh, len, g->y );
}

/* prepare workspace of a network. */
bool _nzNetPrepare(nzNet *net)
{
  nzGanglion *g;
  int i, j, dmax, len, ws, wsmax = 0, nstate;
  double *work;

  if( !_nzNetSortGanglia( net ) ) return false;
  nstate = nzTrainerStateNum( &net->trainer );
  for( i=0; i<net->synapse_num; i++ ){
    net->synapse[i]->_rls = false;
    if( !_nzSynapsePrepareTrain( net->synapse[i], nstate ) ) return false;
  }
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->ganglion[i];
    for( dmax=0, j=0; j<net->nerve_num; j++ )
      if( net->nerve[j]->src == g && net->nerve[j]->delay > dmax ) dmax = net->nerve[j]->delay;
    len = net->trainer.bptt_h + dmax;
    if( !_nzRingFit( &g->_yh, len, g->y ) ||
        !_nzRingFit( &g->_zh, len, g->z ) ||
        !_nzRingFit( &g->_gyh, net->trainer.bptt_h, g->y ) ) return false;
    if( nzGanglionHasDyn( g ) ){
      if( !g->x || zTensorShape(g->x,0) != nzDynStateNum( &g->dyn ) ){
        if( !_nzGanglionFitState( g, &g->x ) ) return false;
        _nzGanglionSetSpOff( g );
        nzGanglionInitState( g );
      }
      if( !_nzGanglionFitState( g, &g->_gx ) ||
          !_nzGanglionFitState( g, &g->_gxn ) ||
          !_nzRingFit( &g->_xh, len, g->x ) ) return false;
      if( ( ws = nzDynWorkSize( &g->dyn, net->dt ) ) > wsmax ) wsmax = ws;
    } else{
      zTensorFree( g->x ); g->x = NULL;
      zTensorFree( g->_gx ); g->_gx = NULL;
      zTensorFree( g->_gxn ); g->_gxn = NULL;
      zTensorRingFree( &g->_xh );
    }
    if( !_nzGanglionPrepareDropout( g, net->trainer.bptt_h ) ) return false;
    if( !_nzGanglionPrepareRLS( g ) ) return false;
    if( g->rls )
      for( j=0; j<g->_in_num; j++ )
        if( _nzSynapseIsTrainable( g->_in[j]->syn ) ) g->_in[j]->syn->_rls = true;
    _nzGanglionSetSpOff( g );
  }
  for( i=0; i<net->nerve_num; i++ )
    if( !_nzNervePrepare( net->nerve[i] ) ) return false;
  if( wsmax > net->_work_size ){
    if( !( work = (double *)realloc( net->_work, sizeof(double) * wsmax ) ) ){
      ZALLOCERROR();
      return false;
    }
    net->_work = work;
    net->_work_size = wsmax;
  }
  return nzNetCheck( net );
}
