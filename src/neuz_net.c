/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net - construction of networks.
 */

#include <neuz/neuz_net_internal.h>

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
/* recursive least squares of a ganglion with incoming nerves
 * ********************************************************** */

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
  if( g->combine != &nz_combine_sum ){
    ZRUNERROR( NZ_ERR_RLS_CONDITION, zName(g), "combination is not the sum" );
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
    if( nerve->com != &nz_nerve_dense || nerve->src->z->rank != 1 || nerve->transpose ){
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
    if( n->com == nerve->com && n->delay == nerve->delay &&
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
  if( !_nzNetAddBias( net, g, false, NULL ) || !_nzNetPrepare( net ) ){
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

/* set a combination of the contributions of nerves to a ganglion. */
bool nzNetSetCombine(nzNet *net, nzGanglion *g, const char *name)
{
  const nzCombineCom *org;
  nzNerve *bias;

  if( _nzNetIsLocked( net, "setting a combination" ) ) return false;
  org = g->combine;
  if( !_nzGanglionSetCombine( g, name ) ) return false;
  if( org == &nz_combine_sum && g->combine != &nz_combine_sum && ( bias = _nzGanglionBiasNerve( g ) ) &&
      !nzNetDeleteNerve( net, bias ) ) goto FAILURE; /* nzNetDeleteNerve() prepares the network */
  if( _nzNetPrepare( net ) ) return true;
 FAILURE:
  g->combine = org;
  _nzNetPrepare( net );
  return false;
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

/* add the bias to a ganglion without preparing the network. */
nzNerve *_nzNetAddBias(nzNet *net, nzGanglion *g, bool spatial, const char *synname)
{
  nzNerve *nerve;

  if( ( nerve = _nzGanglionBiasNerve( g ) ) ) return nerve;
  return _nzNetConnectGanglia( net, spatial ? &nz_nerve_spread : &nz_nerve_dense, _nzNetBias(net), g, NULL, 0,
    NULL, NULL, NULL, NULL, false, NULL, synname );
}

/* give or remove the bias of a ganglion. */
bool nzNetSetBias(nzNet *net, nzGanglion *g, bool bias)
{
  nzNerve *nerve;

  if( ( nerve = _nzGanglionBiasNerve( g ) ) )
    return bias ? true : nzNetDeleteNerve( net, nerve );
  if( !bias ) return true;
  if( !( nerve = _nzNetAddBias( net, g, false, NULL ) ) ) return false;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteNerve( net, nerve );
    return false;
  }
  return true;
}

/* convert the bias of a ganglion between a bias shared by spatial positions and a bias at each spatial
 * position; the shared value is copied to all positions, or the mean over positions is shared. */
static bool _nzNetConvertBias(nzNet *net, nzGanglion *g, nzNerve *nerve, bool spatial)
{
  nzNerve *nn;
  zTensor w;
  char synname[BUFSIZ];
  double rate_scale, *v;
  int i, p, n, ns;

  if( nerve->syn->_ref > 1 ){
    ZRUNERROR( NZ_ERR_BIAS_SHARED, zName(g) );
    return false;
  }
  n = nzGanglionNeuronNum( g );
  if( !( v = zAlloc( double, n ) ) ){
    ZALLOCERROR();
    return false;
  }
  w = nerve->syn->w;
  for( i=0; i<n; i++ ){
    if( spatial )
      v[i] = w->buf[i*w->stride[0]];
    else{
      for( p=0; p<g->_sp_num; p++ ) v[i] += w->buf[i*w->stride[0]+nerve->_wsp_off[p]];
      v[i] /= g->_sp_num;
    }
  }
  zStrCopy( synname, zNamePtr(nerve->syn) ? zNamePtr(nerve->syn) : "", BUFSIZ );
  rate_scale = nerve->syn->rate_scale;
  nzNetDeleteNerve( net, nerve );
  if( !( nn = _nzNetAddBias( net, g, spatial, synname[0] ? synname : NULL ) ) || !_nzNetPrepare( net ) ){
    zFree( v );
    return false;
  }
  w = nn->syn->w;
  ns = spatial ? g->_sp_num : 1;
  for( i=0; i<n; i++ )
    for( p=0; p<ns; p++ ) w->buf[i*w->stride[0]+( spatial ? nn->_wsp_off[p] : 0 )] = v[i];
  zFree( v );
  return nzNetSetSynapseRateScale( net, nn->syn, rate_scale );
}

/* set if the bias of a ganglion has different values at spatial positions. */
bool nzNetSetBiasSpatial(nzNet *net, nzGanglion *g, bool spatial)
{
  nzNerve *nerve;

  if( spatial && g->z->rank == 1 ){
    ZRUNERROR( NZ_ERR_BIAS_SPATIAL, zName(g) );
    return false;
  }
  if( !( nerve = _nzGanglionBiasNerve( g ) ) ){
    if( _nzNetIsLocked( net, "adding a bias" ) ) return false;
    if( !( nerve = _nzNetAddBias( net, g, spatial, NULL ) ) ) return false;
    if( !_nzNetPrepare( net ) ){
      nzNetDeleteNerve( net, nerve );
      return false;
    }
    return true;
  }
  if( ( nerve->com == &nz_nerve_spread ) == spatial ) return true;
  if( _nzNetIsLocked( net, "converting a bias" ) ) return false;
  return _nzNetConvertBias( net, g, nerve, spatial );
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
nzNerve *_nzNetConnectGanglia(nzNet *net, const nzNerveCom *com, nzGanglion *src, nzGanglion *dst, nzGanglion *mod, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, bool transpose, const char *name, const char *synname)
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
  nerve->com = com;
  nerve->src = src;
  nerve->dst = dst;
  nerve->delay = delay;
  nerve->mod = mod;
  nerve->transpose = com == &nz_nerve_dense || com == &nz_nerve_mod ? transpose : false;
  nsp = src->z->rank - 1;
  /* the weights have at most two axes of neurons and the spatial axes of either ganglion */
  if( !( shape = zAlloc( int, zMax(src->z->rank,dst->z->rank)+1 ) ) || !( capacity = zAlloc( int, zMax(src->z->rank,dst->z->rank)+1 ) ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  if( com == &nz_nerve_conv ){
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
  if( !( nerve = _nzNetConnectGanglia( net, &nz_nerve_dense, src, dst, NULL, delay, NULL, NULL, NULL, syn, transpose, name, synname ) ) ) return NULL;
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
  if( !( nerve = _nzNetConnectGanglia( net, &nz_nerve_conv, src, dst, NULL, delay, ksize, stride, pad, syn, false, name, synname ) ) ) return NULL;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteNerve( net, nerve );
    return NULL;
  }
  return nerve;
}

/* add a one-to-one nerve. */
nzNerve *nzNetConnectGangliaElem(nzNet *net, nzGanglion *src, nzGanglion *dst, int delay, nzSynapse *syn, const char *name, const char *synname)
{
  nzNerve *nerve;

  if( src->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_NERVE_FROM_BIAS, zName(dst) );
    return NULL;
  }
  if( !( nerve = _nzNetConnectGanglia( net, &nz_nerve_elem, src, dst, NULL, delay, NULL, NULL, NULL, syn, false, name, synname ) ) ) return NULL;
  if( !_nzNetPrepare( net ) ){
    nzNetDeleteNerve( net, nerve );
    return NULL;
  }
  return nerve;
}

/* check if a network can be written to a file. */
bool _nzNetIsWritable(const nzNet *net)
{
  int i;

  for( i=0; i<net->nerve_num; i++ )
    if( net->nerve[i]->mod ){
      ZRUNERROR( NZ_ERR_MOD_IO, zName(net->nerve[i]->dst), zName(net->nerve[i]->src) );
      return false;
    }
  return true;
}

/* add a modulated nerve. */
nzNerve *nzNetConnectGangliaMod(nzNet *net, nzGanglion *src, nzGanglion *dst, nzGanglion *mod, int delay, nzSynapse *syn, bool transpose, const char *name, const char *synname)
{
  nzNerve *nerve;

  if( src->type == NZ_GANGLION_CONST || ( mod && mod->type == NZ_GANGLION_CONST ) ){
    ZRUNERROR( NZ_ERR_NERVE_FROM_BIAS, zName(dst) );
    return NULL;
  }
  if( !( nerve = _nzNetConnectGanglia( net, &nz_nerve_mod, src, dst, mod, delay, NULL, NULL, NULL, syn, transpose, name, synname ) ) ) return NULL;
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
    if( ( net->nerve[i]->src == g || net->nerve[i]->dst == g || net->nerve[i]->mod == g ) && !_nzNerveIsBias( net->nerve[i] ) ){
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
/* a modulator is used without delay, so that it precedes the destination of a modulated nerve. */
#define _nzNerveModIsEdge(nerve) ( (nerve)->mod && _nzGanglionIsStatic( (nerve)->mod ) && _nzGanglionIsStatic( (nerve)->dst ) )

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
  for( i=0; i<net->nerve_num; i++ ){
    if( net->nerve[i]->delay == 0 && _nzGanglionIsStatic( net->nerve[i]->src ) && _nzGanglionIsStatic( net->nerve[i]->dst ) )
      indeg[net->nerve[i]->dst->_order]++;
    if( _nzNerveModIsEdge( net->nerve[i] ) ) indeg[net->nerve[i]->dst->_order]++;
  }
  for( i=0; i<net->ganglion_num; i++ )
    if( _nzGanglionIsStatic( net->ganglion[i] ) && indeg[i] == 0 ) order[n++] = net->ganglion[i];
  for( head=0; head<n; head++ ){
    if( !_nzGanglionIsStatic( order[head] ) ) continue;
    for( j=0; j<net->nerve_num; j++ ){
      if( net->nerve[j]->src == order[head] && net->nerve[j]->delay == 0 && _nzGanglionIsStatic( net->nerve[j]->dst ) )
        if( --indeg[net->nerve[j]->dst->_order] == 0 ) order[n++] = net->nerve[j]->dst;
      if( net->nerve[j]->mod == order[head] && _nzNerveModIsEdge( net->nerve[j] ) )
        if( --indeg[net->nerve[j]->dst->_order] == 0 ) order[n++] = net->nerve[j]->dst;
    }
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

/* choose the functions of the computation of the inputs of a ganglion for its combination, and prepare
 * the contributions of nerves for a combination other than the sum; the sum keeps the direct paths
 * without workspace. */
static bool _nzGanglionPrepareCombine(nzGanglion *g)
{
  int *shape, *capacity, i, m;
  bool ret = true;

  if( g->combine == &nz_combine_sum ){
    g->_input = _nzGanglionInputSum;
    g->_backward_in = _nzGanglionBackwardInSum;
    g->_jvp_in = _nzGanglionJVPInSum;
    zTensorFree( g->_c ); g->_c = NULL;
    zFree( g->_cp );
    g->_c_num = 0;
    return true;
  }
  g->_input = _nzGanglionInputCombine;
  g->_backward_in = _nzGanglionBackwardInCombine;
  g->_jvp_in = _nzGanglionJVPInCombine;
  for( m=0, i=0; i<g->_in_num; i++ )
    if( !_nzNerveIsBias( g->_in[i] ) ) m++;
  if( g->_c && g->_c_num == m && zTensorCapacity(g->_c,1) == nzGanglionNeuronCapacity(g) &&
      zTensorShape(g->_c,1) == nzGanglionNeuronNum(g) ) return true;
  zTensorFree( g->_c ); g->_c = NULL;
  zFree( g->_cp );
  if( !( shape = zAlloc( int, 2*(g->z->rank+1) ) ) || !( g->_cp = zAlloc( const double*, m+1 ) ) ){
    ZALLOCERROR();
    zFree( shape );
    return false;
  }
  capacity = shape + g->z->rank + 1;
  shape[0] = capacity[0] = m + 1;
  for( i=0; i<g->z->rank; i++ ){
    shape[i+1] = g->z->shape[i];
    capacity[i+1] = g->z->capacity[i];
  }
  if( !( g->_c = zTensorAllocCapacity( g->z->rank+1, shape, capacity ) ) ) ret = false;
  g->_c_num = m;
  zFree( shape );
  return ret;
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
    if( !_nzGanglionPrepareDropout( g, net->trainer.bptt_h ) ||
        !_nzGanglionPrepareCombine( g ) ) return false;
    if( !_nzGanglionPrepareRLS( g ) ) return false;
    if( g->rls )
      for( j=0; j<g->_in_num; j++ )
        if( _nzSynapseIsTrainable( g->_in[j]->syn ) ) g->_in[j]->syn->_rls = true;
    _nzGanglionSetSpOff( g );
  }
  for( i=0; i<net->nerve_num; i++ )
    if( !net->nerve[i]->com->prepare( net->nerve[i] ) ) return false;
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
