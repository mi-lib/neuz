/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net_restruct - structural change of networks.
 */

#include "neuz_internal.h"

/* ********************************************************** */
/* axes of tensors related to a ganglion
 * ********************************************************** */

/* axis of the weights of a nerve that corresponds to the neurons of the destination or the source. */
static int _nzNerveAxis(const nzNerve *nerve, bool dst)
{
  if( nerve->transpose ) return dst ? 1 : 0;
  return dst ? 0 : 1;
}

/* apply an operation to the weights, the gradient and the states of a synapse. */
#define _nzSynapseForEachTensor(syn,t,op) do{\
  zTensor __ts[4];\
  int __i;\
  __ts[0] = (syn)->w; __ts[1] = (syn)->g; __ts[2] = (syn)->m; __ts[3] = (syn)->v;\
  for( __i=0; __i<4; __i++ ){\
    if( !( t = __ts[__i] ) ) continue;\
    op;\
  }\
} while(0)

/* check if a tensor has a capacity left along an axis. */
static bool _nzTensorHasRoom(const zTensorStruct *t, int axis, int n)
{
  return !t || zTensorCapacityLeft( t, axis ) >= n;
}

/* offset of the block of a nerve in the regressor of an RLS learner (-1 if the nerve is not used). */
static int _nzRLSOffset(const nzGanglion *h, const nzNerve *nerve)
{
  int k, off = 0;

  for( k=0; k<h->_in_num; k++ ){
    if( !_nzSynapseIsTrainable( h->_in[k]->syn ) ) continue;
    if( h->_in[k] == nerve ) return off;
    off += nzGanglionNeuronNum( h->_in[k]->src );
  }
  return -1;
}

/* number of blocks of a source ganglion in the regressor of an RLS learner. */
static int _nzRLSBlockNum(const nzGanglion *h, const nzGanglion *g)
{
  int k, n = 0;

  for( k=0; k<h->_in_num; k++ )
    if( _nzSynapseIsTrainable( h->_in[k]->syn ) && h->_in[k]->src == g ) n++;
  return n;
}

/* ********************************************************** */
/* capacity
 * ********************************************************** */

/* reallocate an index with a capacity. */
static bool _nzIndexReserve(zIndex idx, int capacity)
{
  int *buf;

  if( capacity <= zIndexCapacity(idx) ) return true;
  if( !( buf = (int *)realloc( zIndexBufNC(idx), sizeof(int) * capacity ) ) ){
    ZALLOCERROR();
    return false;
  }
  zIndexBufNC(idx) = buf;
  zIndexCapacity(idx) = capacity;
  idx->mode = ZEDA_ARRAY_ALLOCATED;
  return true;
}

/* shrink an index to its size. */
static void _nzIndexShrink(zIndex idx)
{
  int *buf;

  if( zIndexSizeNC(idx) == zIndexCapacity(idx) || zIndexSizeNC(idx) == 0 ) return;
  if( ( buf = (int *)realloc( zIndexBufNC(idx), sizeof(int) * zIndexSizeNC(idx) ) ) ){
    zIndexBufNC(idx) = buf;
    zIndexCapacity(idx) = zIndexSizeNC(idx);
  }
}

/* reserve tensors of a ganglion. */
static bool _nzGanglionReserveTensors(nzGanglion *g, int capacity)
{
  return zTensorReserve( g->z, 0, capacity ) &&
         zTensorReserve( g->y, 0, capacity ) &&
         zTensorReserve( g->_gz, 0, capacity ) &&
         zTensorReserve( g->_dy, 0, capacity ) &&
         ( !g->target || zTensorReserve( g->target, 0, capacity ) ) &&
         ( !g->loss_weight || zTensorReserve( g->loss_weight, 0, capacity ) ) &&
         ( !g->x || zTensorReserve( g->x, 1, capacity ) ) &&
         ( !g->_gx || zTensorReserve( g->_gx, 1, capacity ) ) &&
         ( !g->_gxn || zTensorReserve( g->_gxn, 1, capacity ) ) &&
         ( !g->_yh.data || zTensorRingReserve( &g->_yh, 0, capacity ) ) &&
         ( !g->_zh.data || zTensorRingReserve( &g->_zh, 0, capacity ) ) &&
         ( !g->_gyh.data || zTensorRingReserve( &g->_gyh, 0, capacity ) ) &&
         ( !g->_xh.data || zTensorRingReserve( &g->_xh, 1, capacity ) ) &&
         ( !g->_mask || zTensorReserve( g->_mask, 0, capacity ) ) &&
         ( !g->_y0 || zTensorReserve( g->_y0, 0, capacity ) ) &&
         ( !g->_mh.data || zTensorRingReserve( &g->_mh, 0, capacity ) ) &&
         ( !g->_funcgrad || zTensorReserve( g->_funcgrad, 0, capacity ) ) &&
         _nzIndexReserve( g->id, capacity ) &&
         _nzIndexReserve( g->disabled, capacity );
}

/* reserve the inverse correlation matrix of an RLS learner. */
static bool _nzRLSReserve(nzRLS *rls, int capacity)
{
  return zTensorReserve( rls->P, 0, capacity ) && zTensorReserve( rls->P, 1, capacity ) &&
         zTensorReserve( rls->_phi, 0, capacity ) && zTensorReserve( rls->_pphi, 0, capacity );
}

/* increase the capacity of a ganglion. */
bool nzNetGanglionReserve(nzNet *net, nzGanglion *g, int capacity)
{
  nzNerve *nerve;
  zTensor t;
  int i, n, cap;

  if( net->_locked ){
    ZRUNERROR( NZ_ERR_LOCKED, "reserving a ganglion" );
    return false;
  }
  if( capacity <= nzGanglionNeuronCapacity( g ) ) return true;
  if( !_nzGanglionReserveTensors( g, capacity ) ) return false;
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst == g ) _nzSynapseForEachTensor( nerve->syn, t, if( !zTensorReserve( t, _nzNerveAxis(nerve,true), capacity ) ) return false );
    if( nerve->src == g ) _nzSynapseForEachTensor( nerve->syn, t, if( !zTensorReserve( t, _nzNerveAxis(nerve,false), capacity ) ) return false );
  }
  for( i=0; i<net->ganglion_num; i++ ){
    if( !net->ganglion[i]->rls || ( n = _nzRLSBlockNum( net->ganglion[i], g ) ) == 0 ) continue;
    _nzRLSDim( net->ganglion[i], &cap );
    if( !_nzRLSReserve( net->ganglion[i]->rls, cap ) ) return false;
  }
  return true;
}

/* shrink a tensor and keep the capacity of an axis. */
static bool _nzTensorShrinkKeep(zTensor t, int axis, int capacity)
{
  return zTensorShrink( t ) && ( axis < 0 || zTensorReserve( t, axis, capacity ) );
}

/* decrease the capacity of a ganglion to the number of neurons. */
bool nzNetGanglionShrink(nzNet *net, nzGanglion *g)
{
  nzNerve *nerve;
  zTensor t;
  int i, axis, cap;

  if( net->_locked ){
    ZRUNERROR( NZ_ERR_LOCKED, "shrinking a ganglion" );
    return false;
  }
  if( !zTensorShrink( g->z ) || !zTensorShrink( g->y ) || !zTensorShrink( g->_gz ) || !zTensorShrink( g->_dy ) ||
      ( g->target && !zTensorShrink( g->target ) ) || ( g->loss_weight && !zTensorShrink( g->loss_weight ) ) ||
      ( g->x && !zTensorShrink( g->x ) ) || ( g->_gx && !zTensorShrink( g->_gx ) ) || ( g->_gxn && !zTensorShrink( g->_gxn ) ) ||
      ( g->_yh.data && !zTensorRingShrink( &g->_yh ) ) || ( g->_zh.data && !zTensorRingShrink( &g->_zh ) ) ||
      ( g->_gyh.data && !zTensorRingShrink( &g->_gyh ) ) || ( g->_xh.data && !zTensorRingShrink( &g->_xh ) ) ||
      ( g->_mask && !zTensorShrink( g->_mask ) ) || ( g->_y0 && !zTensorShrink( g->_y0 ) ) ||
      ( g->_mh.data && !zTensorRingShrink( &g->_mh ) ) || ( g->_funcgrad && !zTensorShrink( g->_funcgrad ) ) )
    return false;
  _nzIndexShrink( g->id );
  _nzIndexShrink( g->disabled );
  /* synapses keep the capacity of the axis of the other ganglion */
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst == g && nerve->src == g ){
      _nzSynapseForEachTensor( nerve->syn, t, if( !_nzTensorShrinkKeep( t, -1, 0 ) ) return false );
    } else
    if( nerve->dst == g ){
      axis = _nzNerveAxis( nerve, false );
      cap = nzGanglionNeuronCapacity( nerve->src );
      _nzSynapseForEachTensor( nerve->syn, t, if( !_nzTensorShrinkKeep( t, axis, cap ) ) return false );
    } else
    if( nerve->src == g ){
      axis = _nzNerveAxis( nerve, true );
      cap = nzGanglionNeuronCapacity( nerve->dst );
      _nzSynapseForEachTensor( nerve->syn, t, if( !_nzTensorShrinkKeep( t, axis, cap ) ) return false );
    }
  }
  for( i=0; i<net->ganglion_num; i++ ){
    if( !net->ganglion[i]->rls || _nzRLSBlockNum( net->ganglion[i], g ) == 0 ) continue;
    _nzRLSDim( net->ganglion[i], &cap );
    if( !_nzTensorShrinkKeep( net->ganglion[i]->rls->P, 0, cap ) || !zTensorReserve( net->ganglion[i]->rls->P, 1, cap ) ||
        !_nzTensorShrinkKeep( net->ganglion[i]->rls->_phi, 0, cap ) || !_nzTensorShrinkKeep( net->ganglion[i]->rls->_pphi, 0, cap ) )
      return false;
  }
  return true;
}

/* ********************************************************** */
/* insertion and deletion of neurons
 * ********************************************************** */

/* check if all tensors related to a ganglion have room for a new neuron, and reserve them if allowed. */
static bool _nzGanglionPrepareInsert(nzNet *net, nzGanglion *g)
{
  nzNerve *nerve;
  zTensor t;
  int i, cap;
  bool room = true;

  if( nzGanglionCapacityLeft( g ) < 1 ) room = false;
  for( i=0; i<net->nerve_num && room; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst == g ) _nzSynapseForEachTensor( nerve->syn, t, if( !_nzTensorHasRoom( t, _nzNerveAxis(nerve,true), 1 ) ) room = false );
    if( nerve->src == g ) _nzSynapseForEachTensor( nerve->syn, t, if( !_nzTensorHasRoom( t, _nzNerveAxis(nerve,false), 1 ) ) room = false );
  }
  for( i=0; i<net->ganglion_num && room; i++ )
    if( net->ganglion[i]->rls && _nzRLSBlockNum( net->ganglion[i], g ) > 0 &&
        zTensorCapacityLeft( net->ganglion[i]->rls->P, 0 ) < _nzRLSBlockNum( net->ganglion[i], g ) ) room = false;
  if( room ) return true;
  if( net->_locked ){
    ZRUNERROR( NZ_ERR_CAPACITY, zName(g) );
    return false;
  }
  cap = nzGanglionNeuronCapacity( g );
  cap = zMax( 2*cap, 4 );
  if( !nzNetGanglionReserve( net, g, cap ) ) return false;
  /* synapses and RLS learners may be short of capacity even if the ganglion has room */
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst == g ) _nzSynapseForEachTensor( nerve->syn, t, if( !zTensorReserve( t, _nzNerveAxis(nerve,true), zTensorShape(t,_nzNerveAxis(nerve,true))+1 ) ) return false );
    if( nerve->src == g ) _nzSynapseForEachTensor( nerve->syn, t, if( !zTensorReserve( t, _nzNerveAxis(nerve,false), zTensorShape(t,_nzNerveAxis(nerve,false))+1 ) ) return false );
  }
  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->rls && _nzRLSBlockNum( net->ganglion[i], g ) > 0 &&
        !_nzRLSReserve( net->ganglion[i]->rls, zTensorShape(net->ganglion[i]->rls->P,0) + _nzRLSBlockNum( net->ganglion[i], g ) ) )
      return false;
  return true;
}

/* random values of the new row of the weights of a nerve entering a new neuron. */
/* (no work array is used so that it works without allocation in a control loop.) */
static void _nzNerveInitRow(nzNerve *nerve, int pos)
{
  zTensor w;
  int axis, fan_in, fan_out, i, j, nrow, len, inner, a;
  double r, *p;

  w = nerve->syn->w;
  axis = _nzNerveAxis( nerve, true );
  fan_in = _nzNerveFanIn( nerve );
  fan_out = nzGanglionNeuronNum( nerve->dst );
  if( nerve->type == NZ_NERVE_CONV )
    for( i=2; i<w->rank; i++ ) fan_out *= zTensorShape( w, i );
  if( _nzNerveIsBias( nerve ) ) /* biases are initialized to zero */
    r = 0;
  else
  if( nerve->dst->func.com == &nz_func_relu || nerve->dst->func.com == &nz_func_leakyrelu )
    r = fan_in > 0 ? sqrt( 6.0 / fan_in ) : 0;
  else
    r = fan_in + fan_out > 0 ? sqrt( 6.0 / ( fan_in + fan_out ) ) : 0;
  nrow = zTensorRowNum( w );
  len = zTensorRowLen( w );
  if( axis == w->rank - 1 ){
    for( i=0; i<nrow; i++ ) zTensorRowBufNC( w, i )[pos] = zRandF( -r, r );
    return;
  }
  for( inner=1, a=axis+1; a<w->rank-1; a++ ) inner *= w->shape[a];
  for( i=0; i<nrow; i++ ){
    if( ( i / inner ) % w->shape[axis] != pos ) continue;
    for( p=zTensorRowBufNC( w, i ), j=0; j<len; j++ ) p[j] = zRandF( -r, r );
  }
}

/* mark the ganglia whose neurons are coupled with those of a ganglion through shared synapses. */
static void _nzNetMarkCoupledGanglia(nzNet *net, nzGanglion *g)
{
  nzNerve *nerve;
  int i;
  bool changed;

  for( i=0; i<net->ganglion_num; i++ ) net->ganglion[i]->_mark = 0;
  g->_mark = 1;
  do{
    for( i=0; i<net->synapse_num; i++ ) net->synapse[i]->_mark = 0;
    for( i=0; i<net->nerve_num; i++ ){
      nerve = net->nerve[i];
      if( nerve->dst->_mark ) nerve->syn->_mark |= 1 << _nzNerveAxis(nerve,true);
      if( nerve->src->_mark ) nerve->syn->_mark |= 1 << _nzNerveAxis(nerve,false);
    }
    for( changed=false, i=0; i<net->nerve_num; i++ ){
      nerve = net->nerve[i];
      if( !nerve->dst->_mark && ( nerve->syn->_mark & ( 1 << _nzNerveAxis(nerve,true) ) ) ){
        nerve->dst->_mark = 1;
        changed = true;
      }
      if( !nerve->src->_mark && ( nerve->syn->_mark & ( 1 << _nzNerveAxis(nerve,false) ) ) ){
        nerve->src->_mark = 1;
        changed = true;
      }
    }
  } while( changed );
}

/* check if no marked ganglion is the constant ganglion. */
static bool _nzNetCoupledGangliaAreValid(const nzNet *net)
{
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->_mark && net->ganglion[i]->type == NZ_GANGLION_CONST ){
      ZRUNERROR( NZ_ERR_RESERVED_NAME, zName(net->ganglion[i]) );
      return false;
    }
  return true;
}

/* insert a neuron to the tensors of a ganglion, and return its ID. */
static int _nzGanglionInsertTensors(nzGanglion *g, int pos)
{
  int i, k, n;
  double x0[NZ_DYN_STATE_MAX];

  n = nzGanglionNeuronNum( g );
  zTensorInsert( g->z, 0, pos, 1, 0 );
  zTensorInsert( g->y, 0, pos, 1, 0 );
  zTensorInsert( g->_gz, 0, pos, 1, 0 );
  zTensorInsert( g->_dy, 0, pos, 1, 0 );
  if( g->target ) zTensorInsert( g->target, 0, pos, 1, 0 );
  if( g->loss_weight ) zTensorInsert( g->loss_weight, 0, pos, 1, 1 );
  if( g->x ){
    zTensorInsert( g->x, 1, pos, 1, 0 );
    nzDynInit( &g->dyn, x0 );
    for( k=0; k<nzDynStateNum( &g->dyn ); k++ )
      for( i=0; i<g->_sp_num; i++ )
        g->x->buf[k*g->x->stride[0]+pos*_nzGanglionNS(g)+g->_sp_off[i]] = x0[k];
    zTensorInsert( g->_gx, 1, pos, 1, 0 );
    zTensorInsert( g->_gxn, 1, pos, 1, 0 );
    zTensorRingInsert( &g->_xh, 1, pos, 1, 0 );
  }
  zTensorRingInsert( &g->_yh, 0, pos, 1, 0 );
  zTensorRingInsert( &g->_zh, 0, pos, 1, 0 );
  zTensorRingInsert( &g->_gyh, 0, pos, 1, 0 );
  if( g->_mask ){
    zTensorInsert( g->_mask, 0, pos, 1, 1 );
    zTensorInsert( g->_y0, 0, pos, 1, 0 );
    zTensorRingInsert( &g->_mh, 0, pos, 1, 1 );
  }
  if( g->_funcgrad ) zTensorInsert( g->_funcgrad, 0, pos, 1, 0 );
  memmove( zIndexBufNC(g->id)+pos+1, zIndexBufNC(g->id)+pos, sizeof(int)*(n-pos) );
  memmove( zIndexBufNC(g->disabled)+pos+1, zIndexBufNC(g->disabled)+pos, sizeof(int)*(n-pos) );
  zIndexIncSize( g->id );
  zIndexIncSize( g->disabled );
  zIndexSetElemNC( g->id, pos, g->id_next );
  zIndexSetElemNC( g->disabled, pos, 0 );
  return g->id_next++;
}

/* insert a neuron to a ganglion and the ganglia coupled with it through shared synapses. */
int nzNetGanglionInsertNeuron(nzNet *net, nzGanglion *g, int pos)
{
  nzNerve *nerve;
  nzGanglion *h;
  zTensor t;
  int i, k, off, shift, d, a, id = -1;

  if( g->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_RESERVED_NAME, zName(g) );
    return -1;
  }
  if( pos < 0 || pos > nzGanglionNeuronNum( g ) ){
    ZRUNERROR( NZ_ERR_NEURON_NOT_FOUND, pos, zName(g) );
    return -1;
  }
  _nzNetMarkCoupledGanglia( net, g );
  if( !_nzNetCoupledGangliaAreValid( net ) ) return -1;
  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->_mark && !_nzGanglionPrepareInsert( net, net->ganglion[i] ) ) return -1;
  /* RLS learners that take the ganglia as sources (before the sizes of the ganglia change) */
  for( i=0; i<net->ganglion_num; i++ ){
    if( !( h = net->ganglion[i] )->rls ) continue;
    for( shift=0, k=0; k<h->_in_num; k++ ){
      nerve = h->_in[k];
      if( !nerve->src->_mark || ( off = _nzRLSOffset( h, nerve ) ) < 0 ) continue;
      d = off + shift + pos;
      zTensorInsert( h->rls->P, 0, d, 1, 0 );
      zTensorInsert( h->rls->P, 1, d, 1, 0 );
      zTensorElem2NC( h->rls->P, d, d ) = 1.0 / h->rls->delta;
      zTensorInsert( h->rls->_phi, 0, d, 1, 0 );
      zTensorInsert( h->rls->_pphi, 0, d, 1, 0 );
      shift++;
    }
  }
  /* synapses; a shared synapse is extended only once along each axis (bits 0 and 1 of the mark), and the
   * weights along an axis that is also a source axis of the ganglia (bits 2 and 3) are kept zero */
  for( i=0; i<net->synapse_num; i++ ) net->synapse[i]->_mark = 0;
  for( i=0; i<net->nerve_num; i++ )
    if( net->nerve[i]->src->_mark ) net->nerve[i]->syn->_mark |= 4 << _nzNerveAxis(net->nerve[i],false);
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst->_mark && !( nerve->syn->_mark & ( 1 << ( a = _nzNerveAxis(nerve,true) ) ) ) ){
      _nzSynapseForEachTensor( nerve->syn, t, zTensorInsert( t, a, pos, 1, 0 ) );
      if( !( nerve->syn->_mark & ( 4 << a ) ) ) _nzNerveInitRow( nerve, pos );
      nerve->syn->_mark |= 1 << a;
    }
  }
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->src->_mark && !( nerve->syn->_mark & ( 1 << ( a = _nzNerveAxis(nerve,false) ) ) ) ){
      _nzSynapseForEachTensor( nerve->syn, t, zTensorInsert( t, a, pos, 1, 0 ) );
      nerve->syn->_mark |= 1 << a;
    }
  }
  /* tensors of the ganglia */
  for( i=0; i<net->ganglion_num; i++ ){
    if( !( h = net->ganglion[i] )->_mark ) continue;
    k = _nzGanglionInsertTensors( h, pos );
    if( h == g ) id = k;
  }
  if( !nzNetCheck( net ) ) return -1;
  return id;
}

/* add a neuron to the end of a ganglion. */
int nzNetGanglionAddNeuron(nzNet *net, nzGanglion *g)
{
  return nzNetGanglionInsertNeuron( net, g, nzGanglionNeuronNum(g) );
}

/* shrink the inverse correlation matrix of an RLS learner by the Schur complement at an index. */
static void _nzRLSDeleteIndex(nzRLS *rls, int d)
{
  int n, a, b, ps;
  double *P, pdd;

  n = zTensorShape( rls->P, 0 );
  ps = rls->P->stride[0];
  P = rls->P->buf;
  if( ( pdd = P[d*ps+d] ) != 0 )
    for( a=0; a<n; a++ )
      for( b=0; b<n; b++ )
        if( a != d && b != d ) P[a*ps+b] -= P[a*ps+d] * P[d*ps+b] / pdd;
  zTensorDelete( rls->P, 0, d, 1 );
  zTensorDelete( rls->P, 1, d, 1 );
  zTensorDelete( rls->_phi, 0, d, 1 );
  zTensorDelete( rls->_pphi, 0, d, 1 );
}

/* delete a neuron from the tensors of a ganglion. */
static void _nzGanglionDeleteTensors(nzGanglion *g, int pos)
{
  int n;

  n = nzGanglionNeuronNum( g );
  zTensorDelete( g->z, 0, pos, 1 );
  zTensorDelete( g->y, 0, pos, 1 );
  zTensorDelete( g->_gz, 0, pos, 1 );
  zTensorDelete( g->_dy, 0, pos, 1 );
  if( g->target ) zTensorDelete( g->target, 0, pos, 1 );
  if( g->loss_weight ) zTensorDelete( g->loss_weight, 0, pos, 1 );
  if( g->x ){
    zTensorDelete( g->x, 1, pos, 1 );
    zTensorDelete( g->_gx, 1, pos, 1 );
    zTensorDelete( g->_gxn, 1, pos, 1 );
    zTensorRingDelete( &g->_xh, 1, pos, 1 );
  }
  zTensorRingDelete( &g->_yh, 0, pos, 1 );
  zTensorRingDelete( &g->_zh, 0, pos, 1 );
  zTensorRingDelete( &g->_gyh, 0, pos, 1 );
  if( g->_mask ){
    zTensorDelete( g->_mask, 0, pos, 1 );
    zTensorDelete( g->_y0, 0, pos, 1 );
    zTensorRingDelete( &g->_mh, 0, pos, 1 );
  }
  if( g->_funcgrad ) zTensorDelete( g->_funcgrad, 0, pos, 1 );
  memmove( zIndexBufNC(g->id)+pos, zIndexBufNC(g->id)+pos+1, sizeof(int)*(n-pos-1) );
  memmove( zIndexBufNC(g->disabled)+pos, zIndexBufNC(g->disabled)+pos+1, sizeof(int)*(n-pos-1) );
  zIndexDecSize( g->id );
  zIndexDecSize( g->disabled );
}

/* delete a neuron from a ganglion and the ganglia coupled with it through shared synapses. */
bool nzNetGanglionDeleteNeuron(nzNet *net, nzGanglion *g, int id)
{
  nzNerve *nerve;
  nzGanglion *h;
  zTensor t;
  int i, k, pos, off, shift, a;

  if( g->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_RESERVED_NAME, zName(g) );
    return false;
  }
  if( ( pos = nzGanglionNeuronPos( g, id ) ) < 0 ){
    ZRUNERROR( NZ_ERR_NEURON_NOT_FOUND, id, zName(g) );
    return false;
  }
  _nzNetMarkCoupledGanglia( net, g );
  if( !_nzNetCoupledGangliaAreValid( net ) ) return false;
  for( i=0; i<net->ganglion_num; i++ ){
    if( !( h = net->ganglion[i] )->rls ) continue;
    for( shift=0, k=0; k<h->_in_num; k++ ){
      nerve = h->_in[k];
      if( !nerve->src->_mark || ( off = _nzRLSOffset( h, nerve ) ) < 0 ) continue;
      _nzRLSDeleteIndex( h->rls, off - shift + pos );
      shift++;
    }
  }
  /* a shared synapse is shrunk only once along each axis */
  for( i=0; i<net->synapse_num; i++ ) net->synapse[i]->_mark = 0;
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst->_mark && !( nerve->syn->_mark & ( 1 << ( a = _nzNerveAxis(nerve,true) ) ) ) ){
      _nzSynapseForEachTensor( nerve->syn, t, zTensorDelete( t, a, pos, 1 ) );
      nerve->syn->_mark |= 1 << a;
    }
    if( nerve->src->_mark && !( nerve->syn->_mark & ( 1 << ( a = _nzNerveAxis(nerve,false) ) ) ) ){
      _nzSynapseForEachTensor( nerve->syn, t, zTensorDelete( t, a, pos, 1 ) );
      nerve->syn->_mark |= 1 << a;
    }
  }
  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->_mark ) _nzGanglionDeleteTensors( net->ganglion[i], pos );
  return nzNetCheck( net );
}

/* copy a slice of a tensor along an axis to another slice, or divide the elements of the slice to the two
 * slices by random ratios. */
static void _nzTensorSliceDivide(zTensor t, int axis, int from, int to, bool divide)
{
  int i, j, r, off, num;
  double *p, ratio;

  if( !t ) return;
  for( num=1, i=0; i<t->rank; i++ )
    if( i != axis ) num *= t->shape[i];
  for( j=0; j<num; j++ ){
    for( off=0, r=j, i=t->rank-1; i>=0; i-- ){
      if( i == axis ) continue;
      off += ( r % t->shape[i] ) * t->stride[i];
      r /= t->shape[i];
    }
    p = t->buf + off;
    if( divide ){
      ratio = zRandF( NZ_DIVIDE_RATIO_DEV_MIN, NZ_DIVIDE_RATIO_DEV_MAX );
      ratio = zRandI( 0, 1 ) ? 0.5 + ratio : 0.5 - ratio;
      p[to*t->stride[axis]] = ( 1 - ratio ) * p[from*t->stride[axis]];
      p[from*t->stride[axis]] *= ratio;
    } else
      p[to*t->stride[axis]] = p[from*t->stride[axis]];
  }
}

/* copy a slice of the tensors of a ring buffer along an axis to another slice. */
static void _nzTensorRingSliceCopy(zTensorRing *ring, int axis, int from, int to)
{
  if( ring->data ) _nzTensorSliceDivide( ring->data, axis+1, from, to, false );
}

/* copy the states of a neuron of a ganglion to another neuron. */
static void _nzGanglionCopyNeuron(nzGanglion *g, int from, int to)
{
  _nzTensorSliceDivide( g->z, 0, from, to, false );
  _nzTensorSliceDivide( g->y, 0, from, to, false );
  if( g->x ){
    _nzTensorSliceDivide( g->x, 1, from, to, false );
    _nzTensorRingSliceCopy( &g->_xh, 1, from, to );
  }
  _nzTensorRingSliceCopy( &g->_yh, 0, from, to );
  _nzTensorRingSliceCopy( &g->_zh, 0, from, to );
  if( g->_mask ){
    _nzTensorSliceDivide( g->_mask, 0, from, to, false );
    _nzTensorSliceDivide( g->_y0, 0, from, to, false );
    _nzTensorRingSliceCopy( &g->_mh, 0, from, to );
  }
  if( g->_funcgrad ) zTensorElem1NC( g->_funcgrad, to ) = zTensorElem1NC( g->_funcgrad, from );
  zIndexSetElemNC( g->disabled, to, zIndexElemNC( g->disabled, from ) );
}

/* divide a neuron of a ganglion and those of the ganglia coupled with it through shared synapses. */
int nzNetGanglionDivideNeuron(nzNet *net, nzGanglion *g, int id)
{
  nzNerve *nerve;
  nzGanglion *h;
  int i, pos, a, newid;

  if( ( pos = nzGanglionNeuronPos( g, id ) ) < 0 ){
    ZRUNERROR( NZ_ERR_NEURON_NOT_FOUND, id, zName(g) );
    return -1;
  }
  if( nzGanglionNeuronIsDisabled( g, pos ) ){
    ZRUNERROR( NZ_ERR_DIVIDE_DISABLED, id, zName(g) );
    return -1;
  }
  _nzNetMarkCoupledGanglia( net, g );
  for( i=0; i<net->ganglion_num; i++ ){
    h = net->ganglion[i];
    if( h->_mark && ( nzGanglionIsSource( h ) || nzGanglionHasLoss( h ) ) ){
      ZRUNERROR( NZ_ERR_DIVIDE_GANGLION, zName(h) );
      return -1;
    }
  }
  /* an axis of a synapse cannot be both incoming (bits 0 and 1) and outgoing (bits 2 and 3) */
  for( i=0; i<net->synapse_num; i++ ) net->synapse[i]->_mark = 0;
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst->_mark ) nerve->syn->_mark |= 1 << _nzNerveAxis(nerve,true);
    if( nerve->src->_mark ) nerve->syn->_mark |= 4 << _nzNerveAxis(nerve,false);
  }
  for( i=0; i<net->synapse_num; i++ )
    if( ( net->synapse[i]->_mark & ( net->synapse[i]->_mark >> 2 ) ) != 0 ){
      ZRUNERROR( NZ_ERR_DIVIDE_TIED, zName(net->synapse[i]) );
      return -1;
    }
  if( ( newid = nzNetGanglionInsertNeuron( net, g, pos+1 ) ) < 0 ) return -1;
  /* the outgoing weights are divided before the incoming weights are copied, so that the weights of a
   * recurrent nerve are consistent; the states of the optimizer of the new neuron are kept zero */
  for( i=0; i<net->synapse_num; i++ ) net->synapse[i]->_mark = 0;
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->src->_mark && !( nerve->syn->_mark & ( 4 << ( a = _nzNerveAxis(nerve,false) ) ) ) ){
      _nzTensorSliceDivide( nerve->syn->w, a, pos, pos+1, true );
      nerve->syn->_mark |= 4 << a;
    }
  }
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->dst->_mark && !( nerve->syn->_mark & ( 1 << ( a = _nzNerveAxis(nerve,true) ) ) ) ){
      _nzTensorSliceDivide( nerve->syn->w, a, pos, pos+1, false );
      nerve->syn->_mark |= 1 << a;
    }
  }
  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->_mark ) _nzGanglionCopyNeuron( net->ganglion[i], pos, pos+1 );
  return newid;
}

/* the sum of squares of a slice of a tensor along an axis. */
static double _nzTensorSliceSqrNorm(const zTensorStruct *t, int axis, int pos)
{
  int i, j, r, off, num;
  double v, s = 0;

  for( num=1, i=0; i<t->rank; i++ )
    if( i != axis ) num *= t->shape[i];
  for( j=0; j<num; j++ ){
    for( off=pos*t->stride[axis], r=j, i=t->rank-1; i>=0; i-- ){
      if( i == axis ) continue;
      off += ( r % t->shape[i] ) * t->stride[i];
      r /= t->shape[i];
    }
    v = t->buf[off];
    s += v * v;
  }
  return s;
}

/* choose a neuron to be divided. */
int nzNetGanglionChooseMother(const nzNet *net, const nzGanglion *g)
{
  nzNerve *nerve;
  int i, j, a, jmax = -1;
  double s, score, score_max = -1;

  if( !g->_funcgrad || g->_funcgrad_count == 0 ){
    ZRUNERROR( NZ_ERR_FUNCGRAD_NONE, zName(g) );
    return -1;
  }
  for( j=0; j<nzGanglionNeuronNum(g); j++ ){
    if( nzGanglionNeuronIsDisabled( g, j ) ) continue;
    /* a shared synapse is counted only once along each axis */
    for( i=0; i<net->synapse_num; i++ ) net->synapse[i]->_mark = 0;
    for( s=0, i=0; i<net->nerve_num; i++ ){
      nerve = net->nerve[i];
      if( nerve->src != g || ( nerve->syn->_mark & ( 1 << ( a = _nzNerveAxis(nerve,false) ) ) ) ) continue;
      s += _nzTensorSliceSqrNorm( nerve->syn->w, a, j );
      nerve->syn->_mark |= 1 << a;
    }
    score = sqrt( s ) * zTensorElem1NC( g->_funcgrad, j );
    if( score > score_max ){
      score_max = score;
      jmax = j;
    }
  }
  if( jmax < 0 ){
    ZRUNERROR( NZ_ERR_NO_MOTHER, zName(g) );
    return -1;
  }
  return nzGanglionNeuronID( g, jmax );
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

/* ********************************************************** */
/* consistency check
 * ********************************************************** */

/* check if a ring buffer has tensors of the shape of a tensor. */
static bool _nzRingShapeIs(const zTensorRing *ring, const zTensorStruct *t)
{
  int i;

  if( !ring->data || ring->data->rank != t->rank + 1 ) return false;
  for( i=0; i<t->rank; i++ )
    if( ring->data->shape[i+1] != t->shape[i] || ring->data->stride[i+1] != t->stride[i] ) return false;
  return true;
}

/* check the consistency of a ganglion. */
static bool _nzGanglionCheck(const nzGanglion *g)
{
  int i;

  if( !zTensorShapeIsEqual( g->z, g->y ) || !zTensorShapeIsEqual( g->z, g->_gz ) || !zTensorShapeIsEqual( g->z, g->_dy ) ||
      ( g->target && !zTensorShapeIsEqual( g->z, g->target ) ) ||
      ( g->loss_weight && !zTensorShapeIsEqual( g->z, g->loss_weight ) ) ||
      zIndexSizeNC(g->id) != nzGanglionNeuronNum(g) || zIndexSizeNC(g->disabled) != nzGanglionNeuronNum(g) ||
      ( g->_funcgrad && ( g->_funcgrad->rank != 1 || zTensorShape(g->_funcgrad,0) != nzGanglionNeuronNum(g) ) ) ) goto FAILURE;
  for( i=0; i<g->z->rank; i++ )
    if( g->z->stride[i] != g->y->stride[i] ) goto FAILURE;
  if( !_nzRingShapeIs( &g->_yh, g->y ) || !_nzRingShapeIs( &g->_zh, g->z ) || !_nzRingShapeIs( &g->_gyh, g->y ) ) goto FAILURE;
  if( g->dropout > 0 ){
    if( !g->_mask || !g->_y0 || !zTensorShapeIsEqual( g->z, g->_mask ) || !zTensorShapeIsEqual( g->z, g->_y0 ) ||
        !_nzRingShapeIs( &g->_mh, g->y ) ) goto FAILURE;
    for( i=0; i<g->z->rank; i++ )
      if( g->z->stride[i] != g->_mask->stride[i] || g->z->stride[i] != g->_y0->stride[i] ) goto FAILURE;
  }
  if( nzGanglionHasDyn( g ) ){
    if( !g->x || g->x->rank != g->z->rank + 1 || zTensorShape(g->x,0) != nzDynStateNum( &g->dyn ) ) goto FAILURE;
    for( i=0; i<g->z->rank; i++ )
      if( zTensorShape(g->x,i+1) != g->z->shape[i] || zTensorStride(g->x,i+1) != g->z->stride[i] ) goto FAILURE;
    if( !zTensorShapeIsEqual( g->x, g->_gx ) || !zTensorShapeIsEqual( g->x, g->_gxn ) || !_nzRingShapeIs( &g->_xh, g->x ) ) goto FAILURE;
  }
  if( g->rls && ( !g->rls->P || zTensorShape(g->rls->P,0) != _nzRLSDim( g, NULL ) ||
      zTensorShape(g->rls->P,1) != zTensorShape(g->rls->P,0) ) ) goto FAILURE;
  return true;
 FAILURE:
  ZRUNERROR( NZ_ERR_SHAPE_MISMATCH, zName(g), "its workspace" );
  return false;
}

/* check if the weights of a nerve have the expected shape. */
static bool _nzNerveCheckWeight(const nzNerve *nerve)
{
  const zTensorStruct *w, *sz, *dz;
  int i, nsp, len;

  w = nerve->syn->w;
  sz = nerve->src->z;
  dz = nerve->dst->z;
  nsp = sz->rank - 1;
  if( nerve->type == NZ_NERVE_CONV ){
    if( w->rank != nsp + 2 || dz->rank != sz->rank ) return false;
    for( i=0; i<nsp; i++ ){
      len = sz->shape[i+1] + 2*nerve->pad[i] - w->shape[i+2];
      if( len < 0 || dz->shape[i+1] != len / nerve->stride[i] + 1 ) return false;
    }
  } else
  if( dz->rank == 1 && sz->rank > 1 ){
    if( w->rank != nsp + 2 ) return false;
    for( i=0; i<nsp; i++ )
      if( w->shape[i+2] != sz->shape[i+1] ) return false;
  } else
  if( sz->rank == 1 ){ /* broadcast */
    if( w->rank != 2 ) return false;
  } else{
    if( w->rank != 2 || dz->rank != sz->rank ) return false;
    for( i=1; i<sz->rank; i++ )
      if( sz->shape[i] != dz->shape[i] ) return false;
  }
  return w->shape[_nzNerveAxis(nerve,true)] == dz->shape[0] && w->shape[_nzNerveAxis(nerve,false)] == sz->shape[0];
}

/* check the consistency of a network. */
/* (it does not allocate memory, so that it can be called in a control loop.) */
bool nzNetCheck(const nzNet *net)
{
  nzSynapse *syn;
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( !_nzGanglionCheck( net->ganglion[i] ) ) return false;
  for( i=0; i<net->nerve_num; i++ ){
    syn = net->nerve[i]->syn;
    if( !_nzNerveCheckWeight( net->nerve[i] ) || !zTensorShapeIsEqual( syn->w, syn->g ) ||
        ( syn->m && !zTensorShapeIsEqual( syn->w, syn->m ) ) || ( syn->v && !zTensorShapeIsEqual( syn->w, syn->v ) ) ){
      ZRUNERROR( NZ_ERR_SYNAPSE_SHAPE, zName(syn) );
      return false;
    }
  }
  return true;
}
