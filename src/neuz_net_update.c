/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net_update - computation of networks.
 */

#include <neuz/neuz_net_internal.h>

/* ********************************************************** */
/* forward computation
 * ********************************************************** */

/* outputs of a source ganglion of a nerve at the current time in the forward computation. */
#define _nzNerveSrcY(nerve) ( (nerve)->delay == 0 ? (nerve)->src->y->buf : _nzRingSlot( &(nerve)->src->_yh, (nerve)->delay-1 ) )

/* compute the contributions of the nerves except the bias to a ganglion from the outputs of the sources
 * k steps before the current time (k = 0 in the forward computation, which is before the history is
 * updated, and k = 1 after it). */
void _nzGanglionComputeContrib(nzGanglion *g, int k)
{
  nzNerve *nerve;
  int i, j, d;

  zTensorZero( g->_c );
  for( j=0, i=0; i<g->_in_num; i++ ){
    nerve = g->_in[i];
    if( _nzNerveIsBias( nerve ) ) continue;
    _nzNerveSetModAt( nerve, k );
    if( k == 0 )
      _nzNerveForward( nerve, _nzNerveSrcY( nerve ), _nzGanglionContrib( g, j ) );
    else
    if( ( d = nerve->delay + k - 1 ) < zTensorRingLen( &nerve->src->_yh ) )
      _nzNerveForward( nerve, _nzRingSlot( &nerve->src->_yh, d ), _nzGanglionContrib( g, j ) );
    j++;
  }
}

/* inputs of a ganglion as the sum of the contributions of the incoming nerves. */
void _nzGanglionInputSum(nzGanglion *g)
{
  int i;

  zTensorZero( g->z );
  for( i=0; i<g->_in_num; i++ ){
    _nzNerveSetModAt( g->_in[i], 0 );
    _nzNerveForward( g->_in[i], _nzNerveSrcY( g->_in[i] ), g->z->buf );
  }
}

/* inputs of a ganglion as the combination of the contributions of the incoming nerves except the bias,
 * to which the bias is added. */
void _nzGanglionInputCombine(nzGanglion *g)
{
  int i, j, r, off, len;

  _nzGanglionComputeContrib( g, 0 );
  len = zTensorRowLen( g->z );
  for( r=0; r<zTensorRowNum( g->z ); r++ ){
    off = zTensorRowBufNC( g->z, r ) - g->z->buf;
    for( j=0; j<g->_c_num; j++ ) g->_cp[j] = _nzGanglionContrib( g, j ) + off;
    nzCombineF( g->combine, g->_c_num, g->_cp, len, g->z->buf + off );
  }
  for( i=0; i<g->_in_num; i++ )
    if( _nzNerveIsBias( g->_in[i] ) ) _nzNerveForward( g->_in[i], g->_in[i]->src->y->buf, g->z->buf );
}

/* update the mask of dropout of a ganglion. */
static void _nzGanglionUpdateMask(nzNet *net, nzGanglion *g, bool draw)
{
  if( net->_dropout_hold ) return;
  if( !net->trainer.dropout )
    zTensorSetAll( g->_mask, 1 );
  else if( draw )
    _nzGanglionDrawMask( g );
}

/* refresh a network. */
void nzNetRefresh(nzNet *net)
{
  nzGanglion *g;
  int i;

  for( i=0; i<net->ganglion_num; i++ ){
    g = net->ganglion[i];
    zTensorZero( g->z );
    if( g->type == NZ_GANGLION_CONST )
      zTensorSetAll( g->y, 1 );
    else
      zTensorZero( g->y );
    nzGanglionInitState( g );
    zTensorRingZero( &g->_yh );
    zTensorRingZero( &g->_zh );
    if( g->_xh.data ) zTensorRingZero( &g->_xh );
    zTensorRingZero( &g->_gyh );
    if( g->_mh.data ) zTensorRingZero( &g->_mh );
  }
  net->_t = 0;
  net->_dropout_t = 0;
}

/* advance a network by one time step. */
void nzNetUpdate(nzNet *net)
{
  nzGanglion *g;
  int i;
  bool draw = false;

#ifdef __NEUZ_DEBUG
  nzNetCheck( net );
#endif /* __NEUZ_DEBUG */
  if( !net->_dropout_hold ){
    if( !net->trainer.dropout )
      net->_dropout_t = 0;
    else{
      draw = net->_dropout_t == 0;
      if( ++net->_dropout_t >= net->trainer.dropout_period ) net->_dropout_t = 0;
    }
  }
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->_order[i];
    if( g->type != NZ_GANGLION_NORMAL ) continue;
    if( nzGanglionHasDyn( g ) ){
      _nzGanglionOutput( g, g->x->buf, g->y->buf );
    } else{
      g->_input( g );
      _nzGanglionOutput( g, g->z->buf, g->y->buf );
    }
    _nzGanglionMaskDisabled( g, g->y->buf );
    if( g->_mask ){
      _nzGanglionUpdateMask( net, g, draw );
      _nzGanglionApplyMask( g, g->y->buf );
    }
  }
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->_order[i];
    if( !nzGanglionHasDyn( g ) ) continue;
    g->_input( g );
    zTensorRingPush( &g->_xh, g->x );
    _nzGanglionStep( g, net->dt );
  }
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->_order[i];
    zTensorRingPush( &g->_zh, g->z );
    zTensorRingPush( &g->_yh, g->y );
    if( g->_mh.data ) zTensorRingPush( &g->_mh, g->_mask );
  }
  net->_t++;
}

/* ********************************************************** */
/* Jacobian matrix
 * ********************************************************** */

/* tangent of the contribution of a nerve from the tangents of the outputs of the source (only without
 * delay) and of the modulator, evaluated after the history is updated. */
static void _nzNerveJVP(nzNerve *nerve, double *dz)
{
  if( nerve->delay == 0 ){
    _nzNerveSetModAt( nerve, 1 );
    _nzNerveForward( nerve, nerve->src->_dy->buf, dz );
  }
  if( nerve->mod ){
    _nzNerveSetMod( nerve, nerve->mod->_dy->buf, NULL );
    _nzNerveForward( nerve, _nzRingSlot( &nerve->src->_yh, nerve->delay ), dz );
  }
}

#define _nzNerveHasJVP(nerve) ( (nerve)->delay == 0 || (nerve)->mod )

/* tangent of the inputs of a ganglion as the sum of the contributions of the nerves. */
void _nzGanglionJVPInSum(nzGanglion *g)
{
  int k;

  zTensorZero( g->_gz );
  for( k=0; k<g->_in_num; k++ ) _nzNerveJVP( g->_in[k], g->_gz->buf );
}

/* tangent of the inputs of a ganglion with a combination of the contributions of the nerves, where the
 * contributions are recomputed from the history updated at the latest step. */
void _nzGanglionJVPInCombine(nzGanglion *g)
{
  nzNerve *nerve;
  double *dc;
  int i, j, k, r, off, len;

  _nzGanglionComputeContrib( g, 1 );
  zTensorZero( g->_gz );
  dc = _nzGanglionContrib( g, g->_c_num );
  len = zTensorRowLen( g->z );
  for( j=0, i=0; i<g->_in_num; i++ ){
    nerve = g->_in[i];
    if( _nzNerveIsBias( nerve ) ) continue;
    if( _nzNerveHasJVP( nerve ) ){
      memset( dc, 0, sizeof(double) * g->_c->stride[0] );
      _nzNerveJVP( nerve, dc );
      for( r=0; r<zTensorRowNum( g->z ); r++ ){
        off = zTensorRowBufNC( g->z, r ) - g->z->buf;
        for( k=0; k<g->_c_num; k++ ) g->_cp[k] = _nzGanglionContrib( g, k ) + off;
        nzCombineJVP( g->combine, g->_c_num, g->_cp, j, len, dc + off, g->_gz->buf + off );
      }
    }
    j++;
  }
}

/* Jacobian matrix of the outputs of a ganglion with respect to the outputs of another. */
zMat nzNetJacobian(nzNet *net, const nzGanglion *in, const nzGanglion *out, zMat jac)
{
  nzGanglion *g;
  double *y;
  int nin, nout, e, i, j, p, ns;

  nin = zTensorElemNum( in->y );
  nout = zTensorElemNum( out->y );
  if( zMatRowSizeNC(jac) != nout || zMatColSizeNC(jac) != nin ){
    ZRUNERROR( ZM_ERR_MAT_SIZEMISMATCH );
    return NULL;
  }
  for( e=0; e<nin; e++ ){
    for( i=0; i<net->ganglion_num; i++ ) zTensorZero( net->ganglion[i]->_dy );
    ns = _nzGanglionNS( in );
    in->_dy->buf[( e / in->_sp_num )*ns+in->_sp_off[e%in->_sp_num]] = 1;
    for( i=0; i<net->ganglion_num; i++ ){
      g = net->_order[i];
      if( g == in || !_nzGanglionIsStatic( g ) ) continue;
      g->_jvp_in( g );
      y = g->y->buf;
      if( g->_mask ){ /* outputs before dropout */
        _nzGanglionOutput( g, g->z->buf, g->_y0->buf );
        y = g->_y0->buf;
      }
      ns = _nzGanglionNS( g );
      for( p=0; p<g->_sp_num; p++ )
        nzFuncJVP( &g->func, nzGanglionNeuronNum(g), g->z->buf+g->_sp_off[p], y+g->_sp_off[p],
          g->_gz->buf+g->_sp_off[p], g->_dy->buf+g->_sp_off[p], ns );
      _nzGanglionMaskDisabled( g, g->_dy->buf );
      if( g->_mask ) _nzGanglionApplyMask( g, g->_dy->buf );
    }
    ns = _nzGanglionNS( out );
    for( j=0; j<nout; j++ )
      zMatElemNC(jac,j,e) = out->_dy->buf[( j / out->_sp_num )*ns+out->_sp_off[j%out->_sp_num]];
  }
  return jac;
}

/* ********************************************************** */
/* cost
 * ********************************************************** */

/* worst-case number of multiply-adds in a time step. */
double nzNetCost(const nzNet *net)
{
  nzGanglion *g;
  double fwd = 0, dyn = 0, rls = 0, cfwd = 0, cbwd = 0, n, k;
  int i, j;

  for( i=0; i<net->nerve_num; i++ ) fwd += net->nerve[i]->com->cost( net->nerve[i] );
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->ganglion[i];
    fwd += zTensorElemNum( g->z );
    if( g->_c ){ /* a combination other than the sum, whose contributions are recomputed backward */
      cfwd += g->_c_num * zTensorElemNum( g->z );
      cbwd += g->_c_num * g->_c_num * zTensorElemNum( g->z );
      for( j=0; j<g->_in_num; j++ )
        if( !_nzNerveIsBias( g->_in[j] ) ) cbwd += g->_in[j]->com->cost( g->_in[j] );
    }
    if( nzGanglionHasDyn( g ) ){
      k = nzDynStateNum( &g->dyn );
      dyn += zTensorElemNum( g->z ) * nzDynSubstepNum( &g->dyn, net->dt ) * k * k;
    }
    if( g->rls ){
      n = zTensorShape( g->rls->P, 0 );
      rls += 3 * n * n + n * nzGanglionNeuronNum( g );
    }
  }
  /* the backward pass costs twice the forward pass (gradients of weights and of sources) for each step
   * in the window, and the dynamics and the contributions to combinations are recomputed in the
   * vector-Jacobian products. */
  return fwd + cfwd + dyn + net->trainer.bptt_h * ( 2 * fwd + 2 * dyn + cbwd ) + rls;
}
