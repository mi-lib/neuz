/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_update - computation of networks.
 */

#include "neuz_internal.h"

/* ********************************************************** */
/* kernels of nerves
 * ********************************************************** */

/* weight of a dense nerve between ganglia of the same spatial shape. */
#define _nzDenseW(w,transpose,i,j) ( (transpose) ? (w)->buf[(j)*(w)->stride[0]+(i)] : (w)->buf[(i)*(w)->stride[0]+(j)] )

/* position of a source element of a convolution; returns false if it is in the zero padding. */
/* p is the index of the destination position and q is the index of the kernel position, both of which
 * are decomposed into indices of axes by division. */
static bool _nzConvSrc(const nzNerve *nerve, int p, int q, int *soff, int *woff)
{
  const zTensorStruct *sz, *dz, *w;
  int a, nsp, o, k, s;

  sz = nerve->src->z;
  dz = nerve->dst->z;
  w = nerve->syn->w;
  nsp = sz->rank - 1;
  *soff = *woff = 0;
  for( a=nsp-1; a>=0; a-- ){
    o = p % dz->shape[a+1]; p /= dz->shape[a+1];
    k = q % w->shape[a+2];  q /= w->shape[a+2];
    s = o * nerve->stride[a] - nerve->pad[a] + k;
    if( s < 0 || s >= sz->shape[a+1] ) return false;
    *soff += s * sz->stride[a+1];
    *woff += k * w->stride[a+2];
  }
  return true;
}

/* number of kernel positions of a convolution nerve. */
static int _nzConvKernelNum(const nzNerve *nerve)
{
  int a, n = 1;

  for( a=2; a<nerve->syn->w->rank; a++ ) n *= nerve->syn->w->shape[a];
  return n;
}

/* forward computation of a nerve: zdst += W ysrc. */
void _nzNerveForward(const nzNerve *nerve, const double *ysrc, double *zdst)
{
  const nzGanglion *src, *dst;
  const zTensorStruct *w;
  int nd, ns, nss, nsd, i, j, p, q, nk, offd, offs, soff, woff;
  const double *wb, *yb;
  double s;

  src = nerve->src;
  dst = nerve->dst;
  w = nerve->syn->w;
  nd = nzGanglionNeuronNum( dst );
  ns = nzGanglionNeuronNum( src );
  nsd = _nzGanglionNS( dst );
  nss = _nzGanglionNS( src );
  if( nerve->type == NZ_NERVE_CONV ){
    nk = _nzConvKernelNum( nerve );
    for( i=0; i<nd; i++ )
      for( p=0; p<dst->_sp_num; p++ ){
        for( s=0, j=0; j<ns; j++ )
          for( q=0; q<nk; q++ )
            if( _nzConvSrc( nerve, p, q, &soff, &woff ) )
              s += w->buf[i*w->stride[0]+j*w->stride[1]+woff] * ysrc[j*nss+soff];
        zdst[i*nsd+dst->_sp_off[p]] += s;
      }
    return;
  }
  if( nerve->_wsp_off ){ /* from a spatial ganglion to a non-spatial one */
    for( i=0; i<nd; i++ ){
      for( s=0, j=0; j<ns; j++ ){
        wb = w->buf + i*w->stride[0] + j*w->stride[1];
        yb = ysrc + j*nss;
        for( p=0; p<src->_sp_num; p++ ) s += wb[nerve->_wsp_off[p]] * yb[src->_sp_off[p]];
      }
      zdst[i*nsd] += s;
    }
    return;
  }
  if( dst->_sp_num == 1 && !nerve->transpose ){ /* fast path for ganglia without spatial axes */
    for( i=0; i<nd; i++ ){
      wb = w->buf + i*w->stride[0];
      for( s=0, j=0; j<ns; j++ ) s += wb[j] * ysrc[j*nss];
      zdst[i*nsd] += s;
    }
    return;
  }
  for( p=0; p<dst->_sp_num; p++ ){
    offd = dst->_sp_off[p];
    offs = src->_sp_off[p];
    for( i=0; i<nd; i++ ){
      for( s=0, j=0; j<ns; j++ ) s += _nzDenseW( w, nerve->transpose, i, j ) * ysrc[j*nss+offs];
      zdst[i*nsd+offd] += s;
    }
  }
}

/* backward computation of a nerve: gw += gz ysrc^T, gysrc += W^T gz. */
/* gw and gysrc can be the null pointers. */
void _nzNerveBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const nzGanglion *src, *dst;
  const zTensorStruct *w;
  int nd, ns, nss, nsd, i, j, p, q, nk, offd, offs, soff, woff, wi;
  double gzi;

  src = nerve->src;
  dst = nerve->dst;
  w = nerve->syn->w;
  nd = nzGanglionNeuronNum( dst );
  ns = nzGanglionNeuronNum( src );
  nsd = _nzGanglionNS( dst );
  nss = _nzGanglionNS( src );
  if( nerve->type == NZ_NERVE_CONV ){
    nk = _nzConvKernelNum( nerve );
    for( i=0; i<nd; i++ )
      for( p=0; p<dst->_sp_num; p++ ){
        if( ( gzi = gz[i*nsd+dst->_sp_off[p]] ) == 0 ) continue;
        for( j=0; j<ns; j++ )
          for( q=0; q<nk; q++ )
            if( _nzConvSrc( nerve, p, q, &soff, &woff ) ){
              wi = i*w->stride[0] + j*w->stride[1] + woff;
              if( gw ) gw[wi] += gzi * ysrc[j*nss+soff];
              if( gysrc ) gysrc[j*nss+soff] += w->buf[wi] * gzi;
            }
      }
    return;
  }
  if( nerve->_wsp_off ){
    for( i=0; i<nd; i++ ){
      if( ( gzi = gz[i*nsd] ) == 0 ) continue;
      for( j=0; j<ns; j++ )
        for( p=0; p<src->_sp_num; p++ ){
          wi = i*w->stride[0] + j*w->stride[1] + nerve->_wsp_off[p];
          soff = j*nss + src->_sp_off[p];
          if( gw ) gw[wi] += gzi * ysrc[soff];
          if( gysrc ) gysrc[soff] += w->buf[wi] * gzi;
        }
    }
    return;
  }
  for( p=0; p<dst->_sp_num; p++ ){
    offd = dst->_sp_off[p];
    offs = src->_sp_off[p];
    for( i=0; i<nd; i++ ){
      if( ( gzi = gz[i*nsd+offd] ) == 0 ) continue;
      for( j=0; j<ns; j++ ){
        wi = nerve->transpose ? j*w->stride[0] + i : i*w->stride[0] + j;
        if( gw ) gw[wi] += gzi * ysrc[j*nss+offs];
        if( gysrc ) gysrc[j*nss+offs] += w->buf[wi] * gzi;
      }
    }
  }
}

/* ********************************************************** */
/* forward computation
 * ********************************************************** */

/* outputs of a source ganglion of a nerve at the current time in the forward computation. */
#define _nzNerveSrcY(nerve) ( (nerve)->delay == 0 ? (nerve)->src->y->buf : _nzRingSlot( &(nerve)->src->_yh, (nerve)->delay-1 ) )

/* apply the output function of a ganglion to inputs. */
static void _nzGanglionOutput(nzGanglion *g, const double *z, double *y)
{
  int p, ns;

  ns = _nzGanglionNS( g );
  for( p=0; p<g->_sp_num; p++ )
    g->func->f( nzGanglionNeuronNum(g), z+g->_sp_off[p], y+g->_sp_off[p], ns, g->func_prm );
}

/* set the outputs of disabled neurons for zero. */
static void _nzGanglionMaskDisabled(nzGanglion *g, double *y)
{
  int i, p, ns;

  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( nzGanglionNeuronIsDisabled( g, i ) )
      for( p=0; p<g->_sp_num; p++ ) y[i*ns+g->_sp_off[p]] = 0;
}

/* inputs of a ganglion. */
static void _nzGanglionInput(nzGanglion *g)
{
  int i;

  zTensorZero( g->z );
  for( i=0; i<g->_in_num; i++ )
    _nzNerveForward( g->_in[i], _nzNerveSrcY( g->_in[i] ), g->z->buf );
}

/* advance internal states of a ganglion. */
static void _nzGanglionStep(nzGanglion *g, double dt)
{
  double x[NZ_DYN_STATE_MAX];
  int k, i, p, q, ns, off;

  k = g->dyn->state_num;
  ns = _nzGanglionNS( g );
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    for( p=0; p<g->_sp_num; p++ ){
      off = i*ns + g->_sp_off[p];
      for( q=0; q<k; q++ ) x[q] = g->x->buf[q*g->x->stride[0]+off];
      nzDynStep( g->dyn, g->dyn_prm, x, g->z->buf[off], dt, x );
      for( q=0; q<k; q++ ) g->x->buf[q*g->x->stride[0]+off] = x[q];
    }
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
  }
  net->_t = 0;
}

/* advance a network by one time step. */
void nzNetUpdate(nzNet *net)
{
  nzGanglion *g;
  int i;

#ifdef __NEUZ_DEBUG
  nzNetCheck( net );
#endif /* __NEUZ_DEBUG */
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->_order[i];
    if( g->type != NZ_GANGLION_NORMAL ) continue;
    if( g->dyn ){
      _nzGanglionOutput( g, g->x->buf, g->y->buf );
    } else{
      _nzGanglionInput( g );
      _nzGanglionOutput( g, g->z->buf, g->y->buf );
    }
    _nzGanglionMaskDisabled( g, g->y->buf );
  }
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->_order[i];
    if( !g->dyn ) continue;
    _nzGanglionInput( g );
    zTensorRingPush( &g->_xh, g->x );
    _nzGanglionStep( g, net->dt );
  }
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->_order[i];
    zTensorRingPush( &g->_zh, g->z );
    zTensorRingPush( &g->_yh, g->y );
  }
  net->_t++;
}

/* ********************************************************** */
/* Jacobian matrix
 * ********************************************************** */

/* Jacobian matrix of the outputs of a ganglion with respect to the outputs of another. */
zMat nzNetJacobian(nzNet *net, const nzGanglion *in, const nzGanglion *out, zMat jac)
{
  nzGanglion *g;
  nzNerve *nerve;
  int nin, nout, e, i, j, k, p, ns;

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
      zTensorZero( g->_gz );
      for( k=0; k<g->_in_num; k++ ){
        nerve = g->_in[k];
        if( nerve->delay == 0 ) _nzNerveForward( nerve, nerve->src->_dy->buf, g->_gz->buf );
      }
      ns = _nzGanglionNS( g );
      for( p=0; p<g->_sp_num; p++ )
        g->func->jvp( nzGanglionNeuronNum(g), g->z->buf+g->_sp_off[p], g->y->buf+g->_sp_off[p],
          g->_gz->buf+g->_sp_off[p], g->_dy->buf+g->_sp_off[p], ns, g->func_prm );
      _nzGanglionMaskDisabled( g, g->_dy->buf );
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

/* number of multiply-adds of a nerve. */
static double _nzNerveCost(const nzNerve *nerve)
{
  double c;

  c = (double)nzGanglionNeuronNum( nerve->dst ) * nzGanglionNeuronNum( nerve->src );
  if( nerve->type == NZ_NERVE_CONV )
    return c * nerve->dst->_sp_num * _nzConvKernelNum( nerve );
  return c * ( nerve->_wsp_off ? nerve->src->_sp_num : nerve->dst->_sp_num );
}

/* worst-case number of multiply-adds in a time step. */
double nzNetCost(const nzNet *net)
{
  nzGanglion *g;
  double fwd = 0, dyn = 0, rls = 0, n, k;
  int i;

  for( i=0; i<net->nerve_num; i++ ) fwd += _nzNerveCost( net->nerve[i] );
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->ganglion[i];
    fwd += zTensorElemNum( g->z );
    if( g->dyn ){
      k = g->dyn->state_num;
      dyn += zTensorElemNum( g->z ) * nzDynSubstepNum( g->dyn, g->dyn_prm, net->dt ) * k * k;
    }
    if( g->rls ){
      n = zTensorShape( g->rls->P, 0 );
      rls += 3 * n * n + n * nzGanglionNeuronNum( g );
    }
  }
  /* the backward pass costs twice the forward pass (gradients of weights and of sources) for each step
   * in the window, and the dynamics are recomputed in the vector-Jacobian products. */
  return fwd + dyn + net->bptt_h * ( 2 * fwd + 2 * dyn ) + rls;
}
