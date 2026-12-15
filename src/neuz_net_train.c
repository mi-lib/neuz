/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net_train - learning of networks.
 */

#include "neuz_internal.h"

/* ********************************************************** */
/* loss
 * ********************************************************** */

/* loss of a ganglion at the current time; the gradient is added to gy if it is not the null pointer. */
static double _nzGanglionLoss(const nzGanglion *g, double *gy)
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

/* sum of losses at the current time. */
double nzNetLoss(const nzNet *net)
{
  double l = 0;
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( nzGanglionHasLoss( net->ganglion[i] ) ) l += _nzGanglionLoss( net->ganglion[i], NULL );
  return l;
}

/* ********************************************************** */
/* truncated backpropagation through time
 * ********************************************************** */

/* propagate the adjoint of the inputs of a ganglion at k steps before through its incoming nerves. */
static void _nzGanglionBackwardNerves(nzGanglion *g, int k, int kmax, bool accumulate)
{
  nzNerve *nerve;
  nzSynapse *syn;
  double *gw, *gys;
  int i, d;

  for( i=0; i<g->_in_num; i++ ){
    nerve = g->_in[i];
    syn = nerve->syn;
    d = nerve->delay;
    if( k + d >= zTensorRingLen( &nerve->src->_yh ) ) continue;
    gw = accumulate && _nzSynapseIsTrainable( syn ) && !syn->_rls ? syn->g->buf : NULL;
    gys = k + d < kmax && nerve->src->type != NZ_GANGLION_CONST ? _nzRingSlot( &nerve->src->_gyh, k+d ) : NULL;
    if( !gw && !gys ) continue;
    _nzNerveBackward( nerve, g->_gz->buf, _nzRingSlot( &nerve->src->_yh, k+d ), gw, gys );
  }
}

/* set the adjoint of disabled neurons for zero. */
static void _nzGanglionMaskDisabledAdjoint(nzGanglion *g, double *gz)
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
static void _nzGanglionOutputVJP(nzGanglion *g, int k, const double *z, const double *y, const double *gy, double *gz)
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
static void _nzGanglionStepVJP(nzGanglion *g, int k, double dt, double *work)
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

/* backward pass of truncated BPTT. */
/* At each time in the window from the latest, the adjoints are propagated in the following order:
 * (1) ganglia with dynamics: the adjoint of the inputs is computed from that of the next internal states,
 * (2) ganglia without dynamics in the reverse order of evaluation: the adjoint of the inputs is computed
 *     from that of the outputs, which has been accumulated by all destinations,
 * (3) ganglia with dynamics: the adjoint of the outputs is added to that of the internal states.
 * The adjoint of the inputs is propagated to the sources through nerves at once, and the gradient of
 * the weights is accumulated if requested. */
double _nzNetBackward(nzNet *net, bool accumulate)
{
  nzGanglion *g;
  zTensor tmp;
  double l = 0;
  int i, j, p, k, kmax, ns, off;

  kmax = net->_t < net->trainer.bptt_h ? net->_t : net->trainer.bptt_h;
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->ganglion[i];
    zTensorRingZero( &g->_gyh );
    if( nzGanglionHasDyn( g ) ){
      zTensorZero( g->_gx );
      zTensorZero( g->_gxn );
    }
  }
  if( kmax == 0 ) return nzNetLoss( net );
  for( i=0; i<net->ganglion_num; i++ ){
    g = net->ganglion[i];
    if( nzGanglionHasLoss( g ) ) l += _nzGanglionLoss( g, _nzRingSlot( &g->_gyh, 0 ) );
  }
  for( k=0; k<kmax; k++ ){
    for( i=0; i<net->ganglion_num; i++ ){ /* (1) */
      g = net->_order[i];
      if( !nzGanglionHasDyn( g ) ) continue;
      if( k == 0 )
        zTensorZero( g->_gz );
      else
        _nzGanglionStepVJP( g, k, net->dt, net->_work );
      _nzGanglionMaskDisabledAdjoint( g, g->_gz->buf );
      _nzGanglionBackwardNerves( g, k, kmax, accumulate );
    }
    for( i=net->ganglion_num-1; i>=0; i-- ){ /* (2) */
      g = net->_order[i];
      if( !_nzGanglionIsStatic( g ) ) continue;
      _nzGanglionOutputVJP( g, k, _nzRingSlot( &g->_zh, k ), _nzRingSlot( &g->_yh, k ), _nzRingSlot( &g->_gyh, k ), g->_gz->buf );
      _nzGanglionBackwardNerves( g, k, kmax, accumulate );
    }
    for( i=0; i<net->ganglion_num; i++ ){ /* (3) */
      g = net->_order[i];
      if( !nzGanglionHasDyn( g ) ) continue;
      _nzGanglionOutputVJP( g, k, _nzRingSlot( &g->_xh, k ), _nzRingSlot( &g->_yh, k ), _nzRingSlot( &g->_gyh, k ), g->_gz->buf );
      ns = _nzGanglionNS( g );
      for( j=0; j<nzGanglionNeuronNum(g); j++ ) /* gx_0 += gz */
        for( p=0; p<g->_sp_num; p++ ){
          off = j*ns + g->_sp_off[p];
          g->_gx->buf[off] += g->_gz->buf[off];
        }
      tmp = g->_gxn; g->_gxn = g->_gx; g->_gx = tmp;
      zTensorZero( g->_gx );
    }
  }
  return l;
}

/* accumulate the derivatives of the output function of neurons of a ganglion at the latest inputs of the
 * output function (the internal states before the latest step for a ganglion with dynamics), averaged
 * over the spatial positions. */
static void _nzGanglionAccumFuncGrad(nzGanglion *g)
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

/* compute and accumulate the gradient of the current loss. */
double nzNetAccumGrad(nzNet *net)
{
  double l;
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->_funcgrad ) _nzGanglionAccumFuncGrad( net->ganglion[i] );
  l = _nzNetBackward( net, true );
  net->_grad_count++;
  net->_loss_sum += l;
  return l;
}

/* clear the accumulated gradient. */
void nzNetClearGrad(nzNet *net)
{
  int i;

  for( i=0; i<net->synapse_num; i++ ) zTensorZero( net->synapse[i]->g );
  net->_grad_count = 0;
  net->_loss_sum = 0;
}

/* move weights along the stored direction of the backtracking: w -= a rscale m. */
static void _nzNetArmijoMove(nzNet *net, double a)
{
  nzSynapse *syn;
  int i, n, j, len;
  double r, *pw, *pm;

  for( i=0; i<net->synapse_num; i++ ){
    syn = net->synapse[i];
    if( !_nzSynapseIsTrainable( syn ) || syn->_rls ) continue;
    r = a * syn->rate_scale;
    len = zTensorRowLen( syn->w );
    for( n=0; n<zTensorRowNum(syn->w); n++ ){
      pw = zTensorRowBufNC( syn->w, n );
      pm = zTensorRowBufNC( syn->m, n );
      for( j=0; j<len; j++ ) pw[j] -= r * pm[j];
    }
  }
}

/* the directional derivative -g^T d of the loss along the stored direction d = rscale m (m = g). */
static double _nzNetArmijoDirGrad(const nzNet *net)
{
  nzSynapse *syn;
  double s = 0;
  int i;

  for( i=0; i<net->synapse_num; i++ ){
    syn = net->synapse[i];
    if( _nzSynapseIsTrainable( syn ) && !syn->_rls ) s += syn->rate_scale * zTensorSqrSum( syn->m );
  }
  return s;
}

/* gradient descent with backtracking on Armijo's condition. */
/* The loss of the step on trial is the mean loss of the current batch, which is computed at the weights
 * after the trial step. If Armijo's condition holds, the trial step is accepted and a new step is tried
 * along the current gradient. Otherwise, the step size is shrunk along the stored direction, and the
 * current gradient is discarded. The weights before the trial step are restored by moving back along
 * the direction, so that no copy of the weights is needed. */
static bool _nzNetTrainOnceArmijo(nzNet *net)
{
  nzTrainer *tr = &net->trainer;
  nzSynapse *syn;
  double l, a, s;
  int i;

  l = net->_loss_sum / net->_grad_count;
  if( tr->ls_rate > 0 &&
      l > tr->ls_loss - NZ_TRAIN_ARMIJO_C * tr->ls_rate * _nzNetArmijoDirGrad( net ) ){
    if( tr->ls_shrink < NZ_TRAIN_ARMIJO_SHRINK_MAX ){ /* shrink the step on trial */
      a = tr->ls_rate * NZ_TRAIN_ARMIJO_SHRINK;
      _nzNetArmijoMove( net, a - tr->ls_rate );
      tr->ls_rate = a;
      tr->ls_shrink++;
      nzNetClearGrad( net );
      return true;
    }
    _nzNetArmijoMove( net, -tr->ls_rate ); /* give up the step */
    tr->ls_rate = 0;
    tr->ls_shrink = 0;
    nzNetClearGrad( net );
    return false;
  }
  /* accept the step on trial (if any), and try a new step along the current gradient */
  for( i=0; i<net->synapse_num; i++ ){
    syn = net->synapse[i];
    if( _nzSynapseIsTrainable( syn ) && !syn->_rls ) zTensorMul( syn->g, 1.0 / net->_grad_count, syn->m );
  }
  tr->ls_loss = l;
  tr->ls_shrink = 0;
  tr->ls_rate = 0;
  nzNetClearGrad( net );
  if( ( s = _nzNetArmijoDirGrad( net ) ) == 0 ) return true; /* a stationary point */
  tr->step++;
  if( ( tr->ls_rate = nzTrainerRate( tr ) ) <= 0 ) return true;
  _nzNetArmijoMove( net, tr->ls_rate );
  return true;
}

/* update weights by the optimizer with the accumulated gradient. */
bool nzNetTrainOnce(nzNet *net)
{
  nzSynapse *syn;
  double gscale, norm = 0;
  int i;

  if( net->_grad_count == 0 ) return true;
  if( net->trainer.type == NZ_TRAIN_ARMIJO ) return _nzNetTrainOnceArmijo( net );
  gscale = 1.0 / net->_grad_count;
  if( net->trainer.clip > 0 ){
    for( i=0; i<net->synapse_num; i++ ){
      syn = net->synapse[i];
      if( _nzSynapseIsTrainable( syn ) && !syn->_rls ) norm += zTensorSqrSum( syn->g );
    }
    norm = sqrt( norm ) * gscale;
    if( norm > net->trainer.clip ) gscale *= net->trainer.clip / norm;
  }
  net->trainer.step++;
  for( i=0; i<net->synapse_num; i++ ){
    syn = net->synapse[i];
    if( _nzSynapseIsTrainable( syn ) && !syn->_rls )
      nzTrainerUpdate( &net->trainer, syn->w, syn->g, gscale, syn->rate_scale, syn->m, syn->v );
  }
  nzNetClearGrad( net );
  return true;
}

/* ********************************************************** */
/* recursive least squares
 * ********************************************************** */

/* update an RLS learner. */
static void _nzGanglionTrainRLS(nzGanglion *g)
{
  nzRLS *rls;
  nzNerve *nerve;
  double *phi, *pphi, *pa, den, e, a, w;
  int n, i, j, k, a_, b, off, ns, ps;

  rls = g->rls;
  n = zTensorShape( rls->P, 0 );
  ps = rls->P->stride[0];
  phi = rls->_phi->buf;
  pphi = rls->_pphi->buf;
  /* regressor */
  for( off=0, k=0; k<g->_in_num; k++ ){
    nerve = g->_in[k];
    if( !_nzSynapseIsTrainable( nerve->syn ) ) continue;
    ns = nzGanglionNeuronNum( nerve->src );
    memcpy( phi+off, _nzRingSlot( &nerve->src->_yh, nerve->delay ), sizeof(double)*ns );
    off += ns;
  }
  /* gain k = P phi / ( lambda + phi^T P phi ) and P = ( P - k (P phi)^T ) / lambda */
  for( den=rls->lambda, a_=0; a_<n; a_++ ){
    pa = rls->P->buf + a_*ps;
    for( pphi[a_]=0, b=0; b<n; b++ ) pphi[a_] += pa[b] * phi[b];
    den += phi[a_] * pphi[a_];
  }
  for( a_=0; a_<n; a_++ ){
    pa = rls->P->buf + a_*ps;
    for( b=a_; b<n; b++ ){
      a = ( pa[b] - pphi[a_] * pphi[b] / den ) / rls->lambda;
      pa[b] = rls->P->buf[b*ps+a_] = a; /* symmetrized */
    }
  }
  /* weights: w_i += e_i k, where e_i is the a priori error */
  for( i=0; i<nzGanglionNeuronNum(g); i++ ){
    if( nzGanglionNeuronIsDisabled( g, i ) ) continue;
    w = g->loss_weight ? g->loss_weight->buf[i] : 1;
    e = -nzLossGrad( &g->loss, g->y->buf[i], g->target->buf[i], w ) / den;
    for( off=0, k=0; k<g->_in_num; k++ ){
      nerve = g->_in[k];
      if( !_nzSynapseIsTrainable( nerve->syn ) ) continue;
      ns = nzGanglionNeuronNum( nerve->src );
      pa = nerve->syn->w->buf + i*nerve->syn->w->stride[0];
      for( j=0; j<ns; j++ ) pa[j] += e * pphi[off+j];
      off += ns;
    }
  }
}

/* update weights by RLS learners. */
void nzNetTrainRLS(nzNet *net)
{
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->rls ) _nzGanglionTrainRLS( net->ganglion[i] );
}

/* online learning in a time step. */
double nzNetTrain(nzNet *net)
{
  double l;

  l = nzNetAccumGrad( net );
  nzNetTrainRLS( net );
  if( net->_grad_count >= net->trainer.bptt_k ){
    if( net->trainer.type == NZ_TRAIN_ARMIJO ){
      ZRUNERROR( NZ_ERR_ARMIJO_ONLINE );
      nzNetClearGrad( net );
    } else
      nzNetTrainOnce( net );
  }
  return l;
}

/* ********************************************************** */
/* gradient check
 * ********************************************************** */

/* data of a loss over a sequence as a function of a weight. */
typedef struct{
  nzNet *net;
  int step;
  void (* set)(nzNet*, int, void*);
  void *data;
  double *w; /* weight to be perturbed */
  double w0;
} _nzGradCheckData;

/* the sum of losses over a sequence. */
static double _nzGradCheckLoss(double e, void *data)
{
  _nzGradCheckData *d = (_nzGradCheckData *)data;
  double l = 0;
  int s;

  *d->w = d->w0 + e;
  nzNetRefresh( d->net );
  for( s=0; s<d->step; s++ ){
    d->set( d->net, s, d->data );
    nzNetUpdate( d->net );
    l += nzNetLoss( d->net );
  }
  *d->w = d->w0;
  return l;
}

/* check the gradient computed by backpropagation. */
bool nzNetGradCheck(nzNet *net, int step, void (* set)(nzNet*, int, void*), void *data, double tol, double *maxerr)
{
  _nzGradCheckData d;
  nzSynapse *syn;
  zTensor *grad;
  int i, n, j, len, s, bptt_k, bptt_h;
  double *pw, *pg, nd, err, e, emax = 0;
  bool ret = true, hold;

  bptt_k = net->trainer.bptt_k;
  bptt_h = net->trainer.bptt_h;
  if( !nzNetSetBPTT( net, 1, zMax( step, bptt_h ) ) ) return false;
  if( !( grad = zAlloc( zTensor, net->synapse_num > 0 ? net->synapse_num : 1 ) ) ){
    ZALLOCERROR();
    nzNetSetBPTT( net, bptt_k, bptt_h );
    return false;
  }
  hold = net->_dropout_hold;
  net->_dropout_hold = true; /* the masks of dropout are fixed during the check */
  /* gradient by BPTT */
  nzNetRefresh( net );
  for( s=0; s<step; s++ ){
    set( net, s, data );
    nzNetUpdate( net );
    _nzNetBackward( net, true );
  }
  for( i=0; i<net->synapse_num; i++ )
    if( !( grad[i] = zTensorClone( net->synapse[i]->g ) ) ){
      ret = false;
      goto TERMINATE;
    }
  nzNetClearGrad( net );
  /* numerical derivatives */
  d.net = net; d.step = step; d.set = set; d.data = data;
  for( i=0; i<net->synapse_num; i++ ){
    syn = net->synapse[i];
    if( !_nzSynapseIsTrainable( syn ) || syn->_rls ) continue;
    len = zTensorRowLen( syn->w );
    for( n=0; n<zTensorRowNum(syn->w); n++ ){
      pw = zTensorRowBufNC( syn->w, n );
      pg = zTensorRowBufNC( grad[i], n );
      for( j=0; j<len; j++ ){
        d.w = &pw[j];
        d.w0 = pw[j];
        if( nzDiffHasKink( _nzGradCheckLoss, &d, 0, 1.0e-4 * ( 1 + fabs( pw[j] ) ), 1.0e-4 ) ){
          ZRUNWARN( NZ_WARN_GRADCHECK_KINK, zName(syn) );
          continue;
        }
        nd = nzDiffRidders( _nzGradCheckLoss, &d, 0, 1.0e-4 * ( 1 + fabs( pw[j] ) ), &err );
        e = fabs( nd - pg[j] );
        if( e > tol * ( 1 + fabs( nd ) ) + err ) ret = false;
        if( ( e /= 1 + fabs( nd ) ) > emax ) emax = e;
      }
    }
  }
 TERMINATE:
  for( i=0; i<net->synapse_num; i++ ) zTensorFree( grad[i] );
  zFree( grad );
  net->_dropout_hold = hold;
  nzNetSetBPTT( net, bptt_k, bptt_h );
  nzNetRefresh( net );
  if( maxerr ) *maxerr = emax;
  return ret;
}
