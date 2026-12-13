/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_check - gradient check.
 */

#include "neuz_internal.h"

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
