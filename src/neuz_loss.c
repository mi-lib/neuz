/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_loss - loss functions.
 */

#include <neuz/neuz_loss.h>

/* squared error */
static double _nzLossSquaredF(double y, double t, double w, const double *prm){ return 0.5 * w * ( y - t ) * ( y - t ); }
static double _nzLossSquaredGrad(double y, double t, double w, const double *prm){ return w * ( y - t ); }

const nzLossCom nz_loss_squared = {
  "squared", 0, { NULL, NULL }, { 0, 0 }, _nzLossSquaredF, _nzLossSquaredGrad,
};

/* Huber loss */
static double _nzLossHuberF(double y, double t, double w, const double *prm){
  double e;
  return ( e = fabs( y - t ) ) <= prm[0] ? 0.5 * w * e * e : w * prm[0] * ( e - 0.5 * prm[0] );
}
static double _nzLossHuberGrad(double y, double t, double w, const double *prm){
  double e;
  e = y - t;
  return w * ( e > prm[0] ? prm[0] : ( e < -prm[0] ? -prm[0] : e ) );
}

const nzLossCom nz_loss_huber = {
  "huber", 1, { "delta", NULL }, { 1.0, 0 }, _nzLossHuberF, _nzLossHuberGrad,
};

/* cross entropy */
static double _nzLossCrossEntropyF(double y, double t, double w, const double *prm){
  return t == 0 ? 0 : -w * t * log( y > prm[0] ? y : prm[0] );
}
static double _nzLossCrossEntropyGrad(double y, double t, double w, const double *prm){
  return t == 0 ? 0 : -w * t / ( y > prm[0] ? y : prm[0] );
}

const nzLossCom nz_loss_crossentropy = {
  "crossentropy", 1, { "min", NULL }, { 1.0e-12, 0 }, _nzLossCrossEntropyF, _nzLossCrossEntropyGrad,
};

/* linear loss (error signal) */
static double _nzLossLinearF(double y, double t, double w, const double *prm){ return w * t * y; }
static double _nzLossLinearGrad(double y, double t, double w, const double *prm){ return w * t; }

const nzLossCom nz_loss_linear = {
  "linear", 0, { NULL, NULL }, { 0, 0 }, _nzLossLinearF, _nzLossLinearGrad,
};

static const nzLossCom *_nz_loss_list[] = {
  &nz_loss_squared, &nz_loss_huber, &nz_loss_crossentropy, &nz_loss_linear, NULL,
};

/* find a built-in loss function by its name. */
const nzLossCom *nzLossQuery(const char *name)
{
  const nzLossCom **lp;

  for( lp=_nz_loss_list; *lp; lp++ )
    if( strcmp( (*lp)->typestr, name ) == 0 ) return *lp;
  ZRUNERROR( NZ_ERR_UNKNOWN_LOSS, name );
  return NULL;
}

/* set a loss function with parameters. */
nzLoss *nzLossSet(nzLoss *loss, const nzLossCom *com, const double *prm)
{
  int i;

  loss->com = com;
  for( i=0; i<NZ_LOSS_PRM_NUM; i++ )
    loss->prm[i] = !com ? 0 : prm && i < com->prm_num ? prm[i] : com->prm_default[i];
  return loss;
}
