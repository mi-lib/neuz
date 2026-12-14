/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_trainer - setting and state of training.
 */

#include <neuz/neuz_trainer.h>

/* initialize a setting of training with the default values. */
nzTrainer *nzTrainerInit(nzTrainer *trainer)
{
  trainer->bptt_k = trainer->bptt_h = 1;
  trainer->type = NZ_TRAIN_ADAM;
  trainer->rate = 1.0e-3;
  trainer->momentum = 0.9;
  trainer->beta1 = 0.9;
  trainer->beta2 = 0.999;
  trainer->eps = 1.0e-8;
  trainer->decay = 0;
  trainer->clip = 0;
  trainer->sched = NZ_TRAIN_SCHED_CONST;
  trainer->sched_prm[0] = trainer->sched_prm[1] = 0;
  trainer->dropout = true;
  trainer->dropout_period = 1;
  trainer->step = 0;
  trainer->ls_loss = trainer->ls_rate = 0;
  trainer->ls_shrink = 0;
  return trainer;
}

static const char *_nz_train_type_str[] = { "sgd", "momentum", "adam", "armijo", NULL };
static const char *_nz_train_sched_str[] = { "const", "inv", "step", "exp", NULL };

/* find an index of a name in a list. */
static int _nzTrainerQuery(const char *list[], const char *name)
{
  int i;

  for( i=0; list[i]; i++ )
    if( strcmp( list[i], name ) == 0 ) return i;
  return -1;
}

int nzTrainerTypeQuery(const char *name){ return _nzTrainerQuery( _nz_train_type_str, name ); }
int nzTrainerSchedQuery(const char *name){ return _nzTrainerQuery( _nz_train_sched_str, name ); }
const char *nzTrainerTypeStr(int type){ return type >= NZ_TRAIN_SGD && type <= NZ_TRAIN_ARMIJO ? _nz_train_type_str[type] : "unknown"; }
const char *nzTrainerSchedStr(int sched){ return sched >= NZ_TRAIN_SCHED_CONST && sched <= NZ_TRAIN_SCHED_EXP ? _nz_train_sched_str[sched] : "unknown"; }

/* number of state tensors required by an optimizer. */
int nzTrainerStateNum(const nzTrainer *trainer)
{
  switch( trainer->type ){
  case NZ_TRAIN_MOMENTUM:
  case NZ_TRAIN_ARMIJO:   return 1;
  case NZ_TRAIN_ADAM:     return 2;
  default: ;
  }
  return 0;
}

/* current learning rate. */
double nzTrainerRate(const nzTrainer *trainer)
{
  int k;

  k = trainer->step > 0 ? trainer->step - 1 : 0;
  switch( trainer->sched ){
  case NZ_TRAIN_SCHED_INV:  return trainer->rate / ( 1 + trainer->sched_prm[0] * k );
  case NZ_TRAIN_SCHED_STEP: return trainer->sched_prm[1] > 0 ? trainer->rate * pow( trainer->sched_prm[0], floor( k / trainer->sched_prm[1] ) ) : trainer->rate;
  case NZ_TRAIN_SCHED_EXP:  return trainer->rate * exp( -trainer->sched_prm[0] * k );
  default: ;
  }
  return trainer->rate;
}

/* update weights by an optimizer. */
void nzTrainerUpdate(const nzTrainer *trainer, zTensor w, const zTensorStruct *g, double gscale, double rscale, zTensor m, zTensor v)
{
  int i, n, j, len;
  double r, gj, c1 = 1, c2 = 1, *pw, *pg, *pm = NULL, *pv = NULL;

  if( ( r = nzTrainerRate( trainer ) * rscale ) == 0 ) return;
  if( trainer->type == NZ_TRAIN_ADAM ){
    c1 = 1 - pow( trainer->beta1, trainer->step );
    c2 = 1 - pow( trainer->beta2, trainer->step );
  }
  len = zTensorRowLen( w );
  for( i=0, n=zTensorRowNum(w); i<n; i++ ){
    pw = zTensorRowBufNC( w, i );
    pg = zTensorRowBufNC( g, i );
    if( m ) pm = zTensorRowBufNC( m, i );
    if( v ) pv = zTensorRowBufNC( v, i );
    for( j=0; j<len; j++ ){
      gj = gscale * pg[j];
      if( trainer->decay > 0 ) pw[j] -= r * trainer->decay * pw[j];
      switch( trainer->type ){
      case NZ_TRAIN_MOMENTUM:
        pm[j] = trainer->momentum * pm[j] + gj;
        pw[j] -= r * pm[j];
        break;
      case NZ_TRAIN_ADAM:
        pm[j] = trainer->beta1 * pm[j] + ( 1 - trainer->beta1 ) * gj;
        pv[j] = trainer->beta2 * pv[j] + ( 1 - trainer->beta2 ) * gj * gj;
        pw[j] -= r * ( pm[j] / c1 ) / ( sqrt( pv[j] / c2 ) + trainer->eps );
        break;
      default:
        pw[j] -= r * gj;
      }
    }
  }
}
