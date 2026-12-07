/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_opt - gradient-based optimizers.
 */

#include <neuz/neuz_opt.h>

/* initialize an optimizer with the default values. */
nzOpt *nzOptInit(nzOpt *opt)
{
  opt->type = NZ_OPT_ADAM;
  opt->rate = 1.0e-3;
  opt->momentum = 0.9;
  opt->beta1 = 0.9;
  opt->beta2 = 0.999;
  opt->eps = 1.0e-8;
  opt->decay = 0;
  opt->clip = 0;
  opt->sched = NZ_SCHED_CONST;
  opt->sched_prm[0] = opt->sched_prm[1] = 0;
  opt->step = 0;
  return opt;
}

static const char *_nz_opt_type_str[] = { "sgd", "momentum", "adam", NULL };
static const char *_nz_opt_sched_str[] = { "const", "inv", "step", "exp", NULL };

/* find an index of a name in a list. */
static int _nzOptQuery(const char *list[], const char *name)
{
  int i;

  for( i=0; list[i]; i++ )
    if( strcmp( list[i], name ) == 0 ) return i;
  return -1;
}

int nzOptTypeQuery(const char *name){ return _nzOptQuery( _nz_opt_type_str, name ); }
int nzOptSchedQuery(const char *name){ return _nzOptQuery( _nz_opt_sched_str, name ); }
const char *nzOptTypeStr(int type){ return type >= NZ_OPT_SGD && type <= NZ_OPT_ADAM ? _nz_opt_type_str[type] : "unknown"; }
const char *nzOptSchedStr(int sched){ return sched >= NZ_SCHED_CONST && sched <= NZ_SCHED_EXP ? _nz_opt_sched_str[sched] : "unknown"; }

/* number of state tensors required by an optimizer. */
int nzOptStateNum(const nzOpt *opt)
{
  switch( opt->type ){
  case NZ_OPT_MOMENTUM: return 1;
  case NZ_OPT_ADAM:     return 2;
  default: ;
  }
  return 0;
}

/* current learning rate. */
double nzOptRate(const nzOpt *opt)
{
  int k;

  k = opt->step > 0 ? opt->step - 1 : 0;
  switch( opt->sched ){
  case NZ_SCHED_INV:  return opt->rate / ( 1 + opt->sched_prm[0] * k );
  case NZ_SCHED_STEP: return opt->sched_prm[1] > 0 ? opt->rate * pow( opt->sched_prm[0], floor( k / opt->sched_prm[1] ) ) : opt->rate;
  case NZ_SCHED_EXP:  return opt->rate * exp( -opt->sched_prm[0] * k );
  default: ;
  }
  return opt->rate;
}

/* update weights by an optimizer. */
void nzOptUpdate(const nzOpt *opt, zTensor w, const zTensorStruct *g, double gscale, double rscale, zTensor m, zTensor v)
{
  int i, n, j, len;
  double r, gj, c1 = 1, c2 = 1, *pw, *pg, *pm = NULL, *pv = NULL;

  if( ( r = nzOptRate( opt ) * rscale ) == 0 ) return;
  if( opt->type == NZ_OPT_ADAM ){
    c1 = 1 - pow( opt->beta1, opt->step );
    c2 = 1 - pow( opt->beta2, opt->step );
  }
  len = zTensorRowLen( w );
  for( i=0, n=zTensorRowNum(w); i<n; i++ ){
    pw = zTensorRowBufNC( w, i );
    pg = zTensorRowBufNC( g, i );
    if( m ) pm = zTensorRowBufNC( m, i );
    if( v ) pv = zTensorRowBufNC( v, i );
    for( j=0; j<len; j++ ){
      gj = gscale * pg[j];
      if( opt->decay > 0 ) pw[j] -= r * opt->decay * pw[j];
      switch( opt->type ){
      case NZ_OPT_MOMENTUM:
        pm[j] = opt->momentum * pm[j] + gj;
        pw[j] -= r * pm[j];
        break;
      case NZ_OPT_ADAM:
        pm[j] = opt->beta1 * pm[j] + ( 1 - opt->beta1 ) * gj;
        pv[j] = opt->beta2 * pv[j] + ( 1 - opt->beta2 ) * gj * gj;
        pw[j] -= r * ( pm[j] / c1 ) / ( sqrt( pv[j] / c2 ) + opt->eps );
        break;
      default:
        pw[j] -= r * gj;
      }
    }
  }
}
