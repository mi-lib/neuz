/* comparison of the responses of the Hodgkin-Huxley model and the FitzHugh-Nagumo model to injected
 * currents.
 *  A. L. Hodgkin and A. F. Huxley, A quantitative description of membrane current and its application
 *  to conduction and excitation in nerve, The Journal of Physiology, 117(4), pp. 500--544, 1952.
 *  R. FitzHugh, Impulses and physiological states in theoretical models of nerve membrane, Biophysical
 *  Journal, 1(6), pp. 445--466, 1961.
 *  J. Nagumo, S. Arimoto and S. Yoshizawa, An active pulse transmission line simulating nerve axon,
 *  Proceedings of the IRE, 50(10), pp. 2061--2070, 1962.
 * The FitzHugh-Nagumo model is a reduction of the Hodgkin-Huxley model to two variables, where the
 * membrane potential v and the recovery variable w correspond to the membrane potential V and the
 * activation n of the potassium channel, respectively.
 * Each model is a network of an input ganglion of the currents and a ganglion of neurons with the
 * dynamics, connected one-to-one with the weight 1, so that the neurons receive different currents at
 * once. The Hodgkin-Huxley model is in milliseconds, mV and uA/cm^2, and the FitzHugh-Nagumo model is
 * dimensionless. The time step of the latter is TIME_SCALE times that of the former, so that the spikes
 * of both models have similar periods in the same rows of the output files.
 * output files for gnuplot, in each row of which the columns of the Hodgkin-Huxley model are followed by
 * those of the FitzHugh-Nagumo model:
 *  out_hh_fhn_step: responses to step currents of three amplitudes (no spike, a single spike and
 *                   repetitive spikes); each model has the columns of the time, the current of the
 *                   strongest step and the three membrane potentials.
 *                   set y2tics; set x2tics; plot "out_hh_fhn_step" u 1:5 w l, "" u 6:10 w l axes x2y2
 *                   (u 1:3, 1:4 and 6:8, 6:9 for the weaker steps)
 *  out_hh_fhn_phase: trajectories on the phase planes of the repetitive spikes, (V, n) and (v, w).
 *                   set y2tics; set x2tics; plot "out_hh_fhn_phase" u 1:2 w l, "" u 3:4 w l axes x2y2
 *  out_hh_fhn_nullcline: the nullclines of the FitzHugh-Nagumo model under the current of the repetitive
 *                   spikes, where each row has v and w on the v-nullcline and w on the w-nullcline.
 *                   set yrange [-1:3]; plot "out_hh_fhn_nullcline" u 1:2 w l, "" u 1:3 w l, "out_hh_fhn_phase" u 3:4 w l
 *  out_hh_fhn_fi: the frequencies of repetitive spikes against constant currents (f-I curves), where
 *                   each model has the columns of the current and the frequency [Hz for the Hodgkin-
 *                   Huxley model]. Both start to fire at a nonzero frequency (class II excitability),
 *                   and stop firing under strong currents (depolarization block).
 *                   set y2tics; set x2tics; plot "out_hh_fhn_fi" u 1:2 w lp, "" u 3:4 w lp axes x2y2
 *  out_hh_fhn_anode: anode break excitation; a spike after the release of a hyperpolarizing current.
 *                   Each model has the columns of the time, the current and the membrane potential.
 *                   set y2tics; set x2tics; plot "out_hh_fhn_anode" u 1:3 w l, "" u 4:6 w l axes x2y2 */
#include <neuz/neuz.h>

#define TIME_SCALE 2.5 /* ratio of the time step of the FitzHugh-Nagumo model to that of the Hodgkin-Huxley model */
#define FI_NUM     100 /* number of currents of the f-I curves */

#define STEP_FILE      "out_hh_fhn_step"
#define PHASE_FILE     "out_hh_fhn_phase"
#define NULLCLINE_FILE "out_hh_fhn_nullcline"
#define FI_FILE        "out_hh_fhn_fi"
#define ANODE_FILE     "out_hh_fhn_anode"

/* settings of a model */
typedef struct{
  const char *dyn;  /* name of the dynamics */
  double dt;        /* time step */
  double step[3];   /* amplitudes of step currents */
  double fi_max;    /* maximum current of the f-I curve */
  double anode;     /* hyperpolarizing current */
  double thr_high;  /* a spike starts when the membrane potential exceeds thr_high */
  double thr_low;   /* and ends when it goes below thr_low */
  int recovery;     /* index of the internal state of the recovery variable */
  double freq_unit; /* scale of the frequency */
} model_prm_t;

static const model_prm_t hh_prm = {
  "hh", 0.04, { 2, 4, 10 }, 200, -5, -45, -47, 3, 1000,
};
static const model_prm_t fhn_prm = {
  "fhn", 0.04 * TIME_SCALE, { 0.1, 0.25, 0.5 }, 1.6, -0.5, 1, 0, 1, 1,
};

/* a network of neurons of a model */
typedef struct{
  const model_prm_t *prm;
  nzNet net;
  nzGanglion *in, *neuron;
} model_t;

bool model_create(model_t *model, const model_prm_t *prm, int n)
{
  nzNet *net = &model->net;
  nzNerve *nerve;

  model->prm = prm;
  nzNetInit( net );
  if( !zNameSet( net, prm->dyn ) ||
      !( model->in = nzNetAddInput( net, "current", n, 0, NULL ) ) ||
      !( model->neuron = nzNetAddGanglion( net, "neuron", n, 0, NULL, "identity" ) ) ||
      !nzNetSetDyn( net, model->neuron, prm->dyn, NULL ) ||
      !nzNetSetBias( net, model->neuron, false ) ||
      !( nerve = nzNetConnectGangliaElem( net, model->in, model->neuron, 0, NULL, NULL, NULL ) ) ||
      !nzNetSetDT( net, prm->dt ) ){
    nzNetDestroy( net );
    return false;
  }
  zTensorSetAll( nzSynapseW( nerve->syn ), 1 );
  nzNetRefresh( net ); /* the resting states */
  return true;
}

#define model_destroy(model)        nzNetDestroy( &(model)->net )
#define model_time(model,k)         ( (k) * (model)->prm->dt )
#define model_set_current(model,i,c) nzGanglionSetYElem( (model)->in, i, c )
#define model_potential(model,i)    nzGanglionYElem( (model)->neuron, i )
#define model_recovery(model,i)     zTensorElem2NC( nzGanglionX((model)->neuron), (model)->prm->recovery, i )

/* responses to step currents and the trajectories on the phase planes. */
bool step_response(const char *stepfile, const char *phasefile)
{
  const int start = 250, end = 3000, step_num = 4000; /* the steps are on from start to end */
  model_t model[2];
  FILE *fs, *fp;
  int i, j, k;
  bool ret = false;

  if( !( fs = fopen( stepfile, "w" ) ) ){
    ZOPENERROR( stepfile );
    return false;
  }
  if( !( fp = fopen( phasefile, "w" ) ) ){
    ZOPENERROR( phasefile );
    goto TERMINATE1;
  }
  if( !model_create( &model[0], &hh_prm, 3 ) ) goto TERMINATE2;
  if( !model_create( &model[1], &fhn_prm, 3 ) ) goto TERMINATE3;
  for( k=0; k<step_num; k++ ){
    for( j=0; j<2; j++ ){
      for( i=0; i<3; i++ )
        model_set_current( &model[j], i, k >= start && k < end ? model[j].prm->step[i] : 0 );
      nzNetUpdate( &model[j].net );
      fprintf( fs, "%g %g", model_time( &model[j], k ), nzGanglionYElem( model[j].in, 2 ) );
      for( i=0; i<3; i++ ) fprintf( fs, " %g", model_potential( &model[j], i ) );
      if( k >= start + ( end - start ) / 2 && k < end ) /* after the transient */
        fprintf( fp, "%g %g ", model_potential( &model[j], 2 ), model_recovery( &model[j], 2 ) );
      fprintf( fs, j == 0 ? " " : "\n" );
    }
    if( k >= start + ( end - start ) / 2 && k < end ) fprintf( fp, "\n" );
  }
  ret = true;
  model_destroy( &model[1] );
 TERMINATE3:
  model_destroy( &model[0] );
 TERMINATE2:
  fclose( fp );
 TERMINATE1:
  fclose( fs );
  return ret;
}

/* nullclines of the FitzHugh-Nagumo model under the current of the repetitive spikes:
 * w = v - v^3/3 + z and w = (v + a) / b. */
bool nullcline(const char *filename)
{
  nzDyn dyn;
  FILE *fp;
  double v, z = fhn_prm.step[2];

  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  nzDynSet( &dyn, &nz_dyn_fhn, NULL ); /* the default parameters a, b and tau */
  for( v=-2.5; v<=2.5; v+=0.05 )
    fprintf( fp, "%g %g %g\n", v, v - v*v*v/3 + z, ( v + dyn.prm[0] ) / dyn.prm[1] );
  fclose( fp );
  return true;
}

/* frequency of repetitive spikes counted after the transient. */
void fi_curve_model(model_t *model, double freq[])
{
  const int transient = 5000, step_num = 25000;
  bool spiking[FI_NUM];
  int count[FI_NUM], i, k;
  double v;

  for( i=0; i<FI_NUM; i++ ){
    model_set_current( model, i, model->prm->fi_max * i / ( FI_NUM - 1 ) );
    spiking[i] = false;
    count[i] = 0;
  }
  for( k=0; k<step_num; k++ ){
    nzNetUpdate( &model->net );
    for( i=0; i<FI_NUM; i++ ){
      v = model_potential( model, i );
      if( !spiking[i] && v > model->prm->thr_high ){
        spiking[i] = true;
        if( k >= transient ) count[i]++;
      } else
      if( spiking[i] && v < model->prm->thr_low )
        spiking[i] = false;
    }
  }
  for( i=0; i<FI_NUM; i++ )
    freq[i] = count[i] / model_time( model, step_num - transient ) * model->prm->freq_unit;
}

/* f-I curves. */
bool fi_curve(const char *filename)
{
  model_t model;
  FILE *fp;
  double freq[2][FI_NUM];
  int i;

  if( !model_create( &model, &hh_prm, FI_NUM ) ) return false;
  fi_curve_model( &model, freq[0] );
  model_destroy( &model );
  if( !model_create( &model, &fhn_prm, FI_NUM ) ) return false;
  fi_curve_model( &model, freq[1] );
  model_destroy( &model );
  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  for( i=0; i<FI_NUM; i++ )
    fprintf( fp, "%g %g %g %g\n", hh_prm.fi_max * i / ( FI_NUM - 1 ), freq[0][i], fhn_prm.fi_max * i / ( FI_NUM - 1 ), freq[1][i] );
  fclose( fp );
  return true;
}

/* anode break excitation. */
bool anode_break(const char *filename)
{
  const int start = 250, end = 750, step_num = 2000; /* the hyperpolarizing current is on from start to end */
  model_t model[2];
  FILE *fp;
  int j, k;
  bool ret = false;

  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  if( !model_create( &model[0], &hh_prm, 1 ) ) goto TERMINATE1;
  if( !model_create( &model[1], &fhn_prm, 1 ) ) goto TERMINATE2;
  for( k=0; k<step_num; k++ )
    for( j=0; j<2; j++ ){
      model_set_current( &model[j], 0, k >= start && k < end ? model[j].prm->anode : 0 );
      nzNetUpdate( &model[j].net );
      fprintf( fp, "%g %g %g", model_time( &model[j], k ), nzGanglionYElem( model[j].in, 0 ), model_potential( &model[j], 0 ) );
      fprintf( fp, j == 0 ? " " : "\n" );
    }
  ret = true;
  model_destroy( &model[1] );
 TERMINATE2:
  model_destroy( &model[0] );
 TERMINATE1:
  fclose( fp );
  return ret;
}

int main(int argc, char *argv[])
{
  return step_response( STEP_FILE, PHASE_FILE ) &&
         nullcline( NULLCLINE_FILE ) &&
         fi_curve( FI_FILE ) &&
         anode_break( ANODE_FILE ) ? EXIT_SUCCESS : EXIT_FAILURE;
}
