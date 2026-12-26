/* identification of a system with hysteresis by a long short-term memory (LSTM), compared with a plain
 * recurrent network (RNN) of almost the same number of weights.
 * The plant is a backlash (play operator) of the half width R followed by a first-order lag:
 *   b(t) = min( max( b(t-1), u(t) - R ), u(t) + R ),  y(t) = y(t-1) + A ( b(t) - y(t-1) ).
 *  M. A. Krasnosel'skii and A. V. Pokrovskii, Systems with Hysteresis, Springer, 1989.
 * The networks receive u(t) only and estimate y(t). While u moves inside the play, b keeps an arbitrary
 * real value, so that the networks have to hold a real value for an unknown period.
 * The LSTM cell is built of ganglia combined by products and one-to-one nerves as
 *   c(t) = f(t) c(t-1) + i(t) g(t),  h(t) = o(t) tanh(c(t)),
 * where the input gate i, the forget gate f, the output gate o and the candidate g receive u(t) and
 * h(t-1). The forget gate starts from remembering by the bias of 1.
 *  S. Hochreiter and J. Schmidhuber, Long short-term memory, Neural Computation, 9(8), pp. 1735--1780,
 *  1997.
 *  F. A. Gers, J. Schmidhuber and F. Cummins, Learning to forget: Continual prediction with LSTM,
 *  Neural Computation, 12(10), pp. 2451--2471, 2000.
 *  R. Jozefowicz, W. Zaremba and I. Sutskever, An empirical exploration of recurrent network
 *  architectures, Proc. of the 32nd International Conference on Machine Learning, pp. 2342--2350, 2015.
 * Both networks are trained online by truncated BPTT on an input that moves linearly to random turning
 * points. After the training, they run without learning on a decaying sinusoid, which draws nested
 * hysteresis loops.
 * The mean losses are printed to stderr.
 * output files for gnuplot:
 *  out_lstm_curve: the learning curve, where each row has the step and the mean losses of the LSTM and
 *                  the RNN in an interval.
 *                  set logscale y; plot "out_lstm_curve" u 1:2 w l t "LSTM", "" u 1:3 w l t "RNN"
 *  out_lstm_run: the run on the decaying sinusoid, where each row has the step, u, y, the outputs of
 *                the LSTM and the RNN, the cell states c (CELL) and the forget gates f (CELL) of the
 *                LSTM.
 *                plot "out_lstm_run" u 2:3 w l t "plant", "" u 2:4 w l t "LSTM", "" u 2:5 w l t "RNN"
 *                                                     ... the hysteresis loops
 *                plot for [i=6:5+CELL] "out_lstm_run" u 1:i w l  ... the cell states */
#include <neuz/neuz.h>

#define CELL   10  /* number of cells of the LSTM */
#define HIDDEN 21  /* number of hidden neurons of the RNN (almost the same number of weights) */

#define R 0.3      /* half width of the play */
#define A 0.2      /* gain of the lag */

#define LEARNING_CURVE_FILE "out_lstm_curve"
#define RUN_FILE            "out_lstm_run"

/* the plant: a backlash followed by a first-order lag. */
typedef struct{
  double b, y;
} plant_t;

double plant_step(plant_t *p, double u)
{
  if( p->b < u - R ) p->b = u - R;
  if( p->b > u + R ) p->b = u + R;
  return p->y += A * ( p->b - p->y );
}

/* the input for training: moves linearly at a random speed to a random turning point, and holds it for
 * a random period, so that the amplitudes of reversals spread over the range. */
typedef struct{
  double u, target, speed;
  int hold;
} source_t;

double source_step(source_t *s)
{
  if( fabs( s->target - s->u ) <= s->speed ){
    s->u = s->target;
    if( s->hold-- > 0 ) return s->u;
    s->target = zRandF( -1, 1 );
    s->speed = zRandF( 0.01, 0.05 );
    s->hold = zRandI( 0, 20 );
    return s->u;
  }
  return s->u += s->target > s->u ? s->speed : -s->speed;
}

/* a network that estimates the output of the plant. */
typedef struct{
  nzNet net;
  nzGanglion *in, *out;
  nzGanglion *c, *f; /* the cell states and the forget gates of the LSTM (the null pointers otherwise) */
} estimator_t;

/* set the training of a network: Adam with clipping, and truncated BPTT of a window of 30 steps. */
bool estimator_set_training(estimator_t *est)
{
  if( !nzNetSetLoss( &est->net, est->out, "squared", NULL ) ||
      !nzNetSetBPTT( &est->net, 1, 30 ) ) return false;
  nzNetTrainer(&est->net)->rate = 0.001;
  nzNetTrainer(&est->net)->clip = 1.0;
  eprintf( "%s: worst-case multiply-adds per step = %g\n", zName(&est->net), nzNetCost( &est->net ) );
  nzNetLockCapacity( &est->net ); /* no allocation in the loop */
  return true;
}

/* run a network for one step, and learn if requested. */
double estimator_step(estimator_t *est, double u, double y, bool learn)
{
  nzGanglionSetYElem( est->in, 0, u );
  nzGanglionSetTargetElem( est->out, 0, y );
  nzNetUpdate( &est->net );
  return learn ? nzNetTrain( &est->net ) : nzNetLoss( &est->net );
}

/* number of trainable weights of a network. */
int estimator_weight_num(estimator_t *est)
{
  nzSynapse *syn;
  int i, n = 0;

  for( i=0; i<nzNetSynapseNum(&est->net); i++ ){
    syn = nzNetSynapse( &est->net, i );
    if( !nzSynapseIsFrozen( syn ) ) n += zTensorElemNum( nzSynapseW(syn) );
  }
  return n;
}

/* connect a one-to-one nerve, which is frozen so as to pass the values through without weights. */
bool lstm_connect(nzNet *net, nzGanglion *src, nzGanglion *dest, int delay)
{
  nzNerve *nerve;

  return ( nerve = nzNetConnectGangliaElem( net, src, dest, delay, NULL, NULL, NULL ) ) &&
         nzNetFreezeSynapse( net, nerve->syn );
}

/* add a ganglion of the cells without a bias, which combines its inputs by a product or a sum. */
nzGanglion *lstm_add(nzNet *net, const char *name, const char *combine, const char *func)
{
  nzGanglion *g;

  return ( g = nzNetAddGanglion( net, name, CELL, 0, NULL, func ) ) &&
         nzNetSetCombine( net, g, combine ) && nzNetSetBias( net, g, false ) ? g : NULL;
}

/* add a gate or the candidate of an LSTM, which receives the input and h(t-1) by dense nerves. */
nzGanglion *lstm_gate(nzNet *net, const char *name, const char *func, nzGanglion *in, nzGanglion *h)
{
  nzGanglion *g;

  return ( g = nzNetAddGanglion( net, name, CELL, 0, NULL, func ) ) &&
         nzNetConnectGanglia( net, in, g, 0, NULL, false, NULL, NULL ) &&
         nzNetConnectGanglia( net, h, g, 1, NULL, false, NULL, NULL ) ? g : NULL;
}

/* create an LSTM: in - (i, f, o, g) - c - h - out. h is added first, since the gates receive h(t-1). */
bool lstm_create(estimator_t *est)
{
  nzNet *net = &est->net;
  nzGanglion *h, *gi, *go, *gg, *ig, *fc, *tc;

  nzNetInit( net );
  if( !zNameSet( net, "LSTM" ) ||
      !( est->in = nzNetAddInput( net, "in", 1, 0, NULL ) ) ||
      !( h = lstm_add( net, "h", "prod", "identity" ) ) ||   /* h(t) = o(t) tanh(c(t)) */
      !( gi = lstm_gate( net, "i", "sigmoid", est->in, h ) ) ||
      !( est->f = lstm_gate( net, "f", "sigmoid", est->in, h ) ) ||
      !( go = lstm_gate( net, "o", "sigmoid", est->in, h ) ) ||
      !( gg = lstm_gate( net, "g", "tanh", est->in, h ) ) ||
      !( ig = lstm_add( net, "ig", "prod", "identity" ) ) || /* i(t) g(t) */
      !( fc = lstm_add( net, "fc", "prod", "identity" ) ) || /* f(t) c(t-1) */
      !( est->c = lstm_add( net, "c", "sum", "identity" ) ) ||
      !( tc = lstm_add( net, "tc", "sum", "tanh" ) ) ||
      !lstm_connect( net, gi, ig, 0 ) || !lstm_connect( net, gg, ig, 0 ) ||
      !lstm_connect( net, est->f, fc, 0 ) || !lstm_connect( net, est->c, fc, 1 ) ||
      !lstm_connect( net, ig, est->c, 0 ) || !lstm_connect( net, fc, est->c, 0 ) ||
      !lstm_connect( net, est->c, tc, 0 ) ||
      !lstm_connect( net, go, h, 0 ) || !lstm_connect( net, tc, h, 0 ) ||
      !( est->out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" ) ) ||
      !nzNetConnectGanglia( net, h, est->out, 0, NULL, false, NULL, NULL ) ) goto FAILURE;
  /* the forget gate starts from remembering */
  zTensorSetAll( nzSynapseW( nzGanglionBias( est->f ) ), 1.0 );
  if( estimator_set_training( est ) ) return true;
 FAILURE:
  nzNetDestroy( net );
  return false;
}

/* create an RNN: in - hidden (with the recurrence) - out. */
bool rnn_create(estimator_t *est)
{
  nzNet *net = &est->net;
  nzGanglion *hidden;

  nzNetInit( net );
  est->c = est->f = NULL;
  if( !zNameSet( net, "RNN" ) ||
      !( est->in = nzNetAddInput( net, "in", 1, 0, NULL ) ) ||
      !( hidden = nzNetAddGanglion( net, "hidden", HIDDEN, 0, NULL, "tanh" ) ) ||
      !( est->out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" ) ) ||
      !nzNetConnectGanglia( net, est->in, hidden, 0, NULL, false, NULL, NULL ) ||
      !nzNetConnectGanglia( net, hidden, hidden, 1, NULL, false, NULL, NULL ) ||
      !nzNetConnectGanglia( net, hidden, est->out, 0, NULL, false, NULL, NULL ) ||
      !estimator_set_training( est ) ){
    nzNetDestroy( net );
    return false;
  }
  return true;
}

/* train the networks online on the same input. */
bool train(estimator_t *lstm, estimator_t *rnn, plant_t *plant, const char *filename)
{
  const int step_num = 200000;       /* number of steps of training */
  const int report_interval = 1000;  /* interval of steps to record the mean losses */
  source_t src = { 0, 0, 0, 0 };
  FILE *fp;
  double u, y, ll = 0, lr = 0;
  int k;

  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  for( k=1; k<=step_num; k++ ){
    u = source_step( &src );
    y = plant_step( plant, u );
    ll += estimator_step( lstm, u, y, true );
    lr += estimator_step( rnn, u, y, true );
    if( k % report_interval == 0 ){
      fprintf( fp, "%d %g %g\n", k, ll / report_interval, lr / report_interval );
      if( k % ( 20 * report_interval ) == 0 )
        eprintf( "step %d: mean loss LSTM %g, RNN %g\n", k, ll / report_interval, lr / report_interval );
      ll = lr = 0;
    }
  }
  fclose( fp );
  return true;
}

/* run the networks without learning on a decaying sinusoid. */
bool run(estimator_t *lstm, estimator_t *rnn, plant_t *plant, const char *filename)
{
  const int step_num = 2000;  /* number of steps of the run */
  const int period = 200;     /* period of the sinusoid (longer than the window of BPTT) */
  FILE *fp;
  double u, y, ll = 0, lr = 0;
  int k;

  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  for( k=0; k<step_num; k++ ){
    u = ( 1 - (double)k / step_num ) * sin( 2 * zPI * k / period );
    y = plant_step( plant, u );
    ll += estimator_step( lstm, u, y, false );
    lr += estimator_step( rnn, u, y, false );
    fprintf( fp, "%d %g %g %g %g", k, u, y, nzGanglionYElem( lstm->out, 0 ), nzGanglionYElem( rnn->out, 0 ) );
    zRawVecValueFPrint( fp, zTensorBufNC( nzGanglionY(lstm->c) ), CELL );
    zRawVecValueNLFPrint( fp, zTensorBufNC( nzGanglionY(lstm->f) ), CELL );
  }
  fclose( fp );
  eprintf( "mean loss on the decaying sinusoid without learning: LSTM %g, RNN %g\n", ll / step_num, lr / step_num );
  return true;
}

int main(int argc, char *argv[])
{
  estimator_t lstm, rnn;
  plant_t plant = { 0, 0 };
  int ret = EXIT_FAILURE;

  zRandInit();
  if( !lstm_create( &lstm ) ) return EXIT_FAILURE;
  if( !rnn_create( &rnn ) ){
    nzNetDestroy( &lstm.net );
    return EXIT_FAILURE;
  }
  eprintf( "trainable weights: LSTM %d, RNN %d\n", estimator_weight_num( &lstm ), estimator_weight_num( &rnn ) );
  if( train( &lstm, &rnn, &plant, LEARNING_CURVE_FILE ) &&
      run( &lstm, &rnn, &plant, RUN_FILE ) ) ret = EXIT_SUCCESS;
  nzNetDestroy( &lstm.net );
  nzNetDestroy( &rnn.net );
  return ret;
}
