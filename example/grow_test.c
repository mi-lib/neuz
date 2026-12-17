/* a hidden layer that grows during online learning in a loop without memory allocation, compared with a
 * hidden layer that has the maximum number of neurons from the beginning.
 * When the loss stops decreasing, a neuron of the growing layer is divided into two without changing the
 * output. The neuron to be divided is the one that contributes much to the output and is not saturated
 * (the copy of a saturated neuron hardly learns), which is chosen by the mean derivative of tanh in the
 * last period. The learning rate decays as r0 / ( 1 + a k ) for the convergence under the noise of
 * online learning.
 * output: period, the number of neurons of the growing layer, and the mean losses of the growing layer
 * and the fixed layer (for gnuplot). The files out_grow_N, where N is the number of neurons of the growing
 * layer, contain the input, the target and the outputs of the two networks. */
#include <neuz/neuz.h>

double target(double x){ return sin( 6 * x ) * exp( -x * x ); }

#define N_INIT   4
#define CAPACITY 32
#define MAX_NUM  60
#define PERIOD   2000

typedef struct{
  nzNet net;
  nzGanglion *in, *hidden, *out;
} learner_t;

/* create a network with a hidden ganglion of n neurons (the network has been initialized). */
bool learner_create(learner_t *l, const char *name, int n)
{
  zNameSet( &l->net, name );
  l->in = nzNetAddInput( &l->net, "in", 1, 0, NULL );
  l->hidden = nzNetAddGanglion( &l->net, "hidden", n, 0, NULL, "tanh" );
  l->out = nzNetAddGanglion( &l->net, "out", 1, 0, NULL, "identity" );
  nzNetConnectGanglia( &l->net, l->in, l->hidden, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( &l->net, l->hidden, l->out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( &l->net, l->out, "squared", NULL );
  nzNetTrainer(&l->net)->rate = 0.01;
  nzNetTrainer(&l->net)->sched = NZ_TRAIN_SCHED_INV;
  nzNetTrainer(&l->net)->sched_prm[0] = 1.0e-4;
  /* reserve capacity before the loop */
  return nzNetGanglionReserve( &l->net, l->hidden, CAPACITY );
}

/* the output for an input. */
double learner_output(learner_t *l, double x)
{
  nzGanglionSetYElem( l->in, 0, x );
  nzNetUpdate( &l->net );
  return nzGanglionYElem( l->out, 0 );
}

/* train a network for a sample. */
double learner_train(learner_t *l, double x)
{
  learner_output( l, x );
  nzGanglionSetTargetElem( l->out, 0, target( x ) );
  return nzNetTrain( &l->net );
}

void output(learner_t *grow, learner_t *fixed)
{
  FILE *fp;
  char filename[BUFSIZ];
  int i;
  double x;

  sprintf( filename, "out_grow_%d", nzGanglionNeuronNum(grow->hidden) );
  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return;
  }
  for( i=-100; i<=100; i++ ){
    x = (double)i/50.0;
    fprintf( fp, "%g %g %g %g\n", x, target( x ), learner_output( grow, x ), learner_output( fixed, x ) );
  }
  fclose( fp );
}

int main(int argc, char *argv[])
{
  learner_t grow, fixed;
  int k, n;
  double x, loss_grow, loss_fixed, loss_prev = HUGE_VAL;

  zRandInit();
  nzNetInit( &grow.net );
  nzNetInit( &fixed.net );
  if( !learner_create( &grow, "growing learner", N_INIT ) ||
      !learner_create( &fixed, "fixed learner", CAPACITY ) ) goto TERMINATE;
  nzNetGanglionEnableFuncGrad( &grow.net, grow.hidden ); /* the derivatives of tanh are accumulated in learning */
  nzNetLockCapacity( &grow.net ); /* forbid reallocation in the loop */
  for( n=0; n<MAX_NUM; n++ ){
    nzGanglionResetFuncGrad( grow.hidden );
    for( loss_grow=loss_fixed=0, k=1; k<=PERIOD; k++ ){
      x = zRandF( -2, 2 ); /* the same samples for the two networks */
      loss_grow += learner_train( &grow, x );
      loss_fixed += learner_train( &fixed, x );
    }
    loss_grow /= PERIOD;
    loss_fixed /= PERIOD;
    printf( "%d %d %g %g\n", n, nzGanglionNeuronNum(grow.hidden), loss_grow, loss_fixed );
    output( &grow, &fixed );
    if( loss_grow > 0.98 * loss_prev && nzGanglionCapacityLeft(grow.hidden) > 0 )
      nzNetGanglionDivideNeuron( &grow.net, grow.hidden, nzNetGanglionChooseMother( &grow.net, grow.hidden ) );
    loss_prev = loss_grow;
  }
  output( &grow, &fixed );
 TERMINATE:
  nzNetDestroy( &grow.net );
  nzNetDestroy( &fixed.net );
  return EXIT_SUCCESS;
}
