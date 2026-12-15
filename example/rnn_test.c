/* online prediction of a sinusoidal wave by two recurrent networks learned by truncated BPTT in a loop.
 * The current value alone does not tell whether the wave is rising or falling, so that the networks
 * need a memory of the past: one network receives the input one step before through a delayed nerve,
 * and the other has a recurrent nerve of the hidden ganglion. Without either of them, the prediction
 * fails.
 * output: time, the target (the next value), the predictions and the losses of the network with the
 * delayed input and the network with the recurrence (for gnuplot). */
#include <neuz/neuz.h>

#define N_STEP 20000

typedef struct{
  nzNet net;
  nzGanglion *in, *hidden, *out;
} predictor_t;

/* create a predictor with the delayed input or the recurrence. */
bool predictor_create(predictor_t *p, const char *name, bool recurrent)
{
  nzNetInit( &p->net );
  if( !zNameSet( &p->net, name ) ||
      !( p->in = nzNetAddInput( &p->net, "in", 1, 0, NULL ) ) ||
      !( p->hidden = nzNetAddGanglion( &p->net, "hidden", 6, 0, NULL, "tanh" ) ) ||
      !( p->out = nzNetAddGanglion( &p->net, "out", 1, 0, NULL, "identity" ) ) ||
      !nzNetConnectGanglia( &p->net, p->in, p->hidden, 0, NULL, false, NULL, NULL ) ||
      !( recurrent ?
         nzNetConnectGanglia( &p->net, p->hidden, p->hidden, 1, NULL, false, NULL, NULL ) : /* recurrence */
         nzNetConnectGanglia( &p->net, p->in, p->hidden, 1, NULL, false, NULL, NULL ) ) || /* the input one step before */
      !nzNetConnectGanglia( &p->net, p->hidden, p->out, 0, NULL, false, NULL, NULL ) ||
      !nzNetSetLoss( &p->net, p->out, "squared", NULL ) ||
      !nzNetSetBPTT( &p->net, 2, 8 ) ){ /* update every 2 steps with a window of 8 steps */
    nzNetDestroy( &p->net );
    return false;
  }
  nzNetTrainer(&p->net)->rate = 0.003;
  nzNetTrainer(&p->net)->clip = 1.0;
  eprintf( "%s: worst-case multiply-adds per step = %g\n", name, nzNetCost( &p->net ) );
  nzNetLockCapacity( &p->net ); /* no allocation in the loop */
  return true;
}

/* predict the next value from the current value, and learn from the true next value. */
double predictor_train(predictor_t *p, double u, double t)
{
  nzGanglionSetYElem( p->in, 0, u );
  nzNetUpdate( &p->net );
  nzGanglionSetTargetElem( p->out, 0, t );
  return nzNetTrain( &p->net );
}

int main(int argc, char *argv[])
{
  predictor_t pd, pr;
  int k;
  double t, ld, lr, sd = 0, sr = 0;

  zRandInit();
  if( !predictor_create( &pd, "delay", false ) ) return EXIT_FAILURE;
  if( !predictor_create( &pr, "recurrence", true ) ){
    nzNetDestroy( &pd.net );
    return EXIT_FAILURE;
  }
  for( k=0; k<N_STEP; k++ ){
    t = sin( 0.2 * ( k + 1 ) );
    ld = predictor_train( &pd, sin( 0.2 * k ), t );
    lr = predictor_train( &pr, sin( 0.2 * k ), t );
    printf( "%d %g %g %g %g %g\n", k, t, nzGanglionYElem(pd.out,0), nzGanglionYElem(pr.out,0), ld, lr );
    if( k >= N_STEP - 1000 ){
      sd += ld;
      sr += lr;
    }
  }
  eprintf( "mean loss of the last 1000 steps: delay = %g, recurrence = %g\n", sd / 1000, sr / 1000 );
  nzNetDestroy( &pd.net );
  nzNetDestroy( &pr.net );
  return EXIT_SUCCESS;
}
