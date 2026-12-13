/* online prediction of a sinusoidal wave by a recurrent network learned by truncated BPTT in a loop.
 * output: time, the target (the next value) and the prediction (for gnuplot). */
#include <neuz/neuz.h>

int main(int argc, char *argv[])
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  int k;
  double l;

  zRandInit();
  net = nzNetAlloc( "predictor" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  h = nzNetAddGanglion( net, "h", 6, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, h, 1, NULL, false, NULL, NULL ); /* the input one step before */
  nzNetConnectGanglia( net, h, h, 1, NULL, false, NULL, NULL );  /* recurrence */
  nzNetConnectGanglia( net, nzNetBias(net), h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetBPTT( net, 2, 8 ); /* update every 2 steps with a window of 8 steps */
  nzNetTrainer(net)->rate = 0.003;
  nzNetTrainer(net)->clip = 1.0;
  eprintf( "worst-case multiply-adds per step: %g\n", nzNetCost( net ) );
  nzNetLockCapacity( net ); /* no allocation in the loop */
  for( k=0; k<20000; k++ ){
    zTensorElem1NC( nzGanglionY(in), 0 ) = sin( 0.2 * k );
    nzNetUpdate( net );
    zTensorElem1NC( nzGanglionTarget(out), 0 ) = sin( 0.2 * ( k + 1 ) );
    l = nzNetTrain( net );
    printf( "%d %g %g %g\n", k, sin( 0.2 * ( k + 1 ) ), zTensorElem1NC( nzGanglionY(out), 0 ), l );
  }
  nzNetFree( net );
  return EXIT_SUCCESS;
}
