/* a hidden layer that grows during online learning in a loop without memory allocation.
 * A neuron is added when the loss stops decreasing.
 * output: step, the number of hidden neurons and the mean loss (for gnuplot). */
#include <neuz/neuz.h>

#define CAPACITY 16
#define PERIOD   2000

double target(double x){ return sin( 3 * x ) * exp( -x * x ); }

int main(int argc, char *argv[])
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  int k;
  double x, l = 0, lprev = HUGE_VAL;

  zRandInit();
  net = nzNetAlloc( "grow" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  h = nzNetAddGanglion( net, "h", 1, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, nzNetBias(net), h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, nzNetBias(net), out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetTrainer(net)->rate = 0.01;
  nzGanglionReserve( net, h, CAPACITY ); /* reserve before the loop */
  nzNetLockCapacity( net );
  for( k=1; k<=40*PERIOD; k++ ){
    x = zRandF( -2, 2 );
    zTensorElem1NC( nzGanglionY(in), 0 ) = x;
    nzNetUpdate( net );
    zTensorElem1NC( nzGanglionTarget(out), 0 ) = target( x );
    l += nzNetTrain( net );
    if( k % PERIOD == 0 ){
      l /= PERIOD;
      printf( "%d %d %g\n", k, nzGanglionNeuronNum(h), l );
      /* the new neuron does not change the output at the moment */
      if( l > 0.98 * lprev && nzGanglionCapacityLeft(h) > 0 ) nzGanglionAddNeuron( net, h );
      lprev = l;
      l = 0;
    }
  }
  nzNetFree( net );
  return EXIT_SUCCESS;
}
