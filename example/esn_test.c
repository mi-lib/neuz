/* an echo state network whose readout is learned online by recursive least squares.
 * The reservoir is fixed, and the readout learns to output sin(2t) from the input sin(t).
 * output: time, the target and the output (for gnuplot). */
#include <neuz/neuz.h>

int main(int argc, char *argv[])
{
  nzNet *net;
  nzGanglion *in, *res, *ro;
  nzNerve *nerve;
  int k;
  double t;

  zRandInit();
  net = nzNetAlloc( "esn" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  res = nzNetAddGanglion( net, "reservoir", 50, 0, NULL, "tanh" );
  ro = nzNetAddGanglion( net, "readout", 1, 0, NULL, "identity" );
  /* fixed reservoir */
  nerve = nzNetConnectGanglia( net, in, res, 0, NULL, false, NULL, NULL );
  nzSynapseSetRateScale( nerve->syn, 0 );
  zTensorRandUniform( nzSynapseW(nerve->syn), -1, 1 );
  nerve = nzNetConnectGanglia( net, nzNetBias(net), res, 0, NULL, false, NULL, NULL );
  nzSynapseSetRateScale( nerve->syn, 0 );
  zTensorRandUniform( nzSynapseW(nerve->syn), -1, 1 );
  nerve = nzNetConnectGanglia( net, res, res, 1, NULL, false, NULL, NULL );
  nzSynapseSetRateScale( nerve->syn, 0 );
  zTensorRandUniform( nzSynapseW(nerve->syn), -0.15, 0.15 ); /* a moderate spectral radius */
  nzNetConnectGanglia( net, res, ro, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, nzNetBias(net), ro, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, ro, "squared", NULL );
  nzNetSetRLS( net, ro, 0.999, 0.01 );
  for( k=0; k<3000; k++ ){
    t = 0.1 * k;
    zTensorElem1NC( nzGanglionY(in), 0 ) = sin( t );
    nzNetUpdate( net );
    zTensorElem1NC( nzGanglionTarget(ro), 0 ) = sin( 2 * t );
    if( k < 2000 ) nzNetTrain( net ); /* learning stops at k = 2000 */
    printf( "%g %g %g\n", t, sin( 2 * t ), zTensorElem1NC( nzGanglionY(ro), 0 ) );
  }
  nzNetFree( net );
  return EXIT_SUCCESS;
}
