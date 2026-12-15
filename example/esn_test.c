/* an echo state network whose readout is learned online by recursive least squares.
 * The reservoir is fixed, and the readout learns to output sin(2t) from the input sin(t).
 * output: time, the target and the output (for gnuplot). */
#include <neuz/neuz.h>

int main(int argc, char *argv[])
{
  nzNet net;
  nzGanglion *in, *reservoir, *ro;
  nzNerve *nerve;
  int k;
  double t;

  zRandInit();
  nzNetInit( &net );
  zNameSet( &net, "esn" );
  in = nzNetAddInput( &net, "in", 1, 0, NULL );
  reservoir = nzNetAddGanglion( &net, "reservoir", 50, 0, NULL, "tanh" );
  ro = nzNetAddGanglion( &net, "readout", 1, 0, NULL, "identity" );
  /* fixed reservoir */
  nerve = nzNetConnectGanglia( &net, in, reservoir, 0, NULL, false, NULL, NULL );
  nzNetFreezeSynapse( &net, nerve->syn );
  nzSynapseInitUniform( nerve->syn, -1, 1 );
  nzNetFreezeSynapse( &net, nzGanglionBias(reservoir) );
  nzSynapseInitUniform( nzGanglionBias(reservoir), -1, 1 );
  nerve = nzNetConnectGanglia( &net, reservoir, reservoir, 1, NULL, false, NULL, NULL );
  nzNetFreezeSynapse( &net, nerve->syn );
  nzSynapseInitUniform( nerve->syn, -0.15, 0.15 ); /* a moderate spectral radius */
  nzNetConnectGanglia( &net, reservoir, ro, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( &net, ro, "squared", NULL );
  nzNetSetRLS( &net, ro, 0.999, 0.01 );
  for( k=0; k<3000; k++ ){
    t = 0.05 * k;
    nzGanglionSetYElem( in, 0, sin( t ) );
    nzNetUpdate( &net );
    nzGanglionSetTargetElem( ro, 0, sin( 2 * t ) );
    if( k < 2000 ) nzNetTrain( &net ); /* learning stops at k = 2000 */
    printf( "%g %g %g\n", t, sin( 2 * t ), nzGanglionYElem(ro,0) );
  }
  nzNetDestroy( &net );
  return EXIT_SUCCESS;
}
