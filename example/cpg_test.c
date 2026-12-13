/* a central pattern generator of two Matsuoka's neurons with mutual inhibition.
 * output: time and the outputs of the two neurons (for gnuplot). */
#include <neuz/neuz.h>

int main(int argc, char *argv[])
{
  nzNet *net;
  nzGanglion *cpg;
  zTensor w;
  int k;

  net = nzNetAlloc( "cpg" );
  cpg = nzNetAddGanglion( net, "cpg", 2, 0, NULL, "relu" );
  nzNetSetDyn( net, cpg, "matsuoka", NULL );
  nzNetSetDT( net, 0.005 );
  /* mutual inhibition */
  w = nzSynapseW( nzNetConnectGanglia( net, cpg, cpg, 0, NULL, false, NULL, "inhibition" )->syn );
  zTensorElem2NC( w, 0, 0 ) = zTensorElem2NC( w, 1, 1 ) = 0;
  zTensorElem2NC( w, 0, 1 ) = zTensorElem2NC( w, 1, 0 ) = -2.0;
  /* tonic input */
  w = nzSynapseW( nzNetConnectGanglia( net, nzNetBias(net), cpg, 0, NULL, false, NULL, "tonic" )->syn );
  zTensorElem2NC( w, 0, 0 ) = zTensorElem2NC( w, 1, 0 ) = 1.0;
  nzNetRefresh( net );
  zTensorElem2NC( nzGanglionX(cpg), 0, 0 ) = 0.1; /* break the symmetry */
  for( k=0; k<4000; k++ ){
    nzNetUpdate( net );
    printf( "%g %g %g\n", k * nzNetDT(net), zTensorElem1NC( nzGanglionY(cpg), 0 ), zTensorElem1NC( nzGanglionY(cpg), 1 ) );
  }
  nzNetFree( net );
  return EXIT_SUCCESS;
}
