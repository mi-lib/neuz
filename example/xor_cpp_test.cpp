/* a check of compilation by C++. */
#include <neuz/neuz.h>

int main(int argc, char *argv[])
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };
  int i, k;

  zRandInit();
  net = nzNetAlloc( "xor" );
  in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 8, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "sigmoid" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, nzNetBias(net), h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, nzNetBias(net), out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetTrainer(net)->rate = 0.05;
  for( k=0; k<3000; k++ ){
    for( i=0; i<4; i++ ){
      nzNetRefresh( net );
      zTensorElem1NC( nzGanglionY(in), 0 ) = u[i][0];
      zTensorElem1NC( nzGanglionY(in), 1 ) = u[i][1];
      zTensorElem1NC( nzGanglionTarget(out), 0 ) = t[i];
      nzNetUpdate( net );
      nzNetBackward( net );
    }
    nzNetApplyGrad( net );
  }
  for( i=0; i<4; i++ ){
    nzNetRefresh( net );
    zTensorElem1NC( nzGanglionY(in), 0 ) = u[i][0];
    zTensorElem1NC( nzGanglionY(in), 1 ) = u[i][1];
    nzNetUpdate( net );
    printf( "%g xor %g -> %g\n", u[i][0], u[i][1], zTensorElem1NC( nzGanglionY(out), 0 ) );
  }
  nzNetFree( net );
  return 0;
}
