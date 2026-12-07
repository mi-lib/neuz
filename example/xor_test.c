/* batch learning of XOR from a network described in ZTK format, and saving the result. */
#include <neuz/neuz.h>

double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };

double run(nzNet *net, int i, bool learn)
{
  nzGanglion *in, *out;

  in = nzNetFindGanglion( net, "in" );
  out = nzNetFindGanglion( net, "out" );
  nzNetRefresh( net ); /* samples are independent */
  zTensorElem1NC( nzGanglionY(in), 0 ) = u[i][0];
  zTensorElem1NC( nzGanglionY(in), 1 ) = u[i][1];
  zTensorElem1NC( nzGanglionTarget(out), 0 ) = t[i];
  nzNetUpdate( net );
  return learn ? nzNetBackward( net ) : nzNetLoss( net );
}

int main(int argc, char *argv[])
{
  nzNet *net, *net2;
  int i, k;
  double l;

  zRandInit();
  if( !( net = nzNetReadZTK( argc > 1 ? argv[1] : "xor.ztk" ) ) ) return EXIT_FAILURE;
  for( k=0; k<3000; k++ ){
    for( l=0, i=0; i<4; i++ ) l += run( net, i, true );
    nzNetApplyGrad( net ); /* the mean gradient over the batch */
    if( k % 500 == 0 ) printf( "epoch %d: loss = %g\n", k, l );
  }
  for( i=0; i<4; i++ ){
    run( net, i, false );
    printf( "%g xor %g -> %g\n", u[i][0], u[i][1], zTensorElem1NC( nzGanglionY(nzNetFindGanglion(net,"out")), 0 ) );
  }
  /* save the learned network in ZTK and binary formats, and read them again */
  nzNetWriteZTK( net, "xor_learned.ztk", 0 );
  nzNetWriteZBD( net, "xor_learned.zbd", NZ_SAVE_LEARNING );
  net2 = nzNetReadZBD( "xor_learned.zbd" );
  for( l=0, i=0; i<4; i++ ) l += run( net2, i, false );
  printf( "loss of the network read from the binary file = %g\n", l );
  nzNetFree( net );
  nzNetFree( net2 );
  return EXIT_SUCCESS;
}
