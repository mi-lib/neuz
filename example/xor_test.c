#include <neuz/neuz.h>

double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };

double run(nzNet *net, int i)
{
  nzGanglion *in, *out;

  in = nzNetFindGanglion( net, "in" );
  out = nzNetFindGanglion( net, "out" );
  nzGanglionSetYElem( in, 0, u[i][0] );
  nzGanglionSetYElem( in, 1, u[i][1] );
  nzGanglionSetTargetElem( out, 0, t[i] );
  nzNetUpdate( net );
  return nzNetLoss( net );
}

int main(int argc, char *argv[])
{
  nzNet net;
  int i, k;
  double loss;
  const int num_train = 1000;

  zRandInit();
  if( !nzNetReadZBD( &net, "out_xor_learned.zbd" ) ){
    if( !nzNetReadZTK( &net, "out_xor_learned.ztk" ) ){
      if( !nzNetReadZTK( &net, "xor.ztk" ) )
        return EXIT_FAILURE;
      printf( "network initialized.\n" );
    }
  }
  for( k=0; k<num_train; k++ ){
    for( i=0; i<4; i++ ){
      run( &net, i );
      nzNetAccumGrad( &net );
    }
    if( !nzNetTrainOnce( &net ) )
      printf( "step failed; the learning rate may be too large.\n" );
  }
  for( i=0; i<4; i++ ){
    loss = run( &net, i );
    printf( "%g xor %g -> %g (loss = %g)\n", u[i][0], u[i][1], nzGanglionYElem(nzNetFindGanglion(&net,"out"),0), loss );
  }
  nzNetWriteZTK( &net, "out_xor_learned.ztk", NZ_SAVE_LEARNING );
  nzNetWriteZBD( &net, "out_xor_learned.zbd", NZ_SAVE_LEARNING );
  nzNetDestroy( &net );
  return EXIT_SUCCESS;
}
