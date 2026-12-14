/* batch learning of XOR with backtracking on Armijo's condition from a network described in ZTK format,
 * and saving the result. Every run continues to learn from the result of the last run. */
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

bool file_exists(const char *filename)
{
  FILE *fp;

  if( !( fp = fopen( filename, "r" ) ) ) return false;
  fclose( fp );
  return true;
}

int main(int argc, char *argv[])
{
  nzNet net, net2;
  int i, k, giveup = 0;
  double l;
  const char *file;

  zRandInit();
  /* continue to learn from the result of the last run if any */
  file = argc > 1 ? argv[1] : ( file_exists( "xor_learned.zbd" ) ? "xor_learned.zbd" : "xor.ztk" );
  printf( "read %s\n", file );
  if( !( strcmp( file + strlen(file) - 4, ".zbd" ) == 0 ? nzNetReadZBD( &net, file ) : nzNetReadZTK( &net, file ) ) )
    return EXIT_FAILURE;
  for( k=0; k<=1000; k++ ){
    for( l=0, i=0; i<4; i++ ) l += run( &net, i, true );
    if( k % 200 == 0 ) printf( "epoch %d: loss = %g, step on trial = %g\n", k, l, nzNetTrainer(&net)->ls_rate );
    if( !nzNetTrainOnce( &net ) ) giveup++; /* the mean gradient over the batch */
  }
  if( giveup > 0 ) printf( "steps given up %d times; the learning rate may be too large.\n", giveup );
  for( i=0; i<4; i++ ){
    run( &net, i, false );
    printf( "%g xor %g -> %g\n", u[i][0], u[i][1], zTensorElem1NC( nzGanglionY(nzNetFindGanglion(&net,"out")), 0 ) );
  }
  /* save the learned network in ZTK and binary formats, and read them again */
  nzNetWriteZTK( &net, "xor_learned.ztk", 0 );
  nzNetWriteZBD( &net, "xor_learned.zbd", NZ_SAVE_LEARNING );
  nzNetReadZBD( &net2, "xor_learned.zbd" );
  for( l=0, i=0; i<4; i++ ) l += run( &net2, i, false );
  printf( "loss of the network read from the binary file = %g\n", l );
  nzNetDestroy( &net );
  nzNetDestroy( &net2 );
  return EXIT_SUCCESS;
}
