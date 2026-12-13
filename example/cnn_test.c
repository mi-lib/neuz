/* a one-dimensional convolutional network that tells a rectangular pulse from a triangular one at a
 * random position in a signal. */
#include <neuz/neuz.h>

#define LEN 24

/* a signal with a pulse of width 5 at a random position and noise. */
int sample(double *u)
{
  int i, p, type;

  type = zRandI( 0, 1 );
  p = zRandI( 0, LEN-5 );
  for( i=0; i<LEN; i++ ) u[i] = zRandF( -0.05, 0.05 );
  for( i=0; i<5; i++ ) u[p+i] += type == 0 ? 1 : 1 - fabs( i - 2 ) / 2.5;
  return type;
}

int main(int argc, char *argv[])
{
  nzNet *net;
  nzGanglion *in, *c1, *c2, *out;
  int len = LEN, len1 = LEN-2, len2 = (LEN-2-4)/2+1, k3 = 3, k4 = 4, s2 = 2;
  int i, k, type, correct;
  double u[LEN];

  zRandInit();
  net = nzNetAlloc( "cnn" );
  in = nzNetAddInput( net, "signal", 1, 1, &len );                /* 1 channel x LEN */
  c1 = nzNetAddGanglion( net, "c1", 4, 1, &len1, "relu" );        /* 4 channels */
  c2 = nzNetAddGanglion( net, "c2", 4, 1, &len2, "relu" );        /* 4 channels, stride 2 */
  out = nzNetAddGanglion( net, "class", 2, 0, NULL, "softmax" );
  nzNetConnectGangliaConv( net, in, c1, 0, &k3, NULL, NULL, NULL, NULL, NULL );
  nzNetConnectGangliaConv( net, c1, c2, 0, &k4, &s2, NULL, NULL, NULL, NULL );
  nzNetConnectGanglia( net, c2, out, 0, NULL, false, NULL, NULL );      /* fully connected */
  nzNetConnectGanglia( net, nzNetBias(net), out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "crossentropy", NULL );
  nzNetTrainer(net)->rate = 0.003;
  for( k=0; k<20000; k++ ){
    nzNetRefresh( net );
    type = sample( u );
    for( i=0; i<LEN; i++ ) zTensorElem2NC( nzGanglionY(in), 0, i ) = u[i];
    zTensorElem1NC( nzGanglionTarget(out), 0 ) = type == 0 ? 1 : 0;
    zTensorElem1NC( nzGanglionTarget(out), 1 ) = type == 1 ? 1 : 0;
    nzNetUpdate( net );
    nzNetTrain( net );
  }
  for( correct=0, k=0; k<1000; k++ ){
    nzNetRefresh( net );
    type = sample( u );
    for( i=0; i<LEN; i++ ) zTensorElem2NC( nzGanglionY(in), 0, i ) = u[i];
    nzNetUpdate( net );
    if( ( zTensorElem1NC( nzGanglionY(out), 0 ) > 0.5 ? 0 : 1 ) == type ) correct++;
  }
  printf( "accuracy: %g %%\n", correct / 10.0 );
  nzNetFree( net );
  return EXIT_SUCCESS;
}
