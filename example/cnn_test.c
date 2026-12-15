/* a one-dimensional convolutional network that tells a rectangular pulse from a triangular one at a
 * random position in a signal. */
#include <neuz/neuz.h>

#define LEN 32
#define PULSE_WIDTH 10
#define TRAINING_RUN   2000
#define VALIDATION_RUN 1000

/* a signal with a pulse of width PULSE_WIDTH at a random position and noise. */
int sample(double *u)
{
  int i, p, type;

  type = zRandI( 0, 1 );
  p = zRandI( 0, LEN-PULSE_WIDTH );
  for( i=0; i<LEN; i++ ) u[i] = zRandF( -0.05, 0.05 );
  for( i=0; i<PULSE_WIDTH; i++ )
    u[p+i] += type == 0 ? 1 : 1 - fabs( i - 0.5*(PULSE_WIDTH-1) ) / ( 0.5*PULSE_WIDTH );
  return type;
}

int main(int argc, char *argv[])
{
  nzNet net;
  nzGanglion *in, *c1, *c2, *out;
  int len = LEN, k3 = 3, k4 = 4, s2 = 2;
  int i, k, type, correct;
  double u[LEN];

  zRandInit();
  nzNetInit( &net );
  zNameSet( &net, "cnn" );
  in = nzNetAddInput( &net, "signal", 1, 1, &len );                /* 1 channel x LEN */
  c1 = nzNetAddGanglionConv( &net, "c1", 4, in, &k3, NULL, NULL, "relu" ); /* 4 channels, kernel 3 */
  c2 = nzNetAddGanglionConv( &net, "c2", 4, c1, &k4, &s2, NULL, "relu" ); /* 4 channels, kernel 4, stride 2 */
  out = nzNetAddGanglion( &net, "class", 2, 0, NULL, "softmax" );
  nzNetConnectGanglia( &net, c2, out, 0, NULL, false, NULL, NULL );      /* fully connected */
  nzNetSetLoss( &net, out, "crossentropy", NULL );
  nzNetTrainer(&net)->rate = 0.003;
  for( k=0; k<TRAINING_RUN; k++ ){
    type = sample( u );
    for( i=0; i<LEN; i++ ) nzGanglionSetChannelElem1D( in, 0, i, u[i] );
    nzGanglionSetTargetElem( out, 0, type == 0 ? 1 : 0 );
    nzGanglionSetTargetElem( out, 1, type == 1 ? 1 : 0 );
    nzNetUpdate( &net );
    nzNetTrain( &net );
  }
  for( correct=0, k=0; k<VALIDATION_RUN; k++ ){
    type = sample( u );
    for( i=0; i<LEN; i++ ) nzGanglionSetChannelElem1D( in, 0, i, u[i] );
    nzNetUpdate( &net );
    if( ( nzGanglionYElem( out, 0 ) > 0.5 ? 0 : 1 ) == type ) correct++;
  }
  printf( "accuracy: %g %%\n", correct / 10.0 );
  nzNetDestroy( &net );
  return EXIT_SUCCESS;
}
