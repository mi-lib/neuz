#include <neuz/neuz.h>

#define N_HIDDEN 10
#define N_TRAIN  5000
#define N_BATCH  10
#define N_TEST   100

double net_update(nzNet *net, nzGanglion *in, nzGanglion *out, double theta)
{
  nzGanglionSetYElem( in, 0, theta );
  nzGanglionSetTargetElem( out, 0, sin( theta ) );
  nzGanglionSetTargetElem( out, 1, cos( theta ) );
  nzNetUpdate( net );
  return nzNetLoss( net );
}

int main(int argc, char *argv[])
{
  nzNet net;
  nzGanglion *in, *hidden, *out;
  double theta, loss;
  int i, j;

  zRandInit();
  nzNetInit( &net );
  zNameSet( &net, "sincos" );
  in = nzNetAddInput( &net, "in", 1, 0, NULL );
  hidden = nzNetAddGanglion( &net, "hidden", N_HIDDEN, 0, NULL, "tanh" );
  out = nzNetAddGanglion( &net, "out", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( &net, in, hidden, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( &net, hidden, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( &net, out, "squared", NULL );
  nzNetTrainer(&net)->rate = 0.01;
  /* train with minibatches of random phases */
  for( i=0; i<N_TRAIN; i++ ){
    for( loss=0, j=0; j<N_BATCH; j++ ){
      net_update( &net, in, out, zRandF(-zPI,zPI) );
      loss += nzNetAccumGrad( &net );
    }
    nzNetTrainOnce( &net );
    if( i % 500 == 0 ) eprintf( "%d: loss = %g\n", i, loss / N_BATCH );
  }
  /* test */
  for( i=0; i<=N_TEST; i++ ){
    theta = -zPI + 2 * zPI * i / N_TEST;
    loss = net_update( &net, in, out, theta );
    printf( "%g %g %g %g %g %g\n", theta, sin(theta), cos(theta), nzGanglionYElem(out,0), nzGanglionYElem(out,1), loss );
  }
  nzNetDestroy( &net );
  return EXIT_SUCCESS;
}
