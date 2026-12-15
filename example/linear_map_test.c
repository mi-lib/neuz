/* learning of a linear map y = A x by a network with a hidden ganglion of ReLU.
 * A linear map is represented by ReLU as x = relu(x) - relu(-x), while the output ganglion has to be
 * linear (identity), since the outputs of ReLU are not negative. Six hidden neurons for relu(x) and
 * relu(-x) are enough in theory, but more neurons make the learning robust against dead neurons, which
 * output zero for all inputs. The learning rate decays as r0 / ( 1 + a k ) for the convergence under
 * the noise of minibatches. The Jacobian matrix of the learned network is compared with A. */
#include <neuz/neuz.h>

#define N_HIDDEN 12
#define N_TRAIN  20000
#define N_BATCH  10
#define N_TEST   100

/* set a random input x and the target A x, and compute the outputs. */
double net_update(nzNet *net, nzGanglion *in, nzGanglion *out, zMat a, zVec x, zVec y)
{
  zVecRandUniform( x, -1, 1 );
  zMulMatVec( a, x, y );
  nzGanglionSetY( in, x );
  nzGanglionSetTarget( out, y );
  nzNetUpdate( net ); /* no refresh is needed, since the network has no memory */
  return nzNetLoss( net );
}

int main(int argc, char *argv[])
{
  nzNet net;
  nzGanglion *in, *hidden, *out;
  zMat a, jac;
  zVec x, y;
  double loss;
  int i, j;

  zRandInit();
  a = zMatAllocSqr( 3 );
  jac = zMatAllocSqr( 3 );
  x = zVecAlloc( 3 );
  y = zVecAlloc( 3 );
  if( !a || !jac || !x || !y ) goto TERMINATE;
  zMatRandUniform( a, -1, 1 );
  /* network */
  nzNetInit( &net );
  zNameSet( &net, "linear_map" );
  in = nzNetAddInput( &net, "in", 3, 0, NULL );
  hidden = nzNetAddGanglion( &net, "hidden", N_HIDDEN, 0, NULL, "relu" );
  out = nzNetAddGanglion( &net, "out", 3, 0, NULL, "identity" );
  nzNetConnectGanglia( &net, in, hidden, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( &net, hidden, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( &net, out, "squared", NULL );
  nzNetTrainer(&net)->rate = 0.01;
  nzNetTrainer(&net)->sched = NZ_TRAIN_SCHED_INV;
  nzNetTrainer(&net)->sched_prm[0] = 0.002;
  /* train with minibatches of random inputs */
  for( i=0; i<N_TRAIN; i++ ){
    for( loss=0, j=0; j<N_BATCH; j++ ){
      net_update( &net, in, out, a, x, y );
      loss += nzNetAccumGrad( &net );
    }
    nzNetTrainOnce( &net );
    if( i % 2000 == 0 ) printf( "%d: loss = %g\n", i, loss / N_BATCH );
  }
  /* test */
  for( loss=0, i=0; i<N_TEST; i++ )
    loss += net_update( &net, in, out, a, x, y );
  printf( "mean loss of %d tests = %g\n", N_TEST, loss / N_TEST );
  printf( "A =\n" ); zMatPrint( a );
  printf( "Jacobian matrix at the last test input =\n" ); zMatPrint( nzNetJacobian( &net, in, out, jac ) );
  nzNetDestroy( &net );
 TERMINATE:
  zMatFreeAtOnce( 2, a, jac );
  zVecFreeAtOnce( 2, x, y );
  return EXIT_SUCCESS;
}
