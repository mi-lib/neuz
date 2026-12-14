/* learning of XOR with the methods of C++. */
#include <neuz/neuz.h>

int main(int argc, char *argv[])
{
  nzNet net, net2;
  nzGanglion *in, *h, *out;
  double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };
  int i, k;

  zRandInit();
  in = net.addInput( "in", 2 );
  h = net.addGanglion( "h", 8, "tanh" );
  out = net.addGanglion( "out", 1, "sigmoid" );
  net.connectGanglia( in, h );
  net.connectGanglia( h, out );
  net.setLoss( out, "squared" );
  net.getTrainer()->rate = 0.05;
  for( k=0; k<3000; k++ ){
    for( i=0; i<4; i++ ){
      net.refresh();
      zTensorElem1NC( in->y, 0 ) = u[i][0];
      zTensorElem1NC( in->y, 1 ) = u[i][1];
      zTensorElem1NC( out->target, 0 ) = t[i];
      net.update();
      net.backward();
    }
    net.trainOnce();
  }
  for( i=0; i<4; i++ ){
    net.refresh();
    zTensorElem1NC( in->y, 0 ) = u[i][0];
    zTensorElem1NC( in->y, 1 ) = u[i][1];
    net.update();
    printf( "%g xor %g -> %g\n", u[i][0], u[i][1], zTensorElem1NC( out->y, 0 ) );
  }
  /* a deep copy, destroyed by the destructor */
  if( !net.clone( net2 ) ) return 1;
  printf( "ganglia: %d, nerves: %d, synapses: %d, bias of h: %s\n",
    net2.getGanglionNum(), net2.getNerveNum(), net2.getSynapseNum(), net2.findGanglion( "h" )->bias() ? "yes" : "no" );
  return 0;
}
