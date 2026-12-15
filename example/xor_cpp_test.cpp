#include <iostream>
#include <neuz/neuz.h>

double net_update(nzNet &net, nzGanglion *in, double i0, double i1, nzGanglion *out, double t)
{
  in->setYElem( 0, i0 );
  in->setYElem( 1, i1 );
  out->setTargetElem( 0, t );
  net.update();
  return net.loss();
}

void net_accum(nzNet &net, nzGanglion *in, const double u[4][2], nzGanglion *out, const double t[4])
{
  for(int i=0; i<4; i++ ){
    net_update( net, in, u[i][0], u[i][1], out, t[i] );
    net.accumGrad();
  }
}

void net_output(nzNet &net, nzGanglion *in, const double u[4][2], nzGanglion *out, const double t[4])
{
  double loss = 0;
  for(int i=0; i<4; i++ ){
    loss += net_update( net, in, u[i][0], u[i][1], out, t[i] );
    std::cout << u[i][0] << " xor " << u[i][1] << " -> " << out->yElem(0) << std::endl;
  }
  std::cout << "loss = " << loss << std::endl;
}

int main(int argc, char *argv[])
{
  nzNet net;
  nzGanglion *in, *hidden, *out;

  zRandInit();
  in = net.addInput( "in", 2 );
  hidden = net.addGanglion( "hidden", 8, "sigmoid" );
  out = net.addGanglion( "out", 1, "sigmoid" );
  net.connectGanglia( in, hidden );
  net.connectGanglia( hidden, out );
  net.setLoss( out, "squared" );
  net.getTrainer()->rate = 0.05;

  double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };
  const int num_train = 3000;
  for(int k=0; k<num_train; k++ ){
    net_accum( net, in, u, out, t );
    net.trainOnce();
  }
  net_output( net, in, u, out, t );
  return 0;
}
