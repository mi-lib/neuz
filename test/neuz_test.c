#include <neuz/neuz.h>

#define TOL 1.0e-6

/* output functions and dynamics */

void assert_func(void)
{
  const char *name[] = { "identity", "sigmoid", "tanh", "relu", "leakyrelu", "softplus", "softmax", NULL };
  int i;
  bool result = true;

  for( i=0; name[i]; i++ )
    if( !nzFuncDotTest( nzFuncQuery( name[i] ), NULL, 5, TOL ) ){
      eprintf( "  failed: %s\n", name[i] );
      result = false;
    }
  zAssert( nzFuncDotTest, result );
}

void assert_dyn(void)
{
  const char *name[] = { "leaky", "matsuoka", "fhn", "hh", NULL };
  double dt[] = { 0.3, 0.01, 0.2, 0.05 };
  int i;
  bool result = true;

  for( i=0; name[i]; i++ )
    if( !nzDynDotTest( nzDynQuery( name[i] ), NULL, dt[i], TOL ) ){
      eprintf( "  failed: %s\n", name[i] );
      result = false;
    }
  zAssert( nzDynDotTest, result );
}

/* random inputs and targets for gradient checks */

typedef struct{
  nzGanglion *in, *out;
  double u[20][4], t[20][4];
} seq_t;

void seq_init(seq_t *seq)
{
  int i, j;

  for( i=0; i<20; i++ )
    for( j=0; j<4; j++ ){
      seq->u[i][j] = zRandF( -1, 1 );
      seq->t[i][j] = zRandF( -0.5, 0.5 );
    }
}

void seq_set(nzNet *net, int k, void *data)
{
  seq_t *seq = (seq_t *)data;
  int i, j, p, n;

  n = zTensorElemNum( seq->in->y );
  for( j=0, i=0; i<zTensorRowNum(seq->in->y); i++ )
    for( p=0; p<zTensorRowLen(seq->in->y); p++, j++ ) zTensorRowBufNC(seq->in->y,i)[p] = seq->u[k][j%4] * ( 1 + j/4 );
  n = zTensorElemNum( seq->out->target );
  for( j=0, i=0; i<zTensorRowNum(seq->out->target); i++ )
    for( p=0; p<zTensorRowLen(seq->out->target); p++, j++ ) zTensorRowBufNC(seq->out->target,i)[p] = seq->t[k][j%4];
  (void)n;
}

void assert_gradcheck_mlp(void)
{
  nzNet *net;
  nzGanglion *h1, *h2;
  seq_t seq;
  double err;

  seq_init( &seq );
  net = nzNetAlloc( "mlp" );
  seq.in = nzNetAddInput( net, "in", 3, 0, NULL );
  h1 = nzNetAddGanglion( net, "h1", 4, 0, NULL, "tanh" );
  h2 = nzNetAddGanglion( net, "h2", 3, 0, NULL, "sigmoid" );
  seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetAddNerve( net, seq.in, h1, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), h1, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h1, h2, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), h2, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h2, seq.out, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, seq.in, seq.out, 0, NULL, false, NULL, NULL ); /* skip connection */
  nzNetSetLoss( net, seq.out, "squared", NULL );
  zAssert( nzNetGradCheck (MLP), nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err ) );
  nzNetFree( net );
}

void assert_gradcheck_rnn(void)
{
  nzNet *net;
  nzGanglion *h, *r, *s;
  nzNerve *n1;
  seq_t seq;
  double err;
  bool result;

  seq_init( &seq );
  net = nzNetAlloc( "rnn" );
  seq.in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  r = nzNetAddGanglion( net, "r", 3, 0, NULL, "identity" );
  s = nzNetAddGanglion( net, "s", 3, 0, NULL, "tanh" );
  seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetSetDyn( net, r, "leaky", NULL );
  nzNetSetDT( net, 0.4 );
  nzNetAddNerve( net, seq.in, h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, h, 1, NULL, false, NULL, NULL );         /* recurrence through a delay */
  nzNetAddNerve( net, seq.in, h, 2, NULL, false, NULL, NULL );     /* delayed input */
  nzNetAddNerve( net, h, r, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, r, r, 0, NULL, false, NULL, NULL );         /* loop through dynamics */
  nzNetAddNerve( net, r, s, 0, NULL, false, NULL, NULL );
  n1 = nzNetAddNerve( net, s, seq.out, 0, NULL, false, NULL, "w_out" );
  nzNetAddNerve( net, h, seq.out, 1, NULL, false, NULL, NULL );
  nzNetAddNerve( net, seq.out, s, 1, n1->syn, true, NULL, NULL ); /* shared and transposed */
  nzNetSetLoss( net, seq.out, "huber", NULL );
  result = nzNetGradCheck( net, 6, seq_set, &seq, TOL, &err );
  if( !result ) eprintf( "  maxerr = %g\n", err );
  zAssert( nzNetGradCheck (RNN with delays, dynamics and a shared synapse), result );
  /* an algebraic loop is rejected */
  zAssert( nzNetAddNerve (algebraic loop), nzNetAddNerve( net, seq.out, s, 0, NULL, false, NULL, NULL ) == NULL &&
    nzNetAddNerve( net, seq.out, h, 0, NULL, false, NULL, NULL ) != NULL );
  nzNetFree( net );
}

void assert_gradcheck_dyn(void)
{
  const char *name[] = { "matsuoka", "fhn", "hh", NULL };
  double dt[] = { 0.02, 0.5, 0.1 };
  nzNet *net;
  nzGanglion *g;
  seq_t seq;
  double err;
  int i;
  bool result = true;

  for( i=0; name[i]; i++ ){
    seq_init( &seq );
    net = nzNetAlloc( "dyn" );
    seq.in = nzNetAddInput( net, "in", 2, 0, NULL );
    g = nzNetAddGanglion( net, "g", 3, 0, NULL, "tanh" );
    seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
    nzNetSetDyn( net, g, name[i], NULL );
    if( strcmp( name[i], "hh" ) == 0 ) nzNetSetFunc( net, g, "sigmoid", NULL );
    nzNetSetDT( net, dt[i] );
    nzNetAddNerve( net, seq.in, g, 0, NULL, false, NULL, NULL );
    nzNetAddNerve( net, g, g, 0, NULL, false, NULL, NULL );
    nzNetAddNerve( net, g, seq.out, 0, NULL, false, NULL, NULL );
    nzNetSetLoss( net, seq.out, "squared", NULL );
    if( !nzNetGradCheck( net, 5, seq_set, &seq, 1.0e-5, &err ) ){
      eprintf( "  failed: %s (%g)\n", name[i], err );
      result = false;
    }
    nzNetFree( net );
  }
  zAssert( nzNetGradCheck (dynamics), result );
}

void assert_gradcheck_softmax(void)
{
  nzNet *net;
  nzGanglion *h;
  seq_t seq;
  double err;
  int i;

  seq_init( &seq );
  for( i=0; i<20; i++ ){
    seq.t[i][0] = 0.2; seq.t[i][1] = 0.5; seq.t[i][2] = 0.3; seq.t[i][3] = 0.2;
  }
  net = nzNetAlloc( "softmax" );
  seq.in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "softplus" );
  seq.out = nzNetAddGanglion( net, "out", 3, 0, NULL, "softmax" );
  nzNetAddNerve( net, seq.in, h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, seq.out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, seq.out, "crossentropy", NULL );
  zAssert( nzNetGradCheck (softmax + cross entropy), nzNetGradCheck( net, 2, seq_set, &seq, TOL, &err ) );
  nzNetFree( net );
}

/* XOR */

void assert_xor(void)
{
  double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };
  nzNet *net;
  nzGanglion *in, *h, *out;
  int i, k;
  double l;

  net = nzNetAlloc( "xor" );
  in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 8, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "sigmoid" );
  nzNetAddNerve( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetOpt(net)->rate = 0.05;
  for( k=0; k<3000; k++ ){ /* batch learning */
    for( i=0; i<4; i++ ){
      nzNetRefresh( net );
      zTensorElem1NC( in->y, 0 ) = u[i][0];
      zTensorElem1NC( in->y, 1 ) = u[i][1];
      zTensorElem1NC( out->target, 0 ) = t[i];
      nzNetUpdate( net );
      nzNetBackward( net );
    }
    nzNetApplyGrad( net );
  }
  for( l=0, i=0; i<4; i++ ){
    nzNetRefresh( net );
    zTensorElem1NC( in->y, 0 ) = u[i][0];
    zTensorElem1NC( in->y, 1 ) = u[i][1];
    zTensorElem1NC( out->target, 0 ) = t[i];
    nzNetUpdate( net );
    l += nzNetLoss( net );
  }
  zAssert( XOR learning, l < 1.0e-3 );
  nzNetFree( net );
}

/* I/O */

nzNet *io_net(void)
{
  nzNet *net;
  nzGanglion *in, *img, *c, *h, *out, *ro;
  nzNerve *n1;
  int sp[] = { 6, 5 }, ks[] = { 3, 2 }, st[] = { 1, 2 }, pd[] = { 0, 1 }, sp2[] = { 4, 3 };
  int i, id;

  net = nzNetAlloc( "io" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  img = nzNetAddInput( net, "img", 2, 2, sp );
  c = nzNetAddGanglion( net, "c", 3, 2, sp2, "relu" );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  ro = nzNetAddGanglion( net, "ro", 2, 0, NULL, "identity" );
  nzNetSetDyn( net, h, "leaky", NULL );
  nzNetSetDT( net, 0.3 );
  nzNetSetBPTT( net, 2, 3 );
  nzNetSetOptType( net, NZ_OPT_ADAM );
  nzNetAddConvNerve( net, img, c, 0, ks, st, pd, NULL, "conv", NULL );
  nzNetAddNerve( net, c, h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, in, h, 1, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, h, 0, NULL, false, NULL, NULL );
  n1 = nzNetAddNerve( net, h, out, 0, NULL, false, "hout", "w_out" );
  nzNetAddNerve( net, out, h, 2, n1->syn, true, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), out, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, ro, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "huber", NULL );
  nzNetSetLossWeight( net, out );
  zTensorElem1NC( nzGanglionLossWeight(out), 1 ) = 0.5;
  nzNetSetLoss( net, ro, "squared", NULL );
  nzNetSetRLS( net, ro, 0.99, 0.1 );
  nzSynapseSetRateScale( n1->syn, 0.5 );
  /* structural changes */
  nzGanglionReserve( net, h, 8 );
  id = nzGanglionInsertNeuron( net, h, 1 );
  nzGanglionAddNeuron( net, h );
  nzGanglionDeleteNeuron( net, h, 0 );
  nzGanglionDisableNeuron( h, id );
  /* some learning */
  for( i=0; i<5; i++ ){
    zTensorRandUniform( in->y, -1, 1 );
    zTensorRandUniform( img->y, -1, 1 );
    zTensorRandUniform( out->target, -1, 1 );
    zTensorRandUniform( ro->target, -1, 1 );
    nzNetUpdate( net );
    nzNetAdapt( net );
  }
  return net;
}

nzNerve *io_find_nerve(nzNet *net, const char *src, const char *dst)
{
  int i;

  for( i=0; i<nzNetNerveNum(net); i++ )
    if( strcmp( zName(nzNetNerve(net,i)->src), src ) == 0 && strcmp( zName(nzNetNerve(net,i)->dst), dst ) == 0 )
      return nzNetNerve(net,i);
  return NULL;
}

/* run two networks with the same inputs and compare the outputs. */
bool io_run_cmp(nzNet *n1, nzNet *n2, int step)
{
  const char *src[] = { "in", "img", NULL }, *dst[] = { "out", "ro", "c", NULL };
  nzGanglion *g1, *g2;
  int i, k;

  /* the history is not saved */
  nzNetRefresh( n1 );
  nzNetRefresh( n2 );
  for( k=0; k<step; k++ ){
    for( i=0; src[i]; i++ ){
      g1 = nzNetFindGanglion( n1, src[i] );
      g2 = nzNetFindGanglion( n2, src[i] );
      zTensorRandUniform( nzGanglionY(g1), -1, 1 );
      zTensorCopy( nzGanglionY(g1), nzGanglionY(g2) );
    }
    nzNetUpdate( n1 );
    nzNetUpdate( n2 );
    for( i=0; dst[i]; i++ ){
      g1 = nzNetFindGanglion( n1, dst[i] );
      g2 = nzNetFindGanglion( n2, dst[i] );
      if( !zTensorEqual( nzGanglionY(g1), nzGanglionY(g2), 0 ) ) return false;
    }
  }
  return true;
}

bool io_file_cmp(const char *f1, const char *f2)
{
  FILE *fp1, *fp2;
  int c1, c2;

  if( !( fp1 = fopen( f1, "r" ) ) ) return false;
  if( !( fp2 = fopen( f2, "r" ) ) ){
    fclose( fp1 );
    return false;
  }
  do{
    c1 = fgetc( fp1 );
    c2 = fgetc( fp2 );
  } while( c1 == c2 && c1 != EOF );
  fclose( fp1 );
  fclose( fp2 );
  return c1 == c2;
}

#define IO_ZTK1 "neuz_test_io1.ztk"
#define IO_ZTK2 "neuz_test_io2.ztk"
#define IO_ZTK3 "neuz_test_io3.ztk"
#define IO_ZBD  "neuz_test_io.zbd"

void assert_io(void)
{
  nzNet *net, *n1, *n2, *n3;
  FILE *fp;
  bool result;

  net = io_net();
  zAssert( nzNetCheck (I/O sample), nzNetCheck( net ) );
  /* ZTK -> ZBD -> ZTK */
  nzNetWriteZTK( net, IO_ZTK1, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  n1 = nzNetReadZTK( IO_ZTK1 );
  zAssert( nzNetReadZTK (capacity), n1 && nzGanglionNeuronCapacity( nzNetFindGanglion( n1, "h" ) ) == 8 );
  /* capacities are not saved in a binary file */
  nzGanglionShrink( n1, nzNetFindGanglion( n1, "h" ) );
  nzNetWriteZTK( n1, IO_ZTK1, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  result = nzNetWriteZBD( n1, IO_ZBD, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  n2 = result ? nzNetReadZBD( IO_ZBD ) : NULL;
  result = n2 && nzNetWriteZTK( n2, IO_ZTK2, NZ_SAVE_LEARNING | NZ_SAVE_STATE ) && io_file_cmp( IO_ZTK1, IO_ZTK2 );
  zAssert( nzNetReadZTK + nzNetWriteZBD + nzNetReadZBD (round trip), result );
  /* the same behavior */
  n3 = nzNetClone( net );
  zAssert( nzNetClone, n3 &&
    zTensorEqual( nzGanglionX(nzNetFindGanglion(net,"h")), nzGanglionX(nzNetFindGanglion(n3,"h")), 0 ) &&
    io_run_cmp( net, n3, 5 ) );
  zAssert( nzNetReadZTK (behavior), n1 && io_run_cmp( net, n1, 5 ) );
  zAssert( nzNetReadZBD (behavior), n2 && io_run_cmp( n1, n2, 5 ) );
  nzNetFree( n1 );
  nzNetFree( n2 );
  nzNetFree( n3 );
  /* override */
  fp = fopen( IO_ZTK3, "w" );
  fprintf( fp, "[neuz::net]\nzbd: %s\nrate: 0.25\n\n", IO_ZBD );
  fprintf( fp, "[neuz::ganglion]\nname: extra\nsize: 2\nfunc: sigmoid\n\n" );
  fprintf( fp, "[neuz::ganglion]\nname: h\nsize: 5\ncapacity: 10\n\n" );
  fprintf( fp, "[neuz::synapse]\nname: ro<-h\nvalue: 2 (2, 5) { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }\n\n" );
  fprintf( fp, "[neuz::nerve]\nfrom: h\nto: extra\n\n" );
  fclose( fp );
  n1 = nzNetReadZTK( IO_ZTK3 );
  result = n1 && nzNetOpt(n1)->rate == 0.25 && nzNetFindGanglion( n1, "extra" ) &&
    nzGanglionNeuronCapacity( nzNetFindGanglion( n1, "h" ) ) == 10 &&
    nzNetNerveNum(n1) == nzNetNerveNum(net) + 1 &&
    zTensorElem2NC( nzSynapseW(io_find_nerve( n1, "h", "ro" )->syn), 1, 4 ) == 10 &&
    nzNetCheck( n1 );
  zAssert( nzNetReadZTK (override of a binary file), result );
  nzNetFree( n1 );
  /* inconsistent override */
  fp = fopen( IO_ZTK3, "w" );
  fprintf( fp, "[neuz::net]\nzbd: %s\n\n[neuz::ganglion]\nname: h\nsize: 7\n\n", IO_ZBD );
  fclose( fp );
  eprintf( "(an error message is expected)\n" );
  zAssert( nzNetReadZTK (inconsistent override), !( n1 = nzNetReadZTK( IO_ZTK3 ) ) );
  nzNetFree( net );
  remove( IO_ZTK1 );
  remove( IO_ZTK2 );
  remove( IO_ZTK3 );
  remove( IO_ZBD );
}

/* structural change */

nzNet *struct_net(nzGanglion **in, nzGanglion **h, nzGanglion **out)
{
  nzNet *net;
  nzNerve *n1;

  net = nzNetAlloc( "struct" );
  *in = nzNetAddInput( net, "in", 3, 0, NULL );
  *h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  *out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetAddNerve( net, *in, *h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), *h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, *h, *h, 1, NULL, false, NULL, NULL );
  n1 = nzNetAddNerve( net, *h, *out, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, *out, *h, 1, n1->syn, true, NULL, NULL );
  nzNetSetLoss( net, *out, "squared", NULL );
  return net;
}

/* run a network for a fixed sequence of inputs and store the last output. */
void struct_run(nzNet *net, nzGanglion *in, nzGanglion *out, double y[2])
{
  int k;

  nzNetRefresh( net );
  for( k=0; k<4; k++ ){
    zTensorElem1NC( nzGanglionY(in), 0 ) = sin( k );
    zTensorElem1NC( nzGanglionY(in), 1 ) = cos( k );
    zTensorElem1NC( nzGanglionY(in), 2 ) = 0.1 * k;
    nzNetUpdate( net );
  }
  y[0] = zTensorElem1NC( nzGanglionY(out), 0 );
  y[1] = zTensorElem1NC( nzGanglionY(out), 1 );
}

void assert_struct(void)
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  double y0[2], y1[2], err;
  int id, n, cap;
  bool result;
  seq_t seq;

  net = struct_net( &in, &h, &out );
  struct_run( net, in, out, y0 );
  id = nzGanglionInsertNeuron( net, h, 2 );
  struct_run( net, in, out, y1 );
  zAssert( nzGanglionInsertNeuron (output unchanged), id == 4 && nzGanglionNeuronNum(h) == 5 &&
    nzGanglionNeuronID(h,2) == 4 && y0[0] == y1[0] && y0[1] == y1[1] );
  nzGanglionDisableNeuron( h, 1 );
  struct_run( net, in, out, y0 );
  nzGanglionDeleteNeuron( net, h, 1 );
  struct_run( net, in, out, y1 );
  zAssert( nzGanglionDeleteNeuron (output of a disabled neuron), nzGanglionNeuronNum(h) == 4 &&
    nzGanglionNeuronPos(h,1) < 0 && zIsTiny( y0[0] - y1[0] ) && zIsTiny( y0[1] - y1[1] ) );
  /* gradient after structural changes */
  seq_init( &seq );
  seq.in = in; seq.out = out;
  zAssert( nzNetGradCheck (after structural changes), nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err ) );
  /* locked capacity */
  nzNetLockCapacity( net );
  cap = nzGanglionNeuronCapacity( h );
  for( result=true, n=nzGanglionNeuronNum(h); n<cap; n++ )
    if( nzGanglionAddNeuron( net, h ) < 0 ) result = false;
  eprintf( "(error messages are expected)\n" );
  result = result && nzGanglionAddNeuron( net, h ) < 0 && nzGanglionNeuronNum(h) == cap &&
    nzNetCheck( net ) && !nzNetAddNerve( net, in, out, 0, NULL, false, NULL, NULL );
  zAssert( nzNetLockCapacity, result );
  nzNetUnlockCapacity( net );
  result = nzGanglionAddNeuron( net, h ) >= 0 && nzGanglionNeuronCapacity(h) > cap &&
    nzGanglionShrink( net, h ) && nzGanglionNeuronCapacity(h) == nzGanglionNeuronNum(h) && nzNetCheck( net );
  zAssert( nzGanglionReserve + nzGanglionShrink, result );
  nzNetFree( net );
}

/* recursive least squares */

nzNet *rls_net(nzGanglion **in, nzGanglion **res, nzGanglion **ro)
{
  nzNet *net;
  int i;

  net = nzNetAlloc( "esn" );
  *in = nzNetAddInput( net, "in", 2, 0, NULL );
  *res = nzNetAddGanglion( net, "res", 6, 0, NULL, "tanh" );
  *ro = nzNetAddGanglion( net, "ro", 2, 0, NULL, "identity" );
  nzNetAddNerve( net, *in, *res, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, *res, *res, 1, NULL, false, NULL, NULL );
  nzNetAddNerve( net, *res, *ro, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), *ro, 0, NULL, false, NULL, NULL );
  for( i=0; i<2; i++ ) nzSynapseSetRateScale( nzNetSynapse(net,i), 0 ); /* fixed reservoir */
  nzNetSetLoss( net, *ro, "squared", NULL );
  nzNetSetRLS( net, *ro, 1.0, 0.01 );
  return net;
}

/* inverse of the inverse correlation matrix of an RLS learner. */
zMat rls_corr(nzGanglion *g)
{
  zMat p, r;
  int n, i, j;

  n = zTensorShape( g->rls->P, 0 );
  p = zMatAllocSqr( n );
  r = zMatAllocSqr( n );
  for( i=0; i<n; i++ )
    for( j=0; j<n; j++ ) zMatSetElemNC( p, i, j, zTensorElem2NC( g->rls->P, i, j ) );
  zMatInv( p, r );
  zMatFree( p );
  return r;
}

void assert_rls(void)
{
  nzNet *net;
  nzGanglion *in, *res, *ro;
  double wt[2][7], phi[7], R[7][7], b[7][2], e, delta = 0.01;
  zTensor w, wb;
  zMat r0, r1;
  int k, i, j, q, ok;
  bool result;

  net = rls_net( &in, &res, &ro );
  w = nzSynapseW( nzNetSynapse(net,2) );
  wb = nzSynapseW( nzNetSynapse(net,3) );
  /* the RLS solution equals the regularized least-squares solution
   * w = ( delta I + sum phi phi^T )^-1 ( delta w0 + sum phi t^T ) */
  for( i=0; i<7; i++ ){
    for( j=0; j<7; j++ ) R[i][j] = i == j ? delta : 0;
    for( q=0; q<2; q++ ) b[i][q] = delta * ( i < 6 ? zTensorElem2NC( w, q, i ) : zTensorElem2NC( wb, q, 0 ) );
  }
  for( i=0; i<2; i++ )
    for( j=0; j<7; j++ ) wt[i][j] = zRandF( -1, 1 );
  for( k=0; k<100; k++ ){
    zTensorElem1NC( nzGanglionY(in), 0 ) = sin( 0.3 * k );
    zTensorElem1NC( nzGanglionY(in), 1 ) = zRandF( -1, 1 );
    nzNetUpdate( net );
    for( j=0; j<6; j++ ) phi[j] = zTensorElem1NC( nzGanglionY(res), j );
    phi[6] = 1;
    for( i=0; i<2; i++ ){ /* target: a linear function of the reservoir with noise */
      for( e=zRandF(-0.1,0.1), j=0; j<7; j++ ) e += wt[i][j] * phi[j];
      zTensorElem1NC( nzGanglionTarget(ro), i ) = e;
      for( j=0; j<7; j++ ) b[j][i] += phi[j] * e;
    }
    for( i=0; i<7; i++ )
      for( j=0; j<7; j++ ) R[i][j] += phi[i] * phi[j];
    nzNetAdapt( net );
  }
  r0 = zMatAllocSqr( 7 );
  r1 = zMatAllocSqr( 7 );
  for( i=0; i<7; i++ )
    for( j=0; j<7; j++ ) zMatSetElemNC( r0, i, j, R[i][j] );
  zMatInv( r0, r1 );
  for( ok=1, q=0; q<2; q++ )
    for( i=0; i<7; i++ ){
      for( e=0, j=0; j<7; j++ ) e += zMatElemNC(r1,i,j) * b[j][q];
      if( fabs( e - ( i < 6 ? zTensorElem2NC( w, q, i ) : zTensorElem2NC( wb, q, 0 ) ) ) > 1.0e-8 * ( 1 + fabs( e ) ) ) ok = 0;
    }
  zAssert( nzNetUpdateRLS (regularized least squares), ok );
  zMatFree( r0 );
  zMatFree( r1 );
  /* deletion: the Schur complement equals the inverse of the reduced correlation matrix */
  r0 = rls_corr( ro );
  nzGanglionDeleteNeuron( net, res, 2 );
  r1 = rls_corr( ro );
  for( ok=1, i=0; i<6; i++ )
    for( j=0; j<6; j++ )
      if( fabs( zMatElemNC(r1,i,j) - zMatElemNC(r0,i<2?i:i+1,j<2?j:j+1) ) > 1.0e-6 * ( 1 + fabs( zMatElemNC(r0,i<2?i:i+1,j<2?j:j+1) ) ) ) ok = 0;
  zAssert( nzGanglionDeleteNeuron (RLS), ok );
  zMatFree( r0 );
  zMatFree( r1 );
  /* insertion: the correlation matrix is extended by delta */
  nzGanglionInsertNeuron( net, res, 1 );
  result = zTensorShape(ro->rls->P,0) == 7 && zTensorElem2NC(ro->rls->P,1,1) == 1.0 / 0.01;
  for( i=0; i<7; i++ )
    if( i != 1 && ( zTensorElem2NC(ro->rls->P,1,i) != 0 || zTensorElem2NC(ro->rls->P,i,1) != 0 ) ) result = false;
  zAssert( nzGanglionInsertNeuron (RLS), result && nzNetCheck( net ) );
  nzNetFree( net );
}

/* convolution */

void assert_gradcheck_conv(void)
{
  nzNet *net;
  nzGanglion *c1, *c2;
  int sp[] = { 6, 5 }, ks[] = { 3, 2 }, st[] = { 1, 2 }, pd[] = { 0, 1 }, sp2[] = { 4, 3 };
  seq_t seq;
  double err;

  seq_init( &seq );
  net = nzNetAlloc( "cnn" );
  seq.in = nzNetAddInput( net, "img", 2, 2, sp );
  c1 = nzNetAddGanglion( net, "c1", 3, 2, sp2, "tanh" );
  c2 = nzNetAddGanglion( net, "c2", 2, 2, sp2, "softplus" );
  seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetAddConvNerve( net, seq.in, c1, 0, ks, st, pd, NULL, NULL, NULL );
  nzNetAddNerve( net, c1, c2, 0, NULL, false, NULL, NULL ); /* pointwise */
  nzNetAddConvNerve( net, c2, c1, 1, NULL, NULL, NULL, NULL, NULL, NULL ); /* recurrent 1x1 convolution */
  nzNetAddNerve( net, c2, seq.out, 0, NULL, false, NULL, NULL ); /* fully connected */
  nzNetAddNerve( net, nzNetBias(net), seq.out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, seq.out, "squared", NULL );
  zAssert( nzNetGradCheck (convolution), nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err ) );
  nzNetFree( net );
}

/* Jacobian */

void assert_jacobian(void)
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  zMat jac;
  double u[3] = { 0.3, -0.2, 0.5 }, y0[2], d = 1.0e-6;
  int i, j;
  bool result = true;

  net = nzNetAlloc( "jac" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "sigmoid" );
  nzNetAddNerve( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, h, 1, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, in, out, 0, NULL, false, NULL, NULL );
  jac = zMatAlloc( 2, 3 );
  nzNetRefresh( net );
  for( i=0; i<3; i++ ) zTensorElem1NC( nzGanglionY(in), i ) = u[i];
  nzNetUpdate( net );
  for( j=0; j<2; j++ ) y0[j] = zTensorElem1NC( nzGanglionY(out), j );
  nzNetJacobian( net, in, out, jac );
  for( i=0; i<3; i++ ){
    nzNetRefresh( net );
    for( j=0; j<3; j++ ) zTensorElem1NC( nzGanglionY(in), j ) = u[j] + ( i == j ? d : 0 );
    nzNetUpdate( net );
    for( j=0; j<2; j++ )
      if( fabs( ( zTensorElem1NC( nzGanglionY(out), j ) - y0[j] ) / d - zMatElemNC(jac,j,i) ) > 1.0e-5 ) result = false;
  }
  zAssert( nzNetJacobian, result );
  zMatFree( jac );
  nzNetFree( net );
}

/* online learning by truncated BPTT */

double tbptt_run(nzNet *net, nzGanglion *in, nzGanglion *out, int t0, int n, bool adapt)
{
  double l = 0;
  int k;

  for( k=t0; k<t0+n; k++ ){
    zTensorElem1NC( nzGanglionY(in), 0 ) = sin( 0.2 * k );
    nzNetUpdate( net );
    zTensorElem1NC( nzGanglionTarget(out), 0 ) = sin( 0.2 * ( k + 1 ) ); /* one step ahead */
    l += adapt ? nzNetAdapt( net ) : nzNetLoss( net );
  }
  return l / n;
}

void assert_tbptt(void)
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  double l;

  net = nzNetAlloc( "predictor" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  h = nzNetAddGanglion( net, "h", 6, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  nzNetAddNerve( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, in, h, 1, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, h, 1, NULL, false, NULL, NULL );
  nzNetAddNerve( net, nzNetBias(net), h, 0, NULL, false, NULL, NULL );
  nzNetAddNerve( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetBPTT( net, 2, 8 );
  nzNetOpt(net)->rate = 0.003;
  nzNetOpt(net)->clip = 1.0;
  tbptt_run( net, in, out, 0, 19800, true );
  l = tbptt_run( net, in, out, 19800, 200, true );
  /* the mean loss of the zero prediction is 0.25; the loss during adaptation is evaluated, since the
   * learned recurrent network may drift without adaptation */
  zAssert( nzNetAdapt (online truncated BPTT), l < 0.05 );
  nzNetFree( net );
}

/* optimizer */

void assert_opt(void)
{
  nzOpt opt;
  nzNet *net;
  nzGanglion *in, *out;
  zTensor w;
  double w0[2], dw;
  bool result;

  nzOptInit( &opt );
  opt.rate = 0.1; opt.step = 11; /* the 11th update */
  opt.sched = NZ_SCHED_INV; opt.sched_prm[0] = 0.5;
  result = zIsTiny( nzOptRate( &opt ) - 0.1 / 6 );
  opt.sched = NZ_SCHED_STEP; opt.sched_prm[0] = 0.5; opt.sched_prm[1] = 4;
  result = result && zIsTiny( nzOptRate( &opt ) - 0.1 * 0.25 );
  opt.sched = NZ_SCHED_EXP; opt.sched_prm[0] = 0.1;
  result = result && zIsTiny( nzOptRate( &opt ) - 0.1 * exp( -1 ) );
  zAssert( nzOptRate (schedules), result );
  /* clipping: the step of SGD has the length rate x clip */
  net = nzNetAlloc( "clip" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetAddNerve( net, in, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetOptType( net, NZ_OPT_SGD );
  nzNetOpt(net)->rate = 0.1;
  nzNetOpt(net)->clip = 0.5;
  w = nzSynapseW( nzNetSynapse(net,0) );
  w0[0] = zTensorElem2NC( w, 0, 0 ); w0[1] = zTensorElem2NC( w, 1, 0 );
  zTensorElem1NC( nzGanglionY(in), 0 ) = 1;
  zTensorElem1NC( nzGanglionTarget(out), 0 ) = 100;
  zTensorElem1NC( nzGanglionTarget(out), 1 ) = -100;
  nzNetUpdate( net );
  nzNetBackward( net );
  nzNetApplyGrad( net );
  dw = sqrt( zSqr( zTensorElem2NC( w, 0, 0 ) - w0[0] ) + zSqr( zTensorElem2NC( w, 1, 0 ) - w0[1] ) );
  zAssert( nzNetApplyGrad (clipping), zIsTiny( dw - 0.05 ) );
  nzNetFree( net );
}

int main(int argc, char *argv[])
{
  zRandInit();
  assert_func();
  assert_dyn();
  assert_gradcheck_mlp();
  assert_gradcheck_rnn();
  assert_gradcheck_dyn();
  assert_gradcheck_softmax();
  assert_xor();
  assert_io();
  assert_struct();
  assert_rls();
  assert_gradcheck_conv();
  assert_jacobian();
  assert_tbptt();
  assert_opt();
  return EXIT_SUCCESS;
}
