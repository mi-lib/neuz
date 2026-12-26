#include <neuz/neuz.h>

#define TOL 1.0e-6

/* networks on the heap */

nzNet *net_alloc(const char *name)
{
  nzNet *net;

  if( !( net = zAlloc( nzNet, 1 ) ) ) return NULL;
  nzNetInit( net );
  if( name && !zNameSet( net, name ) ) zFree( net );
  return net;
}

void net_free(nzNet *net)
{
  if( !net ) return;
  nzNetDestroy( net );
  zFree( net );
}

nzNet *net_read_ztk(const char *filename)
{
  nzNet *net;

  if( ( net = zAlloc( nzNet, 1 ) ) && !nzNetReadZTK( net, filename ) ) zFree( net );
  return net;
}

nzNet *net_read_zbd(const char *filename)
{
  nzNet *net;

  if( ( net = zAlloc( nzNet, 1 ) ) && !nzNetReadZBD( net, filename ) ) zFree( net );
  return net;
}

nzNet *net_clone(const nzNet *src)
{
  nzNet *net;

  if( ( net = zAlloc( nzNet, 1 ) ) && !nzNetClone( src, net ) ) zFree( net );
  return net;
}

/* output functions and dynamics */

void assert_func(void)
{
  const char *name[] = { "identity", "sigmoid", "tanh", "relu", "leakyrelu", "softplus", "softmax", "layernorm", NULL };
  nzFunc func;
  int i;
  bool result = true;

  for( i=0; name[i]; i++ )
    if( !nzFuncDotTest( nzFuncSet( &func, nzFuncQuery( name[i] ), NULL ), 5, TOL ) ){
      eprintf( "  failed: %s\n", name[i] );
      result = false;
    }
  zAssert( nzFuncDotTest, result );
}

void assert_dyn(void)
{
  const char *name[] = { "leaky", "matsuoka", "fhn", "hh", NULL };
  double dt[] = { 0.3, 0.01, 0.2, 0.05 };
  nzDyn dyn;
  int i;
  bool result = true;

  for( i=0; name[i]; i++ )
    if( !nzDynDotTest( nzDynSet( &dyn, nzDynQuery( name[i] ), NULL ), dt[i], TOL ) ){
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
  net = net_alloc( "mlp" );
  seq.in = nzNetAddInput( net, "in", 3, 0, NULL );
  h1 = nzNetAddGanglion( net, "h1", 4, 0, NULL, "tanh" );
  h2 = nzNetAddGanglion( net, "h2", 3, 0, NULL, "sigmoid" );
  seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, seq.in, h1, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h1, h2, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h2, seq.out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, seq.in, seq.out, 0, NULL, false, NULL, NULL ); /* skip connection */
  nzNetSetLoss( net, seq.out, "squared", NULL );
  zAssert( nzNetGradCheck (MLP), nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err ) );
  net_free( net );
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
  net = net_alloc( "rnn" );
  seq.in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  r = nzNetAddGanglion( net, "r", 3, 0, NULL, "identity" );
  s = nzNetAddGanglion( net, "s", 3, 0, NULL, "tanh" );
  seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetSetDyn( net, r, "leaky", NULL );
  nzNetSetDT( net, 0.4 );
  nzNetConnectGanglia( net, seq.in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, h, 1, NULL, false, NULL, NULL );         /* recurrence through a delay */
  nzNetConnectGanglia( net, seq.in, h, 2, NULL, false, NULL, NULL );     /* delayed input */
  nzNetConnectGanglia( net, h, r, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, r, r, 0, NULL, false, NULL, NULL );         /* loop through dynamics */
  nzNetConnectGanglia( net, r, s, 0, NULL, false, NULL, NULL );
  n1 = nzNetConnectGanglia( net, s, seq.out, 0, NULL, false, NULL, "w_out" );
  nzNetConnectGanglia( net, h, seq.out, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, seq.out, s, 1, n1->syn, true, NULL, NULL ); /* shared and transposed */
  nzNetSetLoss( net, seq.out, "huber", NULL );
  result = nzNetGradCheck( net, 6, seq_set, &seq, TOL, &err );
  if( !result ) eprintf( "  maxerr = %g\n", err );
  zAssert( nzNetGradCheck (RNN with delays, dynamics and a shared synapse), result );
  /* an algebraic loop is rejected */
  zAssert( nzNetConnectGanglia (algebraic loop), nzNetConnectGanglia( net, seq.out, s, 0, NULL, false, NULL, NULL ) == NULL &&
    nzNetConnectGanglia( net, seq.out, h, 0, NULL, false, NULL, NULL ) != NULL );
  net_free( net );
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
    net = net_alloc( "dyn" );
    seq.in = nzNetAddInput( net, "in", 2, 0, NULL );
    g = nzNetAddGanglion( net, "g", 3, 0, NULL, "tanh" );
    seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
    nzNetSetBias( net, g, false ); /* without biases as before, since more weights cross the kink of */
    nzNetSetBias( net, seq.out, false ); /* the Matsuoka oscillator in the finite difference more often */
    nzNetSetDyn( net, g, name[i], NULL );
    if( strcmp( name[i], "hh" ) == 0 ) nzNetSetFunc( net, g, "sigmoid", NULL );
    nzNetSetDT( net, dt[i] );
    nzNetConnectGanglia( net, seq.in, g, 0, NULL, false, NULL, NULL );
    nzNetConnectGanglia( net, g, g, 0, NULL, false, NULL, NULL );
    nzNetConnectGanglia( net, g, seq.out, 0, NULL, false, NULL, NULL );
    nzNetSetLoss( net, seq.out, "squared", NULL );
    if( !nzNetGradCheck( net, 5, seq_set, &seq, 1.0e-5, &err ) ){
      eprintf( "  failed: %s (%g)\n", name[i], err );
      result = false;
    }
    net_free( net );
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
  net = net_alloc( "softmax" );
  seq.in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "softplus" );
  seq.out = nzNetAddGanglion( net, "out", 3, 0, NULL, "softmax" );
  nzNetConnectGanglia( net, seq.in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, seq.out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, seq.out, "crossentropy", NULL );
  zAssert( nzNetGradCheck (softmax + cross entropy), nzNetGradCheck( net, 2, seq_set, &seq, TOL, &err ) );
  net_free( net );
}

/* XOR */

void assert_xor(void)
{
  double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };
  nzNet *net;
  nzGanglion *in, *h, *out;
  int i, k;
  double l;

  net = net_alloc( "xor" );
  in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 8, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "sigmoid" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetTrainer(net)->rate = 0.05;
  for( k=0; k<3000; k++ ){ /* batch learning */
    for( i=0; i<4; i++ ){
      nzNetRefresh( net );
      nzGanglionSetYElem( in, 0, u[i][0] );
      nzGanglionSetYElem( in, 1, u[i][1] );
      nzGanglionSetTargetElem( out, 0, t[i] );
      nzNetUpdate( net );
      nzNetAccumGrad( net );
    }
    nzNetTrainOnce( net );
  }
  for( l=0, i=0; i<4; i++ ){
    nzNetRefresh( net );
    nzGanglionSetYElem( in, 0, u[i][0] );
    nzGanglionSetYElem( in, 1, u[i][1] );
    nzGanglionSetTargetElem( out, 0, t[i] );
    nzNetUpdate( net );
    l += nzNetLoss( net );
    if( !zIsTiny( nzNetLoss( net ) - 0.5 * zSqr( nzGanglionYElem( out, 0 ) - nzGanglionTargetElem( out, 0 ) ) ) ) l = HUGE_VAL;
  }
  zAssert( XOR learning, l < 1.0e-3 );
  net_free( net );
}

/* I/O */

nzNet *io_net(void)
{
  nzNet *net;
  nzGanglion *in, *img, *c, *h, *out, *ro;
  nzNerve *n1;
  int sp[] = { 6, 5 }, ks[] = { 3, 2 }, st[] = { 1, 2 }, pd[] = { 0, 1 }, sp2[] = { 4, 3 };
  int i, id;

  net = net_alloc( "io" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  img = nzNetAddInput( net, "img", 2, 2, sp );
  c = nzNetAddGanglion( net, "c", 3, 2, sp2, "relu" );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  ro = nzNetAddGanglion( net, "ro", 2, 0, NULL, "identity" );
  nzNetSetDyn( net, h, "leaky", NULL );
  nzNetSetDT( net, 0.3 );
  nzNetSetBPTT( net, 2, 3 );
  nzNetSetTrainType( net, NZ_TRAIN_ADAM );
  nzNetConnectGangliaConv( net, img, c, 0, ks, st, pd, NULL, "conv", NULL );
  nzNetConnectGanglia( net, c, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, h, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, h, 0, NULL, false, NULL, NULL );
  n1 = nzNetConnectGanglia( net, h, out, 0, NULL, false, "hout", "w_out" );
  nzNetConnectGanglia( net, out, h, 2, n1->syn, true, NULL, NULL );
  nzNetConnectGanglia( net, h, ro, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "huber", NULL );
  nzNetSetLossWeight( net, out );
  zTensorElem1NC( nzGanglionLossWeight(out), 1 ) = 0.5;
  nzNetSetLoss( net, ro, "squared", NULL );
  nzNetSetRLS( net, ro, 0.99, 0.1 );
  nzNetSetSynapseRateScale( net, n1->syn, 0.5 );
  /* structural changes */
  nzNetGanglionReserve( net, h, 8 );
  id = nzNetGanglionInsertNeuron( net, h, 1 );
  nzNetGanglionAddNeuron( net, h );
  nzNetGanglionDeleteNeuron( net, h, 0 );
  nzGanglionDisableNeuron( h, id );
  /* some learning */
  for( i=0; i<5; i++ ){
    zTensorRandUniform( in->y, -1, 1 );
    zTensorRandUniform( img->y, -1, 1 );
    zTensorRandUniform( out->target, -1, 1 );
    zTensorRandUniform( ro->target, -1, 1 );
    nzNetUpdate( net );
    nzNetTrain( net );
  }
  return net;
}

nzNerve *io_find_nerve(nzNet *net, const char *src, const char *dest)
{
  int i;

  for( i=0; i<nzNetNerveNum(net); i++ )
    if( strcmp( zName(nzNetNerve(net,i)->src), src ) == 0 && strcmp( zName(nzNetNerve(net,i)->dest), dest ) == 0 )
      return nzNetNerve(net,i);
  return NULL;
}

/* run two networks with the same inputs and compare the outputs. */
bool io_run_cmp(nzNet *n1, nzNet *n2, int step)
{
  const char *src[] = { "in", "img", NULL }, *dest[] = { "out", "ro", "c", NULL };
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
    for( i=0; dest[i]; i++ ){
      g1 = nzNetFindGanglion( n1, dest[i] );
      g2 = nzNetFindGanglion( n2, dest[i] );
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
  n1 = net_read_ztk( IO_ZTK1 );
  zAssert( nzNetReadZTK (capacity), n1 && nzGanglionNeuronCapacity( nzNetFindGanglion( n1, "h" ) ) == 8 );
  /* capacities are not saved in a binary file */
  nzNetGanglionShrink( n1, nzNetFindGanglion( n1, "h" ) );
  nzNetWriteZTK( n1, IO_ZTK1, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  result = nzNetWriteZBD( n1, IO_ZBD, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  n2 = result ? net_read_zbd( IO_ZBD ) : NULL;
  result = n2 && nzNetWriteZTK( n2, IO_ZTK2, NZ_SAVE_LEARNING | NZ_SAVE_STATE ) && io_file_cmp( IO_ZTK1, IO_ZTK2 );
  zAssert( nzNetReadZTK + nzNetWriteZBD + nzNetReadZBD (round trip), result );
  /* the same behavior */
  n3 = net_clone( net );
  zAssert( nzNetClone, n3 &&
    zTensorEqual( nzGanglionX(nzNetFindGanglion(net,"h")), nzGanglionX(nzNetFindGanglion(n3,"h")), 0 ) &&
    io_run_cmp( net, n3, 5 ) );
  zAssert( nzNetReadZTK (behavior), n1 && io_run_cmp( net, n1, 5 ) );
  zAssert( nzNetReadZBD (behavior), n2 && io_run_cmp( n1, n2, 5 ) );
  net_free( n1 );
  net_free( n2 );
  net_free( n3 );
  /* override */
  fp = fopen( IO_ZTK3, "w" );
  fprintf( fp, "[neuz::net]\nzbd: %s\nrate: 0.25\n\n", IO_ZBD );
  fprintf( fp, "[neuz::ganglion]\nname: extra\nsize: 2\nfunc: sigmoid\n\n" );
  fprintf( fp, "[neuz::ganglion]\nname: h\nsize: 5\ncapacity: 10\n\n" );
  fprintf( fp, "[neuz::synapse]\nname: ro<-h\nvalue: 2 (2, 5) { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }\n\n" );
  fprintf( fp, "[neuz::nerve]\nfrom: h\nto: extra\n\n" );
  fclose( fp );
  n1 = net_read_ztk( IO_ZTK3 );
  result = n1 && nzNetTrainer(n1)->rate == 0.25 && nzNetFindGanglion( n1, "extra" ) &&
    nzGanglionNeuronCapacity( nzNetFindGanglion( n1, "h" ) ) == 10 &&
    nzNetNerveNum(n1) == nzNetNerveNum(net) + 2 && nzGanglionBias( nzNetFindGanglion( n1, "extra" ) ) &&
    zTensorElem2NC( nzSynapseW(io_find_nerve( n1, "h", "ro" )->syn), 1, 4 ) == 10 &&
    nzNetCheck( n1 );
  zAssert( nzNetReadZTK (override of a binary file), result );
  net_free( n1 );
  /* inconsistent override */
  fp = fopen( IO_ZTK3, "w" );
  fprintf( fp, "[neuz::net]\nzbd: %s\n\n[neuz::ganglion]\nname: h\nsize: 7\n\n", IO_ZBD );
  fclose( fp );
  eprintf( "(an error message is expected)\n" );
  zAssert( nzNetReadZTK (inconsistent override), !( n1 = net_read_ztk( IO_ZTK3 ) ) );
  net_free( net );
  remove( IO_ZTK1 );
  remove( IO_ZTK2 );
  remove( IO_ZTK3 );
  remove( IO_ZBD );
}

/* deep copy */

#define CLONE_ZTK1 "neuz_test_clone1.ztk"
#define CLONE_ZTK2 "neuz_test_clone2.ztk"

void assert_clone(void)
{
  nzNet *net, *c1, *c2, empty, ce;
  nzSynapse *syn;
  double w;
  int i;
  bool result;

  net = io_net();
  for( i=0; i<nzNetGanglionNum(net); i++ ) /* the capacities are not copied */
    nzNetGanglionShrink( net, nzNetGanglion(net,i) );
  io_run_cmp( net, net, 3 ); /* internal states and states of learning to be copied */
  /* the same contents */
  c1 = net_clone( net );
  result = c1 && nzNetCheck( c1 ) &&
    nzNetWriteZTK( net, CLONE_ZTK1, NZ_SAVE_LEARNING | NZ_SAVE_STATE ) &&
    nzNetWriteZTK( c1, CLONE_ZTK2, NZ_SAVE_LEARNING | NZ_SAVE_STATE ) && io_file_cmp( CLONE_ZTK1, CLONE_ZTK2 );
  zAssert( nzNetClone (the same contents), result );
  /* the copy is independent of the original */
  syn = nzNetSynapse( c1, nzNetSynapseNum(c1)-1 );
  w = zTensorElem2NC( nzSynapseW(nzNetSynapse(net,nzNetSynapseNum(net)-1)), 0, 0 );
  zTensorElem2NC( nzSynapseW(syn), 0, 0 ) = w + 1;
  result = c1 && zTensorElem2NC( nzSynapseW(nzNetSynapse(net,nzNetSynapseNum(net)-1)), 0, 0 ) == w;
  zTensorElem2NC( nzSynapseW(syn), 0, 0 ) = w;
  c2 = net_clone( net );
  net_free( net ); /* the copies work after the original is destroyed */
  result = result && c2 && io_run_cmp( c1, c2, 5 );
  net_free( c1 );
  result = result && nzNetCheck( c2 ) && nzNetWriteZTK( c2, CLONE_ZTK2, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  net_free( c2 );
  zAssert( nzNetClone (independence), result );
  /* an empty network */
  nzNetInit( &empty );
  result = nzNetClone( &empty, &ce ) && nzNetGanglionNum(&ce) == 0;
  nzNetDestroy( &ce );
  nzNetDestroy( &ce );
  nzNetDestroy( &empty );
  zAssert( nzNetClone (empty network), result );
  remove( CLONE_ZTK1 );
  remove( CLONE_ZTK2 );
}

/* structural change */

nzNet *struct_net(nzGanglion **in, nzGanglion **h, nzGanglion **out)
{
  nzNet *net;
  nzNerve *n1;

  net = net_alloc( "struct" );
  *in = nzNetAddInput( net, "in", 3, 0, NULL );
  *h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  *out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, *in, *h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, *h, *h, 1, NULL, false, NULL, NULL );
  n1 = nzNetConnectGanglia( net, *h, *out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, *out, *h, 1, n1->syn, true, NULL, NULL );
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
  id = nzNetGanglionInsertNeuron( net, h, 2 );
  struct_run( net, in, out, y1 );
  zAssert( nzNetGanglionInsertNeuron (output unchanged), id == 4 && nzGanglionNeuronNum(h) == 5 &&
    nzGanglionNeuronID(h,2) == 4 && y0[0] == y1[0] && y0[1] == y1[1] );
  nzGanglionDisableNeuron( h, 1 );
  struct_run( net, in, out, y0 );
  nzNetGanglionDeleteNeuron( net, h, 1 );
  struct_run( net, in, out, y1 );
  zAssert( nzNetGanglionDeleteNeuron (output of a disabled neuron), nzGanglionNeuronNum(h) == 4 &&
    nzGanglionNeuronPos(h,1) < 0 && zIsTiny( y0[0] - y1[0] ) && zIsTiny( y0[1] - y1[1] ) );
  /* gradient after structural changes */
  seq_init( &seq );
  seq.in = in; seq.out = out;
  zAssert( nzNetGradCheck (after structural changes), nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err ) );
  /* locked capacity */
  nzNetLockCapacity( net );
  cap = nzGanglionNeuronCapacity( h );
  for( result=true, n=nzGanglionNeuronNum(h); n<cap; n++ )
    if( nzNetGanglionAddNeuron( net, h ) < 0 ) result = false;
  eprintf( "(error messages are expected)\n" );
  result = result && nzNetGanglionAddNeuron( net, h ) < 0 && nzGanglionNeuronNum(h) == cap &&
    nzNetCheck( net ) && !nzNetConnectGanglia( net, in, out, 0, NULL, false, NULL, NULL );
  zAssert( nzNetLockCapacity, result );
  nzNetUnlockCapacity( net );
  result = nzNetGanglionAddNeuron( net, h ) >= 0 && nzGanglionNeuronCapacity(h) > cap &&
    nzNetGanglionShrink( net, h ) && nzGanglionNeuronCapacity(h) == nzGanglionNeuronNum(h) && nzNetCheck( net );
  zAssert( nzNetGanglionReserve + nzNetGanglionShrink, result );
  net_free( net );
}

/* division of neurons */

nzNet *divide_net(nzGanglion **in, nzGanglion **h, nzGanglion **out)
{
  nzNet *net;

  net = net_alloc( "divide" );
  *in = nzNetAddInput( net, "in", 3, 0, NULL );
  *h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  *out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, *in, *h, 0, NULL, false, NULL, "win" );
  nzNetConnectGanglia( net, *h, *h, 1, NULL, false, NULL, "wrec" );
  nzNetConnectGanglia( net, *h, *out, 0, NULL, false, NULL, "wout" );
  nzNetSetDyn( net, *h, "leaky", NULL );
  nzNetSetLoss( net, *out, "squared", NULL );
  nzNetSetBPTT( net, 1, 4 ); /* the inputs affect the outputs through the dynamics one step later */
  return net;
}

/* run a network for a fixed sequence of inputs from a step without refreshing it. */
void divide_run(nzNet *net, int k0, double y[2])
{
  nzGanglion *in, *out;
  int k;

  in = nzNetFindGanglion( net, "in" );
  out = nzNetFindGanglion( net, "out" );
  for( k=k0; k<k0+4; k++ ){
    nzGanglionSetYElem( in, 0, sin( k ) );
    nzGanglionSetYElem( in, 1, cos( k ) );
    nzGanglionSetYElem( in, 2, 0.1 * k );
    nzNetUpdate( net );
  }
  y[0] = nzGanglionYElem( out, 0 );
  y[1] = nzGanglionYElem( out, 1 );
}

/* check if two rows of a matrix are equal. */
bool divide_rows_equal(zTensor w, int i1, int i2)
{
  int j;

  for( j=0; j<zTensorSize(w,1); j++ )
    if( zTensorElem2NC(w,i1,j) != zTensorElem2NC(w,i2,j) ) return false;
  return true;
}

/* check if two columns of a matrix are divided from a column of another matrix by valid ratios. */
bool divide_cols_valid(zTensor w, int j1, int j2, zTensor w0, int j0)
{
  int i;
  double r;

  for( i=0; i<zTensorSize(w,0); i++ ){
    if( !zIsTol( zTensorElem2NC(w,i,j1) + zTensorElem2NC(w,i,j2) - zTensorElem2NC(w0,i,j0), 1.0e-12 ) ) return false;
    if( zIsTiny( zTensorElem2NC(w0,i,j0) ) ) continue;
    r = fabs( zTensorElem2NC(w,i,j1) / zTensorElem2NC(w0,i,j0) - 0.5 );
    if( r < NZ_DIVIDE_RATIO_DEV_MIN - zTOL || r > NZ_DIVIDE_RATIO_DEV_MAX + zTOL ) return false;
  }
  return true;
}

void assert_divide(void)
{
  nzNet *net, *net0;
  nzGanglion *in, *h, *out;
  zTensor win, wrec, wout;
  double y0[2], y1[2];
  int id, k;
  bool result;

  net = divide_net( &in, &h, &out );
  net0 = net_clone( net ); /* cloned before running, since the history is not cloned */
  divide_run( net0, 0, y0 );
  divide_run( net, 0, y1 ); /* states and histories are not zero */
  id = nzNetGanglionDivideNeuron( net, h, 1 );
  divide_run( net0, 4, y0 );
  divide_run( net, 4, y1 );
  zAssert( nzNetGanglionDivideNeuron (output unchanged), id == 4 && nzGanglionNeuronNum(h) == 5 &&
    nzGanglionNeuronPos(h,4) == 2 && nzNetCheck( net ) && zIsTol( y0[0] - y1[0], 1.0e-12 ) && zIsTol( y0[1] - y1[1], 1.0e-12 ) );
  win = nzNetFindSynapse( net, "win" )->w;
  wrec = nzNetFindSynapse( net, "wrec" )->w;
  wout = nzNetFindSynapse( net, "wout" )->w;
  zAssert( nzNetGanglionDivideNeuron (weights),
    divide_rows_equal( win, 1, 2 ) && divide_rows_equal( wrec, 1, 2 ) &&
    divide_cols_valid( wout, 1, 2, nzNetFindSynapse( net0, "wout" )->w, 1 ) &&
    zIsTol( zTensorElem2NC(wrec,0,1) + zTensorElem2NC(wrec,0,2) - zTensorElem2NC(nzNetFindSynapse( net0, "wrec" )->w,0,1), 1.0e-12 ) );
  /* the two neurons learn differently */
  for( k=0; k<10; k++ ){
    nzGanglionSetYElem( in, 0, sin( k ) );
    nzGanglionSetYElem( in, 1, cos( k ) );
    nzGanglionSetYElem( in, 2, 0.1 * k );
    nzNetUpdate( net );
    nzGanglionSetTargetElem( out, 0, 1 );
    nzGanglionSetTargetElem( out, 1, -1 );
    nzNetTrain( net );
  }
  zAssert( nzNetGanglionDivideNeuron (symmetry broken), !divide_rows_equal( win, 1, 2 ) );
  /* invalid divisions */
  eprintf( "(error messages are expected)\n" );
  result = nzNetGanglionDivideNeuron( net, in, 0 ) < 0 && nzNetGanglionDivideNeuron( net, out, 0 ) < 0;
  nzGanglionDisableNeuron( h, 0 );
  result = result && nzNetGanglionDivideNeuron( net, h, 0 ) < 0 && nzGanglionNeuronNum(h) == 5;
  net_free( net );
  net_free( net0 );
  net = struct_net( &in, &h, &out ); /* the outgoing weights are tied with the incoming ones */
  result = result && nzNetGanglionDivideNeuron( net, h, 0 ) < 0 && nzGanglionNeuronNum(h) == 4 && nzNetCheck( net );
  net_free( net );
  zAssert( nzNetGanglionDivideNeuron (invalid), result );
}

/* a Siamese network, whose two branches share the incoming weights */
nzNet *siamese_net(nzGanglion **ha, nzGanglion **hb)
{
  nzNet *net;
  nzGanglion *a, *b, *out;
  nzNerve *nerve;

  net = net_alloc( "siamese" );
  a = nzNetAddInput( net, "a", 2, 0, NULL );
  b = nzNetAddInput( net, "b", 2, 0, NULL );
  *ha = nzNetAddGanglion( net, "ha", 3, 0, NULL, "tanh" );
  *hb = nzNetAddGanglion( net, "hb", 3, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  nerve = nzNetConnectGanglia( net, a, *ha, 0, NULL, false, NULL, "w" );
  nzNetConnectGanglia( net, b, *hb, 0, nerve->syn, false, NULL, NULL );
  nzNetConnectGanglia( net, *ha, out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, *hb, out, 0, NULL, false, NULL, NULL );
  return net;
}

double siamese_run(nzNet *net)
{
  nzGanglion *a, *b;

  a = nzNetFindGanglion( net, "a" );
  b = nzNetFindGanglion( net, "b" );
  nzGanglionSetYElem( a, 0, 0.3 ); nzGanglionSetYElem( a, 1, -0.7 );
  nzGanglionSetYElem( b, 0, 0.5 ); nzGanglionSetYElem( b, 1, 0.2 );
  nzNetUpdate( net );
  return nzGanglionYElem( nzNetFindGanglion( net, "out" ), 0 );
}

void assert_divide_shared(void)
{
  nzNet *net;
  nzGanglion *ha, *hb;
  double y0;
  int id;
  bool result;

  net = siamese_net( &ha, &hb );
  y0 = siamese_run( net );
  id = nzNetGanglionAddNeuron( net, ha );
  zAssert( nzNetGanglionAddNeuron (shared synapse), id == 3 && nzGanglionNeuronNum(ha) == 4 &&
    nzGanglionNeuronNum(hb) == 4 && nzNetCheck( net ) && siamese_run( net ) == y0 );
  result = nzNetGanglionDeleteNeuron( net, hb, nzGanglionNeuronID(hb,3) );
  zAssert( nzNetGanglionDeleteNeuron (shared synapse), result && nzGanglionNeuronNum(ha) == 3 &&
    nzGanglionNeuronNum(hb) == 3 && nzNetCheck( net ) && zIsTiny( siamese_run( net ) - y0 ) );
  id = nzNetGanglionDivideNeuron( net, ha, 1 );
  zAssert( nzNetGanglionDivideNeuron (shared synapse), id >= 0 && nzGanglionNeuronNum(ha) == 4 &&
    nzGanglionNeuronNum(hb) == 4 && nzNetCheck( net ) && zIsTol( siamese_run( net ) - y0, 1.0e-12 ) );
  /* a failure because of the capacity of a coupled ganglion does not change the network */
  nzNetGanglionShrink( net, hb );
  nzNetLockCapacity( net );
  eprintf( "(an error message is expected)\n" );
  result = nzNetGanglionAddNeuron( net, ha ) < 0 && nzGanglionNeuronNum(ha) == 4 &&
    nzGanglionNeuronNum(hb) == 4 && nzNetCheck( net );
  zAssert( nzNetGanglionAddNeuron (capacity of a coupled ganglion), result );
  net_free( net );
}

/* derivatives of the output functions and the choice of a neuron to be divided */

nzNet *funcgrad_net(bool dyn, nzGanglion **in, nzGanglion **h, nzNerve **nout)
{
  nzNet *net;
  nzGanglion *out;

  net = net_alloc( "funcgrad" );
  *in = nzNetAddInput( net, "in", 2, 0, NULL );
  *h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, *in, *h, 0, NULL, false, NULL, NULL );
  *nout = nzNetConnectGanglia( net, *h, out, 0, NULL, false, NULL, NULL );
  if( dyn ) nzNetSetDyn( net, *h, "leaky", NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  return net;
}

void assert_funcgrad(void)
{
  nzNet *net;
  nzGanglion *in, *h, *sm;
  nzNerve *nout;
  zVec mean, v;
  double y, s, score, score_max;
  int k, j, jmax, id, dyn;
  bool result = true, ok;

  mean = zVecAlloc( 4 );
  for( dyn=0; dyn<2; dyn++ ){
    net = funcgrad_net( dyn, &in, &h, &nout );
    nzNetGanglionEnableFuncGrad( net, h );
    eprintf( "(error messages are expected)\n" );
    ok = nzGanglionGetFuncGrad( h, mean ) && zVecIsTiny( mean ) && nzNetGanglionChooseMother( net, h ) < 0;
    zVecZero( mean );
    for( k=0; k<20; k++ ){
      nzGanglionSetYElem( in, 0, sin( k ) );
      nzGanglionSetYElem( in, 1, 2 * cos( k ) );
      nzNetUpdate( net );
      for( j=0; j<4; j++ ){
        y = nzGanglionYElem( h, j ); /* y = tanh(u), where u is z or the state */
        zVecElemNC(mean,j) += ( 1 - y * y ) / 20;
      }
      nzNetAccumGrad( net );
    }
    nzNetClearGrad( net );
    v = zVecAlloc( 4 );
    ok = ok && nzGanglionGetFuncGrad( h, v ) && zVecEqual( v, mean, 1.0e-12 );
    /* the neuron chosen */
    for( score_max=-1, jmax=-1, j=0; j<4; j++ ){
      s = zSqr( zTensorElem2NC( nout->syn->w, 0, j ) ) + zSqr( zTensorElem2NC( nout->syn->w, 1, j ) );
      if( ( score = sqrt( s ) * zVecElemNC(mean,j) ) > score_max ){
        score_max = score;
        jmax = j;
      }
    }
    ok = ok && nzNetGanglionChooseMother( net, h ) == nzGanglionNeuronID( h, jmax );
    nzGanglionDisableNeuron( h, nzGanglionNeuronID( h, jmax ) );
    ok = ok && nzNetGanglionChooseMother( net, h ) != nzGanglionNeuronID( h, jmax );
    nzGanglionEnableNeuron( h, nzGanglionNeuronID( h, jmax ) );
    /* structural changes */
    id = nzNetGanglionDivideNeuron( net, h, nzGanglionNeuronID( h, 1 ) );
    nzNetGanglionAddNeuron( net, h );
    zVecFree( v );
    v = zVecAlloc( 6 );
    ok = ok && id >= 0 && nzGanglionGetFuncGrad( h, v ) &&
      zIsTiny( zVecElemNC(v,0) - zVecElemNC(mean,0) ) && zIsTiny( zVecElemNC(v,1) - zVecElemNC(mean,1) ) &&
      zIsTiny( zVecElemNC(v,2) - zVecElemNC(mean,1) ) && zIsTiny( zVecElemNC(v,3) - zVecElemNC(mean,2) ) &&
      zIsTiny( zVecElemNC(v,5) );
    nzNetGanglionDeleteNeuron( net, h, id );
    zVecFree( v );
    v = zVecAlloc( 5 );
    ok = ok && nzGanglionGetFuncGrad( h, v ) && zIsTiny( zVecElemNC(v,2) - zVecElemNC(mean,2) ) &&
      nzNetGanglionReserve( net, h, 10 ) && nzNetGanglionShrink( net, h ) && nzNetCheck( net );
    nzGanglionResetFuncGrad( h );
    ok = ok && nzGanglionGetFuncGrad( h, v ) && zVecIsTiny( v );
    zVecFree( v );
    nzNetGanglionDisableFuncGrad( net, h );
    ok = ok && nzNetGanglionChooseMother( net, h ) < 0 && nzNetCheck( net );
    if( !ok ){
      eprintf( "failed with%s dynamics\n", dyn ? "" : "out" );
      result = false;
    }
    net_free( net );
  }
  zVecFree( mean );
  zAssert( nzNetGanglionEnableFuncGrad + nzNetGanglionChooseMother, result );
  /* invalid ganglia */
  net = funcgrad_net( false, &in, &h, &nout );
  sm = nzNetAddGanglion( net, "sm", 2, 0, NULL, "softmax" );
  nzNetConnectGanglia( net, h, sm, 0, NULL, false, NULL, NULL );
  nzNetLockCapacity( net );
  eprintf( "(error messages are expected)\n" );
  result = !nzNetGanglionEnableFuncGrad( net, in ) && !nzNetGanglionEnableFuncGrad( net, sm ) &&
    !nzNetGanglionEnableFuncGrad( net, h );
  net_free( net );
  zAssert( nzNetGanglionEnableFuncGrad (invalid), result );
}

/* recursive least squares */

nzNet *rls_net(nzGanglion **in, nzGanglion **res, nzGanglion **ro)
{
  nzNet *net;

  net = net_alloc( "esn" );
  *in = nzNetAddInput( net, "in", 2, 0, NULL );
  *res = nzNetAddGanglion( net, "res", 6, 0, NULL, "tanh" );
  *ro = nzNetAddGanglion( net, "ro", 2, 0, NULL, "identity" );
  /* fixed reservoir */
  nzNetFreezeSynapse( net, nzNetConnectGanglia( net, *in, *res, 0, NULL, false, NULL, NULL )->syn );
  nzNetFreezeSynapse( net, nzNetConnectGanglia( net, *res, *res, 1, NULL, false, NULL, NULL )->syn );
  nzNetFreezeSynapse( net, nzGanglionBias(*res) );
  nzSynapseInitUniform( nzGanglionBias(*res), -1, 1 );
  nzNetConnectGanglia( net, *res, *ro, 0, NULL, false, NULL, NULL );
  nzSynapseInitUniform( nzGanglionBias(*ro), -1, 1 ); /* a nonzero prior */
  nzNetSetLoss( net, *ro, "squared", NULL );
  nzNetSetRLS( net, *ro, 1.0, 0.01 );
  return net;
}

/* inverse of the inverse correlation matrix of an RLS learner. */
zMat rls_corr(nzGanglion *g)
{
  zMat p, r;
  int n, i, j;

  n = zTensorSize( g->rls->P, 0 );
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
  w = nzSynapseW( io_find_nerve( net, "res", "ro" )->syn );
  wb = nzSynapseW( nzGanglionBias(ro) );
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
    nzNetTrain( net );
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
  zAssert( nzNetTrainRLS (regularized least squares), ok );
  zMatFree( r0 );
  zMatFree( r1 );
  /* deletion: the Schur complement equals the inverse of the reduced correlation matrix
   * (the regressor is the bias followed by the reservoir, so that neuron 2 of res is the 3rd) */
  r0 = rls_corr( ro );
  nzNetGanglionDeleteNeuron( net, res, 2 );
  r1 = rls_corr( ro );
  for( ok=1, i=0; i<6; i++ )
    for( j=0; j<6; j++ )
      if( fabs( zMatElemNC(r1,i,j) - zMatElemNC(r0,i<3?i:i+1,j<3?j:j+1) ) > 1.0e-6 * ( 1 + fabs( zMatElemNC(r0,i<3?i:i+1,j<3?j:j+1) ) ) ) ok = 0;
  zAssert( nzNetGanglionDeleteNeuron (RLS), ok );
  zMatFree( r0 );
  zMatFree( r1 );
  /* insertion: the correlation matrix is extended by delta (neuron 1 of res is the 2nd of the regressor) */
  nzNetGanglionInsertNeuron( net, res, 1 );
  result = zTensorSize(ro->rls->P,0) == 7 && zTensorElem2NC(ro->rls->P,2,2) == 1.0 / 0.01;
  for( i=0; i<7; i++ )
    if( i != 2 && ( zTensorElem2NC(ro->rls->P,2,i) != 0 || zTensorElem2NC(ro->rls->P,i,2) != 0 ) ) result = false;
  zAssert( nzNetGanglionInsertNeuron (RLS), result && nzNetCheck( net ) );
  net_free( net );
}

/* scale of the learning rate of a synapse */

bool rls_p_is_initial(nzGanglion *g, int n)
{
  int i, j;

  if( zTensorSize(g->rls->P,0) != n ) return false;
  for( i=0; i<n; i++ )
    for( j=0; j<n; j++ )
      if( zTensorElem2NC(g->rls->P,i,j) != ( i == j ? 1.0 / g->rls->delta : 0 ) ) return false;
  return true;
}

void rate_scale_run(nzNet *net, nzGanglion *in, nzGanglion *ro, int n)
{
  int k;

  for( k=0; k<n; k++ ){
    zTensorRandUniform( nzGanglionY(in), -1, 1 );
    nzNetUpdate( net );
    zTensorRandUniform( nzGanglionTarget(ro), -1, 1 );
    nzNetTrain( net );
  }
}

void assert_rate_scale(void)
{
  nzNet *net;
  nzGanglion *in, *res, *ro, *sp;
  nzSynapse *wout, *wrec, *wsp;
  double w0;
  int spatial[] = { 2 };
  bool result;

  net = rls_net( &in, &res, &ro );
  wout = io_find_nerve( net, "res", "ro" )->syn;
  wrec = io_find_nerve( net, "res", "res" )->syn;
  /* freezing a synapse learned by RLS shrinks the inverse correlation matrix */
  rate_scale_run( net, in, ro, 5 );
  result = nzNetFreezeSynapse( net, wout ) && nzSynapseIsFrozen( wout ) && !wout->_rls && rls_p_is_initial( ro, 1 );
  w0 = zTensorElem2NC( nzSynapseW(wout), 1, 3 );
  rate_scale_run( net, in, ro, 5 );
  result = result && zTensorElem2NC( nzSynapseW(wout), 1, 3 ) == w0;
  /* unfreezing it extends the matrix again */
  result = result && nzNetSetSynapseRateScale( net, wout, 1 ) && !nzSynapseIsFrozen( wout ) && wout->_rls && rls_p_is_initial( ro, 7 );
  rate_scale_run( net, in, ro, 5 );
  result = result && zTensorElem2NC( nzSynapseW(wout), 1, 3 ) != w0;
  /* a synapse not entering the RLS ganglion is learned by the gradient */
  result = result && nzNetSetSynapseRateScale( net, wrec, 1 ) && !wrec->_rls && zTensorSize(ro->rls->P,0) == 7;
  rate_scale_run( net, in, ro, 5 );
  zAssert( nzNetSetSynapseRateScale + nzNetFreezeSynapse, result && nzNetCheck( net ) );
  /* while the capacity is locked, only the scale of a trainable synapse can be changed */
  nzNetLockCapacity( net );
  eprintf( "(an error message is expected)\n" );
  result = !nzNetFreezeSynapse( net, wout ) && nzSynapseRateScale( wout ) == 1 &&
    nzNetSetSynapseRateScale( net, wrec, 0.5 ) && nzSynapseRateScale( wrec ) == 0.5;
  nzNetUnlockCapacity( net );
  zAssert( nzNetSetSynapseRateScale (locked), result );
  net_free( net );
  /* unfreezing a synapse that violates the condition of RLS fails without change */
  net = net_alloc( "rate_scale" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  sp = nzNetAddGanglion( net, "sp", 1, 1, spatial, "tanh" );
  ro = nzNetAddGanglion( net, "ro", 1, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, sp, 0, NULL, false, NULL, NULL );
  wsp = nzNetConnectGanglia( net, sp, ro, 0, NULL, false, NULL, NULL )->syn;
  nzNetFreezeSynapse( net, wsp );
  nzNetSetLoss( net, ro, "squared", NULL );
  result = nzNetSetRLS( net, ro, 1.0, 0.01 );
  eprintf( "(an error message is expected)\n" );
  result = result && !nzNetSetSynapseRateScale( net, wsp, 1 ) && nzSynapseIsFrozen( wsp ) && !wsp->_rls &&
    rls_p_is_initial( ro, 1 ) && nzNetCheck( net );
  rate_scale_run( net, in, ro, 5 );
  zAssert( nzNetSetSynapseRateScale (RLS condition), result );
  net_free( net );
}

/* copy of synapses */

nzNet *copy_net(const char *name, const char *out, int nh, bool delay2)
{
  nzNet *net;
  nzGanglion *in, *h, *o;

  net = net_alloc( name );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", nh, 0, NULL, "tanh" );
  o = nzNetAddGanglion( net, out, 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, h, 1, NULL, false, NULL, NULL );
  if( delay2 ) nzNetConnectGanglia( net, h, h, 2, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, o, 0, NULL, false, NULL, NULL );
  nzNetSetBias( net, h, true );
  nzNetSetBias( net, o, true );
  for( nh=0; nh<nzNetSynapseNum(net); nh++ )
    nzSynapseInitUniform( nzNetSynapse(net,nh), -1, 1 );
  return net;
}

/* the network of two ganglia that receive the same input through a shared synapse or not. */
nzNet *copy_siamese_net(const char *name, bool shared)
{
  nzNet *net;
  nzGanglion *in, *ha, *hb;
  nzNerve *nerve;
  int i;

  net = net_alloc( name );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  ha = nzNetAddGanglion( net, "ha", 4, 0, NULL, "tanh" );
  hb = nzNetAddGanglion( net, "hb", 4, 0, NULL, "tanh" );
  nerve = nzNetConnectGanglia( net, in, ha, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, hb, 0, shared ? nerve->syn : NULL, false, NULL, NULL );
  for( i=0; i<nzNetSynapseNum(net); i++ )
    nzSynapseInitUniform( nzNetSynapse(net,i), -1, 1 );
  return net;
}

double copy_weight_sum(const nzNet *net)
{
  double s = 0;
  int i;

  for( i=0; i<nzNetSynapseNum(net); i++ ) s += zTensorSqrSum( nzSynapseW(nzNetSynapse(net,i)) );
  return s;
}

bool copy_nerve_equal(const nzNet *n1, const nzNet *n2, const char *src, const char *dest, int delay)
{
  nzNerve *a = NULL, *b = NULL;
  int i;

  for( i=0; i<nzNetNerveNum(n1); i++ )
    if( strcmp( zName(nzNetNerve(n1,i)->src), src ) == 0 && strcmp( zName(nzNetNerve(n1,i)->dest), dest ) == 0 && nzNetNerve(n1,i)->delay == delay ) a = nzNetNerve(n1,i);
  for( i=0; i<nzNetNerveNum(n2); i++ )
    if( strcmp( zName(nzNetNerve(n2,i)->src), src ) == 0 && strcmp( zName(nzNetNerve(n2,i)->dest), dest ) == 0 && nzNetNerve(n2,i)->delay == delay ) b = nzNetNerve(n2,i);
  return a && b && zTensorEqual( nzSynapseW(a->syn), nzSynapseW(b->syn), 0 );
}

void assert_copy_synapse(void)
{
  nzNet *a, *b, *c, *d;
  double s;
  bool result;

  /* corresponding nerves and biases are copied, others are not */
  a = copy_net( "a", "out", 4, false );
  b = copy_net( "b", "out2", 4, true );
  c = net_alloc( NULL );
  nzNetClone( b, c );
  result = nzNetCopySynapse( a, b ) == 3 && /* in->h, h->h (delay 1) and bias->h */
    copy_nerve_equal( a, b, "in", "h", 0 ) && copy_nerve_equal( a, b, "h", "h", 1 ) &&
    copy_nerve_equal( a, b, NZ_BIAS_NAME, "h", 0 ) &&
    copy_nerve_equal( b, c, "h", "h", 2 ) && copy_nerve_equal( b, c, "h", "out2", 0 ) &&
    copy_nerve_equal( b, c, NZ_BIAS_NAME, "out2", 0 ) && nzNetCheck( b );
  zAssert( nzNetCopySynapse, result );
  net_free( c );
  /* different shapes */
  c = copy_net( "c", "out", 5, false );
  s = copy_weight_sum( c );
  eprintf( "(an error message is expected)\n" );
  result = nzNetCopySynapse( a, c ) == -1 && copy_weight_sum( c ) == s;
  net_free( a );
  net_free( b );
  net_free( c );
  /* a shared synapse corresponds to two synapses */
  c = copy_siamese_net( "c", true );
  d = copy_siamese_net( "d", false );
  s = copy_weight_sum( c );
  eprintf( "(an error message is expected)\n" );
  result = result && nzNetCopySynapse( d, c ) == -1 && copy_weight_sum( c ) == s;
  /* two synapses correspond to a shared synapse */
  result = result && nzNetCopySynapse( c, d ) == 4 && /* in->ha, in->hb and two biases */
    copy_nerve_equal( c, d, "in", "ha", 0 ) && copy_nerve_equal( c, d, "in", "hb", 0 );
  zAssert( nzNetCopySynapse (invalid correspondence), result );
  net_free( c );
  net_free( d );
}

/* pick of a part of a network */

/* in -> h1 (-> h1 with delays 1 and 2) -> code -> h2 -> out (also with delay 1), and h1 -> aux that shares
 * the synapse with h1 -> code. */
nzNet *pick_net(void)
{
  nzNet *net;
  nzGanglion *in, *h1, *aux, *code, *h2, *out;
  nzNerve *nerve;
  int i;

  net = net_alloc( "pick" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  h1 = nzNetAddGanglion( net, "h1", 4, 0, NULL, "tanh" );
  aux = nzNetAddGanglion( net, "aux", 2, 0, NULL, "identity" );
  code = nzNetAddGanglion( net, "code", 2, 0, NULL, "identity" );
  h2 = nzNetAddGanglion( net, "h2", 4, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 3, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, h1, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h1, h1, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h1, h1, 2, NULL, false, NULL, NULL );
  nerve = nzNetConnectGanglia( net, h1, aux, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h1, code, 0, nerve->syn, false, NULL, NULL );
  nzNetConnectGanglia( net, code, h2, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h2, out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h2, out, 1, NULL, false, NULL, NULL );
  nzNetSetLoss( net, aux, "squared", NULL );
  nzNetSetLoss( net, code, "squared", NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  for( i=0; i<nzNetSynapseNum(net); i++ )
    nzSynapseInitUniform( nzNetSynapse(net,i), -1, 1 );
  return net;
}

/* check if a picked network consists of the ganglia of given names in the order. */
bool pick_has_ganglia(const nzNet *sub, const char *name[], int n)
{
  int i;

  if( nzNetGanglionNum(sub) != n + 1 ) return false;
  for( i=0; i<n; i++ )
    if( strcmp( zName(nzNetGanglion(sub,i+1)), name[i] ) != 0 ) return false;
  return true;
}

/* check if all synapses of a network are unnamed. */
bool pick_synapse_unnamed(const nzNet *net)
{
  int i;

  for( i=0; i<nzNetSynapseNum(net); i++ )
    if( zNamePtr(nzNetSynapse(net,i)) ) return false;
  return true;
}

void assert_pick(void)
{
  nzNet *net, *other, enc, dec, sub;
  nzGanglion *in, *h1, *code, *out, *g;
  const char *enc_name[] = { "in", "h1", "code" };
  const char *dec_name[] = { "code", "h2", "out" };
  const char *mid_name[] = { "h1", "code" };
  int i;
  bool result;

  net = pick_net();
  /* unnamed synapses of nerves between the same ganglia stay unnamed */
  result = nzNetClone( net, &sub ) && pick_synapse_unnamed( &sub );
  nzNetDestroy( &sub );
  zAssert( nzNetClone (unnamed synapses with the same ends), result );
  in = nzNetFindGanglion( net, "in" );
  h1 = nzNetFindGanglion( net, "h1" );
  code = nzNetFindGanglion( net, "code" );
  out = nzNetFindGanglion( net, "out" );
  /* encoder: from the input of the network to code */
  result = nzNetPick( net, NULL, 0, &code, 1, &enc ) && pick_has_ganglia( &enc, enc_name, 3 ) &&
    nzNetNerveNum(&enc) == 6 && /* in->h1, h1->h1 (delays 1 and 2), h1->code and two biases */
    nzNetSynapseNum(&enc) == 6 && pick_synapse_unnamed( &enc ) &&
    copy_nerve_equal( net, &enc, "in", "h1", 0 ) && copy_nerve_equal( net, &enc, "h1", "h1", 1 ) &&
    copy_nerve_equal( net, &enc, "h1", "h1", 2 ) && copy_nerve_equal( net, &enc, "h1", "code", 0 ) &&
    copy_nerve_equal( net, &enc, NZ_BIAS_NAME, "code", 0 ) &&
    nzGanglionHasLoss( nzNetFindGanglion( &enc, "code" ) ) && nzNetCheck( &enc );
  /* decoder: from code to the output */
  result = result && nzNetPick( net, &code, 1, &out, 1, &dec ) && pick_has_ganglia( &dec, dec_name, 3 ) &&
    nzNetNerveNum(&dec) == 5 && /* code->h2, h2->out (delays 0 and 1) and biases of h2 and out */
    nzNetSynapseNum(&dec) == 5 && pick_synapse_unnamed( &dec ) &&
    ( g = nzNetFindGanglion( &dec, "code" ) ) && nzGanglionType(g) == NZ_GANGLION_INPUT &&
    !nzGanglionBias( g ) && !nzGanglionHasLoss( g ) &&
    copy_nerve_equal( net, &dec, "h2", "out", 1 ) && nzGanglionHasLoss( nzNetFindGanglion( &dec, "out" ) ) &&
    nzNetCheck( &dec );
  zAssert( nzNetPick, result );
  /* the encoder and the decoder work as the original network */
  for( i=0; i<5; i++ ){
    zTensorRandUniform( nzGanglionY(in), -1, 1 );
    zTensorCopy( nzGanglionY(in), nzGanglionY(nzNetFindGanglion(&enc,"in")) );
    nzNetUpdate( net );
    nzNetUpdate( &enc );
    zTensorCopy( nzGanglionY(code), nzGanglionY(nzNetFindGanglion(&dec,"code")) );
    nzNetUpdate( &dec );
    if( !zTensorEqual( nzGanglionY(code), nzGanglionY(nzNetFindGanglion(&enc,"code")), TOL ) ||
        !zTensorEqual( nzGanglionY(out), nzGanglionY(nzNetFindGanglion(&dec,"out")), TOL ) ) result = false;
  }
  zAssert( nzNetPick (same outputs), result );
  nzNetDestroy( &enc );
  nzNetDestroy( &dec );
  /* an input inside the network */
  result = nzNetPick( net, &h1, 1, &code, 1, &sub ) && pick_has_ganglia( &sub, mid_name, 2 ) &&
    nzNetNerveNum(&sub) == 2 && nzGanglionType(nzNetGanglion(&sub,1)) == NZ_GANGLION_INPUT && nzNetCheck( &sub );
  nzNetDestroy( &sub );
  /* an output that is also an input */
  result = result && nzNetPick( net, &code, 1, &code, 1, &sub ) && pick_has_ganglia( &sub, &mid_name[1], 1 ) &&
    nzNetNerveNum(&sub) == 0 && nzGanglionType(nzNetGanglion(&sub,1)) == NZ_GANGLION_INPUT;
  nzNetDestroy( &sub );
  zAssert( nzNetPick (inputs), result );
  /* invalid ends */
  other = copy_net( "other", "out", 4, false );
  g = nzNetFindGanglion( net, NZ_BIAS_NAME );
  eprintf( "(error messages are expected)\n" );
  result = !nzNetPick( net, NULL, 0, NULL, 0, &sub ) && nzNetGanglionNum(&sub) == 0 &&
    !nzNetPick( net, NULL, 0, &g, 1, &sub ) && nzNetGanglionNum(&sub) == 0 &&
    !nzNetPick( net, &g, 1, &out, 1, &sub ) && nzNetGanglionNum(&sub) == 0 &&
    ( g = nzNetFindGanglion( other, "h" ) ) &&
    !nzNetPick( net, &g, 1, &out, 1, &sub ) && nzNetGanglionNum(&sub) == 0 &&
    !nzNetPick( net, NULL, 0, &g, 1, &sub ) && nzNetGanglionNum(&sub) == 0;
  zAssert( nzNetPick (invalid ends), result );
  net_free( other );
  net_free( net );
}

/* initialization and destruction */

#define INIT_ZBD "neuz_test_init.zbd"

void assert_init(void)
{
  nzNet net, net2;
  bool result;

  nzNetInit( &net );
  result = nzNetGanglionNum(&net) == 0 && !zNamePtr(&net) && nzNetDT(&net) == 1 &&
    nzNetWriteZBD( &net, INIT_ZBD, 0 ) && nzNetReadZBD( &net2, INIT_ZBD ) && nzNetGanglionNum(&net2) == 0;
  nzNetDestroy( &net2 );
  zAssert( nzNetInit (empty network), result );
  /* the constant ganglion for biases is created with the first ganglion */
  result = zNameSet( &net, "init" ) && nzNetAddInput( &net, "in", 2, 0, NULL ) &&
    nzNetGanglionNum(&net) == 2 && nzGanglionType( nzNetGanglion(&net,0) ) == NZ_GANGLION_CONST &&
    !nzNetAddInput( &net, NZ_BIAS_NAME, 1, 0, NULL );
  nzNetDestroy( &net );
  result = result && nzNetGanglionNum(&net) == 0 && !zNamePtr(&net);
  nzNetDestroy( &net ); /* destroying twice is harmless */
  eprintf( "(error messages are expected)\n" );
  result = result && !nzNetReadZBD( &net, "neuz_test_none.zbd" ) && nzNetGanglionNum(&net) == 0;
  zAssert( nzNetInit + nzNetDestroy, result );
  remove( INIT_ZBD );
}

/* bias */

#define BIAS_ZTK "neuz_test_bias.ztk"

void assert_bias(void)
{
  nzNet *net, *n1;
  nzGanglion *in, *h, *c, *out;
  nzSynapse *b;
  FILE *fp;
  int sp[] = { 3, 2 }, bs[] = { 2, 1 }, i, nn, ns;
  bool result;

  net = net_alloc( "bias" );
  in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 3, 0, NULL, "tanh" );
  c = nzNetAddGanglion( net, "c", 2, 2, sp, "identity" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  result = !nzGanglionBias( in ) && nzGanglionBias( h ) && nzGanglionBias( c ) && nzGanglionBias( out ) &&
    zTensorSizeIs( nzSynapseW(nzGanglionBias(c)), 2, bs ) &&
    zTensorElem2NC( nzSynapseW(nzGanglionBias(h)), 0, 0 ) == 0 && zTensorElem2NC( nzSynapseW(nzGanglionBias(h)), 2, 0 ) == 0;
  zAssert( nzNetAddGanglion (default bias), result );
  /* a bias of a spatial ganglion is broadcast to all positions */
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, c, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, c, out, 0, NULL, false, NULL, NULL );
  zTensorZero( nzSynapseW(io_find_nerve(net,"h","c")->syn) );
  zTensorElem2NC( nzSynapseW(nzGanglionBias(c)), 0, 0 ) = 0.5;
  zTensorElem2NC( nzSynapseW(nzGanglionBias(c)), 1, 0 ) = -2;
  zTensorRandUniform( nzGanglionY(in), -1, 1 );
  nzNetUpdate( net );
  for( i=0; i<6; i++ )
    if( nzGanglionY(c)->buf[i] != 0.5 || nzGanglionY(c)->buf[6+i] != -2 ) result = false;
  zAssert( nzNetUpdate (broadcast bias), result );
  /* the constant ganglion cannot be connected explicitly */
  eprintf( "(an error message is expected)\n" );
  zAssert( nzNetConnectGanglia (from the constant ganglion), !nzNetConnectGanglia( net, nzNetFindGanglion( net, NZ_BIAS_NAME ), h, 0, NULL, false, NULL, NULL ) );
  /* removal and addition */
  nn = nzNetNerveNum(net);
  ns = nzNetSynapseNum(net);
  result = nzNetSetBias( net, out, false ) && !nzGanglionBias( out ) &&
    nzNetNerveNum(net) == nn - 1 && nzNetSynapseNum(net) == ns - 1 &&
    nzNetSetBias( net, out, false ) && nzNetNerveNum(net) == nn - 1 &&
    nzNetSetBias( net, out, true ) && ( b = nzGanglionBias( out ) ) &&
    nzNetSetBias( net, out, true ) && nzGanglionBias( out ) == b && nzNetNerveNum(net) == nn &&
    nzNetCheck( net );
  zAssert( nzNetSetBias, result );
  /* ZTK */
  nzNetSetBias( net, h, false );
  nzNetWriteZTK( net, BIAS_ZTK, NZ_SAVE_LEARNING | NZ_SAVE_STATE );
  n1 = net_read_ztk( BIAS_ZTK );
  result = n1 && !nzGanglionBias( nzNetFindGanglion( n1, "h" ) ) && nzGanglionBias( nzNetFindGanglion( n1, "c" ) ) &&
    nzNetNerveNum(n1) == nzNetNerveNum(net) &&
    zTensorEqual( nzSynapseW(nzGanglionBias(c)), nzSynapseW(nzGanglionBias(nzNetFindGanglion(n1,"c"))), 0 );
  zAssert( nzNetReadZTK (bias), result );
  net_free( n1 );
  fp = fopen( BIAS_ZTK, "w" );
  fprintf( fp, "[neuz::ganglion]\nname: in\ntype: input\nsize: 1\n\n" );
  fprintf( fp, "[neuz::ganglion]\nname: g1\nsize: 2\nbias: true b1\n\n" );
  fprintf( fp, "[neuz::ganglion]\nname: g2\nsize: 2\nbias: false\n\n" );
  fclose( fp );
  n1 = net_read_ztk( BIAS_ZTK );
  result = n1 && nzGanglionBias( nzNetFindGanglion( n1, "g1" ) ) == nzNetFindSynapse( n1, "b1" ) &&
    !nzGanglionBias( nzNetFindGanglion( n1, "g2" ) ) && !nzGanglionBias( nzNetFindGanglion( n1, "in" ) );
  net_free( n1 );
  fp = fopen( BIAS_ZTK, "w" );
  fprintf( fp, "[neuz::ganglion]\nname: g\nsize: 2\n\n" );
  fprintf( fp, "[neuz::nerve]\nfrom: %s\nto: g\n\n", NZ_BIAS_NAME );
  fclose( fp );
  eprintf( "(error messages are expected)\n" );
  n1 = net_read_ztk( BIAS_ZTK );
  zAssert( nzNetReadZTK (key bias), result && !n1 );
  net_free( n1 );
  remove( BIAS_ZTK );
  /* deletion of a ganglion with a bias */
  nzNetDeleteNerve( net, io_find_nerve( net, "c", "out" ) );
  zAssert( nzNetDeleteGanglion (bias), nzNetDeleteGanglion( net, out ) && nzNetSynapseNum(net) == ns - 3 && nzNetCheck( net ) );
  net_free( net );
}

/* convolution */

/* spatial shape of a convolution and elements of ganglia with channels */

void assert_conv_size(void)
{
  nzNet *net;
  nzGanglion *s1, *s2, *h, *g;
  nzNerve *nerve;
  int len = 24, img[] = { 28, 20 }, sp[2], k3 = 3, k4 = 4, s = 2, p = 1, k27 = 27;
  int k2[] = { 5, 3 }, s2d[] = { 2, 1 }, p2d[] = { 0, 1 }, x, y, c, num;
  bool result;

  net = net_alloc( "conv_size" );
  s1 = nzNetAddInput( net, "signal", 2, 1, &len );
  s2 = nzNetAddInput( net, "image", 3, 2, img );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  result =
    nzGanglionConvSpatialSize( s1, &k3, NULL, NULL, sp ) && sp[0] == 22 &&
    nzGanglionConvSpatialSize( s1, &k4, &s, NULL, sp ) && sp[0] == 11 &&
    nzGanglionConvSpatialSize( s1, &k3, &s, &p, sp ) && sp[0] == 12 &&
    nzGanglionConvSpatialSize( s1, NULL, NULL, NULL, sp ) && sp[0] == 24 &&
    nzGanglionConvSpatialSize( s2, k2, s2d, p2d, sp ) && sp[0] == 12 && sp[1] == 20;
  eprintf( "(error messages are expected)\n" );
  result = result && !nzGanglionConvSpatialSize( s1, &k27, NULL, &p, sp ) && !nzGanglionConvSpatialSize( h, &k3, NULL, NULL, sp );
  zAssert( nzGanglionConvSpatialSize, result );
  /* a ganglion that receives a convolution */
  g = nzNetAddGanglionConv( net, "c2", 5, s2, k2, s2d, p2d, "relu" );
  nerve = io_find_nerve( net, "image", "c2" );
  result = g && nzGanglionNeuronNum(g) == 5 && nzGanglionRank(g) == 3 &&
    zTensorSize(nzGanglionY(g),1) == 12 && zTensorSize(nzGanglionY(g),2) == 20 && nzGanglionBias(g) &&
    nerve && nerve->com == &nz_nerve_conv && nerve->delay == 0 && nerve->ksize[0] == 5 && nerve->ksize[1] == 3 &&
    nerve->stride[0] == 2 && nerve->pad[1] == 1 && !zNamePtr(nerve) && !zNamePtr(nerve->syn) && nzNetCheck( net );
  num = nzNetGanglionNum( net );
  eprintf( "(error messages are expected)\n" );
  result = result && !nzNetAddGanglionConv( net, "c3", 2, s1, &k27, NULL, NULL, "relu" ) &&
    !nzNetAddGanglionConv( net, "c3", 2, h, &k3, NULL, NULL, "relu" ) &&
    !nzNetAddGanglionConv( net, "c2", 2, s1, &k3, NULL, NULL, "relu" ) && /* duplicate name */
    nzNetGanglionNum( net ) == num && nzNetCheck( net );
  zAssert( nzNetAddGanglionConv, result );
  /* elements of ganglia with channels */
  for( c=0; c<2; c++ )
    for( x=0; x<24; x++ ) nzGanglionSetChannelElem1D( s1, c, x, 100*c + x );
  for( c=0; c<3; c++ )
    for( x=0; x<28; x++ )
      for( y=0; y<20; y++ ) nzGanglionSetChannelElem2D( s2, c, x, y, 10000*c + 100*x + y );
  result = nzGanglionY(s1)->buf[1*24+7] == 107 && nzGanglionChannelElem1D( s1, 1, 7 ) == 107 &&
    nzGanglionY(s2)->buf[2*560+13*20+9] == 21309 && nzGanglionChannelElem2D( s2, 2, 13, 9 ) == 21309;
  nzNetSetLoss( net, g, "squared", NULL );
  nzGanglionSetTargetChannelElem2D( g, 4, 11, 19, 0.5 );
  result = result && nzGanglionTarget(g)->buf[4*240+11*20+19] == 0.5 && nzGanglionTargetChannelElem2D( g, 4, 11, 19 ) == 0.5;
  net_free( net );
  net = net_alloc( "conv_size1d" );
  s1 = nzNetAddInput( net, "signal", 1, 1, &len );
  g = nzNetAddGanglionConv( net, "c", 3, s1, &k3, NULL, NULL, "identity" );
  nzNetSetLoss( net, g, "squared", NULL );
  nzGanglionSetTargetChannelElem1D( g, 2, 21, -1.5 );
  result = result && nzGanglionTarget(g)->buf[2*22+21] == -1.5 && nzGanglionTargetChannelElem1D( g, 2, 21 ) == -1.5;
  zAssert( nzGanglionChannelElem1D + nzGanglionChannelElem2D, result );
  net_free( net );
}

void assert_gradcheck_conv(void)
{
  nzNet *net;
  nzGanglion *c1, *c2;
  int sp[] = { 6, 5 }, ks[] = { 3, 2 }, st[] = { 1, 2 }, pd[] = { 0, 1 }, sp2[] = { 4, 3 }, i;
  seq_t seq;
  double err;

  seq_init( &seq );
  net = net_alloc( "cnn" );
  seq.in = nzNetAddInput( net, "img", 2, 2, sp );
  c1 = nzNetAddGanglion( net, "c1", 3, 2, sp2, "tanh" );
  c2 = nzNetAddGanglion( net, "c2", 2, 2, sp2, "softplus" );
  seq.out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetConnectGangliaConv( net, seq.in, c1, 0, ks, st, pd, NULL, NULL, NULL );
  nzNetConnectGanglia( net, c1, c2, 0, NULL, false, NULL, NULL ); /* pointwise */
  nzNetConnectGangliaConv( net, c2, c1, 1, NULL, NULL, NULL, NULL, NULL, NULL ); /* recurrent 1x1 convolution */
  nzNetConnectGanglia( net, c2, seq.out, 0, NULL, false, NULL, NULL ); /* fully connected */
  nzNetConnectGanglia( net, seq.out, c1, 1, NULL, false, NULL, NULL ); /* broadcast */
  for( i=0; i<nzNetGanglionNum(net); i++ ) /* biases broadcast to channels */
    if( nzGanglionBias( nzNetGanglion(net,i) ) ) nzSynapseInitUniform( nzGanglionBias(nzNetGanglion(net,i)), -1, 1 );
  nzNetSetLoss( net, seq.out, "squared", NULL );
  zAssert( nzNetGradCheck (convolution), nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err ) );
  net_free( net );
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

  net = net_alloc( "jac" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", 4, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "sigmoid" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, h, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, out, 0, NULL, false, NULL, NULL );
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
  net_free( net );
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
    l += adapt ? nzNetTrain( net ) : nzNetLoss( net );
  }
  return l / n;
}

void assert_tbptt(void)
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  double l;

  net = net_alloc( "predictor" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  h = nzNetAddGanglion( net, "h", 6, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, h, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, h, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetBPTT( net, 2, 8 );
  nzNetTrainer(net)->rate = 0.003;
  nzNetTrainer(net)->clip = 1.0;
  tbptt_run( net, in, out, 0, 19800, true );
  l = tbptt_run( net, in, out, 19800, 200, true );
  /* the mean loss of the zero prediction is 0.25; the loss during adaptation is evaluated, since the
   * learned recurrent network may drift without adaptation */
  zAssert( nzNetTrain (online truncated BPTT), l < 0.05 );
  net_free( net );
}

/* optimizer */

void assert_opt(void)
{
  nzTrainer trainer;
  nzNet *net;
  nzGanglion *in, *out;
  zTensor w;
  double w0[2], dw;
  bool result;

  nzTrainerInit( &trainer );
  trainer.rate = 0.1; trainer.step = 11; /* the 11th update */
  trainer.sched = NZ_TRAIN_SCHED_INV; trainer.sched_prm[0] = 0.5;
  result = zIsTiny( nzTrainerRate( &trainer ) - 0.1 / 6 );
  trainer.sched = NZ_TRAIN_SCHED_STEP; trainer.sched_prm[0] = 0.5; trainer.sched_prm[1] = 4;
  result = result && zIsTiny( nzTrainerRate( &trainer ) - 0.1 * 0.25 );
  trainer.sched = NZ_TRAIN_SCHED_EXP; trainer.sched_prm[0] = 0.1;
  result = result && zIsTiny( nzTrainerRate( &trainer ) - 0.1 * exp( -1 ) );
  zAssert( nzTrainerRate (schedules), result );
  /* clipping: the step of SGD has the length rate x clip */
  net = net_alloc( "clip" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetSetBias( net, out, false );
  w = nzSynapseW( nzNetConnectGanglia( net, in, out, 0, NULL, false, NULL, NULL )->syn );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetTrainType( net, NZ_TRAIN_SGD );
  nzNetTrainer(net)->rate = 0.1;
  nzNetTrainer(net)->clip = 0.5;
  w0[0] = zTensorElem2NC( w, 0, 0 ); w0[1] = zTensorElem2NC( w, 1, 0 );
  zTensorElem1NC( nzGanglionY(in), 0 ) = 1;
  zTensorElem1NC( nzGanglionTarget(out), 0 ) = 100;
  zTensorElem1NC( nzGanglionTarget(out), 1 ) = -100;
  nzNetUpdate( net );
  nzNetAccumGrad( net );
  nzNetTrainOnce( net );
  dw = sqrt( zSqr( zTensorElem2NC( w, 0, 0 ) - w0[0] ) + zSqr( zTensorElem2NC( w, 1, 0 ) - w0[1] ) );
  zAssert( nzNetTrainOnce (clipping), zIsTiny( dw - 0.05 ) );
  net_free( net );
}

/* backtracking on Armijo's condition */

#define ARMIJO_ZBD "neuz_test_armijo.zbd"
#define ARMIJO_ZTK "neuz_test_armijo.ztk"

/* a batch of a sample of a linear neuron y = w u + b with u = 1 and the target 0. */
bool armijo_batch(nzNet *net)
{
  nzNetRefresh( net );
  zTensorElem1NC( nzGanglionY(nzNetFindGanglion(net,"in")), 0 ) = 1;
  zTensorElem1NC( nzGanglionTarget(nzNetFindGanglion(net,"out")), 0 ) = 0;
  nzNetUpdate( net );
  nzNetAccumGrad( net );
  return nzNetTrainOnce( net );
}

nzNet *armijo_net(double rate)
{
  nzNet *net;
  nzGanglion *in, *out;

  net = net_alloc( "armijo" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, out, 0, NULL, false, NULL, "w" );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetTrainType( net, NZ_TRAIN_ARMIJO );
  nzNetTrainer(net)->rate = rate;
  zTensorElem2NC( nzSynapseW(nzNetFindSynapse(net,"w")), 0, 0 ) = 0.3;
  zTensorElem2NC( nzSynapseW(nzGanglionBias(out)), 0, 0 ) = 0.2;
  return net;
}

#define armijo_w(net) zTensorElem2NC( nzSynapseW(nzNetFindSynapse(net,"w")), 0, 0 )
#define armijo_b(net) zTensorElem2NC( nzSynapseW(nzGanglionBias(nzNetFindGanglion(net,"out"))), 0, 0 )

bool armijo_state_equal(nzNet *n1, nzNet *n2)
{
  return nzNetTrainer(n1)->ls_loss == nzNetTrainer(n2)->ls_loss &&
         nzNetTrainer(n1)->ls_rate == nzNetTrainer(n2)->ls_rate &&
         nzNetTrainer(n1)->ls_shrink == nzNetTrainer(n2)->ls_shrink &&
         nzNetTrainer(n1)->step == nzNetTrainer(n2)->step &&
         armijo_w(n1) == armijo_w(n2) && armijo_b(n1) == armijo_b(n2) &&
         zTensorElem2NC( nzNetFindSynapse(n1,"w")->m, 0, 0 ) == zTensorElem2NC( nzNetFindSynapse(n2,"w")->m, 0, 0 );
}

void assert_armijo(void)
{
  double u[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} }, t[4] = { 0, 1, 1, 0 };
  nzNet *net, *n2 = NULL;
  nzGanglion *in, *h, *out;
  int i, k;
  double l, l0, w0, b0;
  bool result = true, ret;

  /* the loss L = (w+b)^2/2 at (w,b) = (0.3,0.2) has the gradient (0.5,0.5); the step 1.5 overshoots
   * to L = 0.5, and the half step 0.75 satisfies the condition. */
  net = armijo_net( 1.5 );
  ret = armijo_batch( net ); /* trial with the step 1.5 */
  result = ret && nzNetTrainer(net)->ls_rate == 1.5 && zIsTiny( nzNetTrainer(net)->ls_loss - 0.125 ) &&
    zIsTiny( armijo_w(net) + 0.45 ) && zIsTiny( armijo_b(net) + 0.55 );
  ret = armijo_batch( net ); /* rejected, and shrunk to 0.75 */
  result = result && ret && nzNetTrainer(net)->ls_rate == 0.75 && nzNetTrainer(net)->ls_shrink == 1 &&
    zIsTiny( armijo_w(net) + 0.075 ) && zIsTiny( armijo_b(net) + 0.175 );
  /* the state of the backtracking is saved */
  result = result && nzNetWriteZBD( net, ARMIJO_ZBD, NZ_SAVE_LEARNING ) && ( n2 = net_read_zbd( ARMIJO_ZBD ) ) &&
    armijo_state_equal( net, n2 );
  net_free( n2 );
  n2 = NULL;
  result = result && nzNetWriteZTK( net, ARMIJO_ZTK, NZ_SAVE_LEARNING ) && ( n2 = net_read_ztk( ARMIJO_ZTK ) ) &&
    armijo_state_equal( net, n2 );
  net_free( n2 );
  ret = armijo_batch( net ); /* accepted with L = 0.03125, and a new trial */
  result = result && ret && nzNetTrainer(net)->ls_rate == 1.5 && nzNetTrainer(net)->ls_shrink == 0 &&
    zIsTiny( nzNetTrainer(net)->ls_loss - 0.03125 ) && nzNetTrainer(net)->step == 2;
  zAssert( nzNetTrainOnce (Armijo backtracking), result );
  net_free( net );
  remove( ARMIJO_ZBD );
  remove( ARMIJO_ZTK );
  /* a too large step is given up after shrunk NZ_TRAIN_ARMIJO_SHRINK_MAX times */
  net = armijo_net( 1000 );
  result = armijo_batch( net );
  for( k=0; k<NZ_TRAIN_ARMIJO_SHRINK_MAX; k++ ) result = result && armijo_batch( net );
  result = result && nzNetTrainer(net)->ls_shrink == NZ_TRAIN_ARMIJO_SHRINK_MAX && !armijo_batch( net ) &&
    nzNetTrainer(net)->ls_rate == 0 && fabs( armijo_w(net) - 0.3 ) < 1.0e-12 && fabs( armijo_b(net) - 0.2 ) < 1.0e-12;
  zAssert( nzNetTrainOnce (Armijo backtracking given up), result );
  /* online learning is an error */
  eprintf( "(an error message is expected)\n" );
  w0 = armijo_w(net); b0 = armijo_b(net);
  nzNetRefresh( net );
  zTensorElem1NC( nzGanglionY(nzNetFindGanglion(net,"in")), 0 ) = 1;
  nzNetUpdate( net );
  nzNetTrain( net );
  zAssert( nzNetTrain (Armijo is not for online learning), armijo_w(net) == w0 && armijo_b(net) == b0 );
  net_free( net );
  /* monotone decrease of the loss of XOR */
  net = net_alloc( "xor" );
  in = nzNetAddInput( net, "in", 2, 0, NULL );
  h = nzNetAddGanglion( net, "h", 8, 0, NULL, "tanh" );
  out = nzNetAddGanglion( net, "out", 1, 0, NULL, "sigmoid" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  nzNetSetTrainType( net, NZ_TRAIN_ARMIJO );
  nzNetTrainer(net)->rate = 10;
  for( result=true, l0=HUGE_VAL, k=0; k<1000; k++ ){
    for( l=0, i=0; i<4; i++ ){
      nzNetRefresh( net );
      zTensorElem1NC( in->y, 0 ) = u[i][0];
      zTensorElem1NC( in->y, 1 ) = u[i][1];
      zTensorElem1NC( out->target, 0 ) = t[i];
      nzNetUpdate( net );
      l += nzNetAccumGrad( net );
    }
    if( !nzNetTrainOnce( net ) ) result = false;
    if( nzNetTrainer(net)->ls_shrink == 0 ){ /* accepted */
      if( nzNetTrainer(net)->ls_loss > l0 ) result = false;
      l0 = nzNetTrainer(net)->ls_loss;
    }
  }
  zAssert( nzNetTrainOnce (monotone decrease by Armijo backtracking), result && l0 < 1.0e-3 );
  net_free( net );
}

/* dropout */

/* check if all outputs of a ganglion of rank 1 are 0 or a value, and count zeros. */
bool dropout_is_masked(nzGanglion *g, double val, int *zero)
{
  double y;
  int i;

  for( *zero=0, i=0; i<nzGanglionNeuronNum(g); i++ ){
    y = zTensorElem1NC( nzGanglionY(g), i );
    if( y == 0 ) (*zero)++; else
    if( fabs( y - val ) > zTOL ) return false;
  }
  return true;
}

/* copy and compare the outputs of a ganglion of rank 1. */
void dropout_copy(nzGanglion *g, double *y)
{
  int i;

  for( i=0; i<nzGanglionNeuronNum(g); i++ ) y[i] = zTensorElem1NC( nzGanglionY(g), i );
}

bool dropout_equal(nzGanglion *g, const double *y)
{
  int i;

  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( zTensorElem1NC( nzGanglionY(g), i ) != y[i] ) return false;
  return true;
}

void assert_dropout_unit(void)
{
  nzNet *net;
  nzGanglion *in, *in2, *e, *s, *w;
  int spatial[] = { 5 }, i, p, k, zero, nzero = 0, wzero = 0;
  double sum = 0, y0;
  bool result_elem = true, result_neuron = true, result_ganglion = true;

  net = net_alloc( "dropout" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  in2 = nzNetAddInput( net, "in2", 1, 1, spatial );
  e = nzNetAddGanglion( net, "e", 200, 0, NULL, "identity" );
  s = nzNetAddGanglion( net, "s", 3, 1, spatial, "identity" );
  w = nzNetAddGanglion( net, "w", 10, 0, NULL, "identity" );
  zTensorSetAll( nzSynapseW( nzNetConnectGanglia( net, in, e, 0, NULL, false, NULL, NULL )->syn ), 1 );
  zTensorSetAll( nzSynapseW( nzNetConnectGanglia( net, in2, s, 0, NULL, false, NULL, NULL )->syn ), 1 );
  zTensorSetAll( nzSynapseW( nzNetConnectGanglia( net, in, w, 0, NULL, false, NULL, NULL )->syn ), 1 );
  nzNetSetDropout( net, e, 0.5, NZ_DROPOUT_ELEM );
  nzNetSetDropout( net, s, 0.5, NZ_DROPOUT_NEURON );
  nzNetSetDropout( net, w, 0.5, NZ_DROPOUT_GANGLION );
  zTensorSetAll( nzGanglionY(in), 1 );
  zTensorSetAll( nzGanglionY(in2), 1 );
  for( k=0; k<200; k++ ){
    nzNetUpdate( net );
    if( !dropout_is_masked( e, 2, &zero ) ) result_elem = false;
    nzero += zero;
    for( i=0; i<200; i++ ) sum += zTensorElem1NC( nzGanglionY(e), i );
    for( i=0; i<3; i++ ){
      y0 = zTensorElem2NC( nzGanglionY(s), i, 0 );
      if( y0 != 0 && fabs( y0 - 2 ) > zTOL ) result_neuron = false;
      for( p=1; p<5; p++ )
        if( zTensorElem2NC( nzGanglionY(s), i, p ) != y0 ) result_neuron = false;
    }
    if( !dropout_is_masked( w, 2, &zero ) || ( zero != 0 && zero != 10 ) ) result_ganglion = false;
    if( zero == 10 ) wzero++;
  }
  /* the rates of dropped units and the mean of outputs are within about 6 standard deviations */
  zAssert( nzNetSetDropout (elements), result_elem && fabs( nzero / 40000.0 - 0.5 ) < 0.015 && fabs( sum / 40000.0 - 1 ) < 0.03 );
  zAssert( nzNetSetDropout (neurons), result_neuron );
  zAssert( nzNetSetDropout (ganglion), result_ganglion && wzero > 57 && wzero < 143 );
  net_free( net );
}

void assert_dropout_period(void)
{
  nzNet *net;
  nzGanglion *in, *e;
  double y[6][100];
  int k, zero;
  bool result;

  net = net_alloc( "dropout" );
  in = nzNetAddInput( net, "in", 1, 0, NULL );
  e = nzNetAddGanglion( net, "e", 100, 0, NULL, "identity" );
  zTensorSetAll( nzSynapseW( nzNetConnectGanglia( net, in, e, 0, NULL, false, NULL, NULL )->syn ), 1 );
  nzNetSetDropout( net, e, 0.5, NZ_DROPOUT_ELEM );
  nzNetTrainer(net)->dropout_period = 3;
  zTensorSetAll( nzGanglionY(in), 1 );
  for( k=0; k<6; k++ ){
    nzNetUpdate( net );
    dropout_copy( e, y[k] );
  }
  /* a mask is held for three steps; masks of 100 elements coincide with the probability 2^-100 */
  result = !memcmp( y[0], y[1], sizeof(double)*100 ) && !memcmp( y[0], y[2], sizeof(double)*100 ) &&
           !memcmp( y[3], y[4], sizeof(double)*100 ) && !memcmp( y[3], y[5], sizeof(double)*100 ) &&
           memcmp( y[0], y[3], sizeof(double)*100 ) != 0;
  nzNetUpdate( net );
  result = result && !dropout_equal( e, y[5] );
  zAssert( nzTrainer (period of dropout), result );
  dropout_copy( e, y[0] );
  nzNetRefresh( net );
  zTensorSetAll( nzGanglionY(in), 1 );
  nzNetUpdate( net );
  zAssert( nzNetRefresh (mask of dropout), !dropout_equal( e, y[0] ) );
  nzNetDisableDropout( net );
  nzNetUpdate( net );
  result = dropout_is_masked( e, 1, &zero ) && zero == 0;
  nzNetEnableDropout( net );
  nzNetUpdate( net );
  result = result && dropout_is_masked( e, 2, &zero ) && zero > 0;
  zAssert( nzNetDisableDropout + nzNetEnableDropout, result );
  net_free( net );
}

/* a network with dropout of all units */
nzNet *dropout_net(seq_t *seq)
{
  nzNet *net;
  nzGanglion *h1, *h2, *r;
  double y;
  int i, k;

  net = net_alloc( "dropout" );
  seq->in = nzNetAddInput( net, "in", 3, 0, NULL );
  h1 = nzNetAddGanglion( net, "h1", 5, 0, NULL, "tanh" );
  h2 = nzNetAddGanglion( net, "h2", 4, 0, NULL, "softmax" );
  r = nzNetAddGanglion( net, "r", 3, 0, NULL, "tanh" );
  seq->out = nzNetAddGanglion( net, "out", 2, 0, NULL, "identity" );
  nzNetSetDyn( net, r, "leaky", NULL );
  nzNetConnectGanglia( net, seq->in, h1, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h1, h2, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h1, r, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, r, r, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h2, seq->out, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, r, seq->out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, seq->out, "squared", NULL );
  nzNetSetDropout( net, h1, 0.5, NZ_DROPOUT_ELEM );
  nzNetSetDropout( net, h2, 0.3, NZ_DROPOUT_NEURON );
  nzNetSetDropout( net, r, 0.2, NZ_DROPOUT_GANGLION );
  nzNetSetBPTT( net, 1, 4 );
  /* draw masks until some outputs of h1 are dropped and the others are not */
  for( k=0; k<100; k++ ){
    seq_set( net, k % 20, seq );
    nzNetUpdate( net );
    for( y=1, i=0; i<5; i++ ) y *= zTensorElem1NC( nzGanglionY(h1), i );
    if( y == 0 && zTensorSqrSum( nzGanglionY(h1) ) > 0 && zTensorSqrSum( nzGanglionY(h2) ) > 0 ) break;
  }
  return net;
}

void assert_dropout_grad(void)
{
  nzNet *net;
  nzGanglion *h;
  seq_t seq;
  double err;

  seq_init( &seq );
  net = dropout_net( &seq );
  zAssert( nzNetGradCheck (dropout), nzNetGradCheck( net, 4, seq_set, &seq, TOL, &err ) );
  h = nzNetFindGanglion( net, "h1" );
  nzNetGanglionInsertNeuron( net, h, 2 );
  nzNetGanglionDeleteNeuron( net, h, 0 );
  zAssert( nzNetGanglionInsertNeuron + nzNetGanglionDeleteNeuron (dropout), nzNetCheck( net ) &&
    nzNetGanglionReserve( net, h, 10 ) && nzNetGanglionShrink( net, h ) && nzNetCheck( net ) &&
    nzNetGradCheck( net, 4, seq_set, &seq, TOL, &err ) );
  net_free( net );
}

void assert_dropout_jacobian(void)
{
  nzNet *net;
  nzGanglion *in, *h, *out;
  zMat jac;
  double u[3] = { 0.3, -0.2, 0.5 }, y0[2], d = 1.0e-6;
  int i, j;
  bool result = true;

  net = net_alloc( "jac" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", 6, 0, NULL, "softmax" );
  out = nzNetAddGanglion( net, "out", 2, 0, NULL, "sigmoid" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetDropout( net, h, 0.5, NZ_DROPOUT_ELEM );
  nzNetTrainer(net)->dropout_period = 100; /* the mask is held without refresh */
  jac = zMatAlloc( 2, 3 );
  for( i=0; i<3; i++ ) zTensorElem1NC( nzGanglionY(in), i ) = u[i];
  nzNetUpdate( net );
  for( j=0; j<2; j++ ) y0[j] = zTensorElem1NC( nzGanglionY(out), j );
  nzNetJacobian( net, in, out, jac );
  for( i=0; i<3; i++ ){
    for( j=0; j<3; j++ ) zTensorElem1NC( nzGanglionY(in), j ) = u[j] + ( i == j ? d : 0 );
    nzNetUpdate( net );
    for( j=0; j<2; j++ )
      if( fabs( ( zTensorElem1NC( nzGanglionY(out), j ) - y0[j] ) / d - zMatElemNC(jac,j,i) ) > 1.0e-5 ) result = false;
  }
  zAssert( nzNetJacobian (dropout), result );
  zMatFree( jac );
  net_free( net );
}

#define DROPOUT_ZTK1 "neuz_test_dropout1.ztk"
#define DROPOUT_ZTK2 "neuz_test_dropout2.ztk"
#define DROPOUT_ZBD  "neuz_test_dropout.zbd"

bool dropout_cmp(nzNet *n1, nzNet *n2, const char *name)
{
  nzGanglion *g1, *g2;

  g1 = nzNetFindGanglion( n1, name );
  g2 = nzNetFindGanglion( n2, name );
  return g1 && g2 && nzGanglionDropout(g1) == nzGanglionDropout(g2) && nzGanglionDropoutUnit(g1) == nzGanglionDropoutUnit(g2);
}

void assert_dropout_io(void)
{
  nzNet *net, *n1, *n2;
  nzGanglion *in, *h;
  seq_t seq;
  bool result;

  seq_init( &seq );
  net = dropout_net( &seq );
  nzNetTrainer(net)->dropout_period = 5;
  result = nzNetWriteZTK( net, DROPOUT_ZTK1, 0 ) && ( n1 = net_read_ztk( DROPOUT_ZTK1 ) ) &&
    nzNetWriteZBD( n1, DROPOUT_ZBD, 0 ) && ( n2 = net_read_zbd( DROPOUT_ZBD ) ) &&
    nzNetWriteZTK( n2, DROPOUT_ZTK2, 0 ) && io_file_cmp( DROPOUT_ZTK1, DROPOUT_ZTK2 ) &&
    dropout_cmp( net, n2, "h1" ) && dropout_cmp( net, n2, "h2" ) && dropout_cmp( net, n2, "r" ) &&
    nzNetTrainer(n2)->dropout_period == 5;
  zAssert( nzNetWriteZTK + nzNetReadZBD (dropout), result );
  if( result ){
    net_free( n1 );
    net_free( n2 );
  }
  net_free( net );
  remove( DROPOUT_ZTK1 );
  remove( DROPOUT_ZTK2 );
  remove( DROPOUT_ZBD );
  /* errors */
  net = net_alloc( "dropout" );
  in = nzNetAddInput( net, "in", 3, 0, NULL );
  h = nzNetAddGanglion( net, "h", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, h, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, h, "squared", NULL );
  eprintf( "(error messages are expected)\n" );
  result = !nzNetSetDropout( net, in, 0.5, NZ_DROPOUT_ELEM ) &&
           !nzNetSetDropout( net, h, 1.0, NZ_DROPOUT_ELEM ) &&
           nzNetSetDropout( net, h, 0.5, NZ_DROPOUT_ELEM ) && !nzNetSetRLS( net, h, 0.99, 1 ) &&
           nzNetSetDropout( net, h, 0, NZ_DROPOUT_ELEM ) && nzNetSetRLS( net, h, 0.99, 1 ) &&
           !nzNetSetDropout( net, h, 0.5, NZ_DROPOUT_ELEM );
  zAssert( nzNetSetDropout (invalid settings), result );
  net_free( net );
}

/* combinations of contributions and one-to-one nerves (gates) */

void assert_combine(void)
{
  zAssert( nzCombineDotTest (sum), nzCombineDotTest( &nz_combine_sum, 3, 5, TOL ) );
  zAssert( nzCombineDotTest (prod), nzCombineDotTest( &nz_combine_prod, 3, 5, TOL ) &&
    nzCombineDotTest( &nz_combine_prod, 1, 5, TOL ) );
  eprintf( "(error messages are expected)\n" );
  zAssert( nzCombineQuery, nzCombineQuery( "prod" ) == &nz_combine_prod && !nzCombineQuery( "max" ) );
  zAssert( nzNerveQuery, nzNerveQuery( "elem" ) == &nz_nerve_elem && !nzNerveQuery( "full" ) );
}

/* a cell of long short-term memory built of product ganglia and one-to-one nerves:
 * c = f * c(t-1) + i * g, h = o * tanh(c) */
nzNet *gate_net(int nin, int nh, int nout, seq_t *seq)
{
  nzNet *net;
  nzGanglion *in, *gi, *gf, *go, *gg, *ig, *fc, *c, *tc, *h, *out;

  net = net_alloc( "lstm" );
  in = nzNetAddInput( net, "in", nin, 0, NULL );
  gi = nzNetAddGanglion( net, "i", nh, 0, NULL, "sigmoid" );
  gf = nzNetAddGanglion( net, "f", nh, 0, NULL, "sigmoid" );
  go = nzNetAddGanglion( net, "o", nh, 0, NULL, "sigmoid" );
  gg = nzNetAddGanglion( net, "g", nh, 0, NULL, "tanh" );
  ig = nzNetAddGanglion( net, "ig", nh, 0, NULL, "identity" );
  fc = nzNetAddGanglion( net, "fc", nh, 0, NULL, "identity" );
  c = nzNetAddGanglion( net, "c", nh, 0, NULL, "identity" );
  tc = nzNetAddGanglion( net, "tc", nh, 0, NULL, "tanh" );
  h = nzNetAddGanglion( net, "h", nh, 0, NULL, "identity" );
  out = nzNetAddGanglion( net, "out", nout, 0, NULL, "identity" );
  nzNetSetCombine( net, ig, "prod" );
  nzNetSetCombine( net, fc, "prod" );
  nzNetSetCombine( net, h, "prod" );
  nzNetSetBias( net, c, false );
  nzNetSetBias( net, tc, false );
  nzNetConnectGanglia( net, in, gi, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, gf, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, go, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, gg, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, gi, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, gf, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, go, 1, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, gg, 1, NULL, false, NULL, NULL );
  nzNetConnectGangliaElem( net, gi, ig, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, gg, ig, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, gf, fc, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, c, fc, 1, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, ig, c, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, fc, c, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, c, tc, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, go, h, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, tc, h, 0, NULL, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  if( seq ){
    seq->in = in;
    seq->out = out;
  }
  return net;
}

/* run two networks with the same inputs and compare the outputs. */
bool gate_run_cmp(nzNet *n1, nzNet *n2, int step, double tol)
{
  nzGanglion *in1, *in2, *out1, *out2;
  int k;

  in1 = nzNetFindGanglion( n1, "in" ); out1 = nzNetFindGanglion( n1, "out" );
  in2 = nzNetFindGanglion( n2, "in" ); out2 = nzNetFindGanglion( n2, "out" );
  nzNetRefresh( n1 );
  nzNetRefresh( n2 );
  for( k=0; k<step; k++ ){
    zTensorRandUniform( nzGanglionY(in1), -1, 1 );
    zTensorCopy( nzGanglionY(in1), nzGanglionY(in2) );
    nzNetUpdate( n1 );
    nzNetUpdate( n2 );
    if( !zTensorEqual( nzGanglionY(out1), nzGanglionY(out2), tol ) ) return false;
  }
  return true;
}

void assert_gradcheck_gate(void)
{
  nzNet *net;
  seq_t seq;
  double err;
  bool result;

  seq_init( &seq );
  net = gate_net( 3, 4, 2, &seq );
  zAssert( nzNetConnectGangliaElem, nzNetCheck( net ) && nzNetNerveNum( net ) == 23 ); /* 5 biases */
  result = nzNetGradCheck( net, 5, seq_set, &seq, TOL, &err );
  if( !result ) eprintf( "  maxerr = %g\n", err );
  zAssert( nzNetGradCheck (product ganglia and one-to-one nerves), result );
  net_free( net );
}

void assert_combine_bias(void)
{
  nzNet *net;
  nzGanglion *in, *a, *b, *p;
  bool result = true;
  double y;

  net = net_alloc( "combine" );
  in = nzNetAddInput( net, "in", 2, 0, NULL );
  a = nzNetAddGanglion( net, "a", 2, 0, NULL, "identity" );
  b = nzNetAddGanglion( net, "b", 2, 0, NULL, "identity" );
  p = nzNetAddGanglion( net, "p", 2, 0, NULL, "identity" );
  nzNetConnectGanglia( net, in, a, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, in, b, 0, NULL, false, NULL, NULL );
  nzNetConnectGangliaElem( net, a, p, 0, NULL, NULL, NULL );
  nzNetConnectGangliaElem( net, b, p, 0, NULL, NULL, NULL );
  /* the bias is removed when a combination other than the sum is set */
  if( !nzNetSetCombine( net, p, "prod" ) || nzGanglionBias( p ) || nzGanglionCombine( p ) != &nz_combine_prod ) result = false;
  /* and is added after the combination */
  if( !nzNetSetBias( net, p, true ) ) result = false;
  zTensorSetAll( nzGanglionBias( p )->w, 0.5 );
  zTensorElem1NC( nzGanglionY(in), 0 ) = 0.3;
  zTensorElem1NC( nzGanglionY(in), 1 ) = -0.7;
  nzNetUpdate( net );
  y = zTensorElem1NC( nzGanglionY(a), 1 ) * zTensorElem1NC( nzGanglionY(b), 1 ) + 0.5;
  if( !zIsTiny( zTensorElem1NC( nzGanglionY(p), 1 ) - y ) ) result = false;
  zAssert( nzNetSetCombine, result && nzNetCheck( net ) );
  /* invalid settings */
  eprintf( "(error messages are expected)\n" );
  result = !nzNetSetCombine( net, in, "prod" ) && !nzNetSetCombine( net, p, "max" ) &&
    !nzNetSetRLS( net, p, 0.99, 0.01 ) &&
    nzNetSetCombine( net, a, "sum" ) && nzNetSetLoss( net, a, "squared", NULL ) && nzNetSetRLS( net, a, 0.99, 0.01 ) && !nzNetSetCombine( net, a, "prod" ) &&
    nzGanglionCombine( a ) == &nz_combine_sum &&
    !nzNetConnectGangliaElem( net, in, nzNetAddGanglion( net, "x", 3, 0, NULL, "identity" ), 0, NULL, NULL, NULL );
  zAssert( nzNetSetCombine + nzNetConnectGangliaElem (invalid), result && nzNetCheck( net ) );
  net_free( net );
}

/* run a network for a fixed history and an input u at the last step. */
void gate_jacobian_run(nzNet *net, double hist[][3], int nhist, const double u[])
{
  nzGanglion *in;
  int k, j;

  in = nzNetFindGanglion( net, "in" );
  nzNetRefresh( net );
  for( k=0; k<nhist; k++ ){
    for( j=0; j<3; j++ ) zTensorElem1NC( nzGanglionY(in), j ) = hist[k][j];
    nzNetUpdate( net );
  }
  for( j=0; j<3; j++ ) zTensorElem1NC( nzGanglionY(in), j ) = u[j];
  nzNetUpdate( net );
}

void assert_jacobian_gate(void)
{
  nzNet *net;
  nzGanglion *in, *out;
  zMat jac;
  double hist[3][3], u[3] = { 0.3, -0.2, 0.5 }, up[3], y0[2], d = 1.0e-6;
  int i, j;
  bool result = true;

  net = gate_net( 3, 4, 2, NULL );
  in = nzNetFindGanglion( net, "in" );
  out = nzNetFindGanglion( net, "out" );
  for( i=0; i<3; i++ )
    for( j=0; j<3; j++ ) hist[i][j] = zRandF( -1, 1 );
  jac = zMatAlloc( 2, 3 );
  gate_jacobian_run( net, hist, 3, u );
  for( j=0; j<2; j++ ) y0[j] = zTensorElem1NC( nzGanglionY(out), j );
  nzNetJacobian( net, in, out, jac );
  for( i=0; i<3; i++ ){
    for( j=0; j<3; j++ ) up[j] = u[j] + ( i == j ? d : 0 );
    gate_jacobian_run( net, hist, 3, up );
    for( j=0; j<2; j++ )
      if( fabs( ( zTensorElem1NC( nzGanglionY(out), j ) - y0[j] ) / d - zMatElemNC(jac,j,i) ) > 1.0e-5 ) result = false;
  }
  zAssert( nzNetJacobian (product ganglia and one-to-one nerves), result );
  zMatFree( jac );
  net_free( net );
}

#define GATE_ZTK1 "neuz_test_gate1.ztk"
#define GATE_ZTK2 "neuz_test_gate2.ztk"
#define GATE_ZBD  "neuz_test_gate.zbd"

void assert_gate_io(void)
{
  nzNet *net, *n1, *n2;
  bool result;

  net = gate_net( 3, 4, 2, NULL );
  nzNetSetBias( net, nzNetFindGanglion( net, "h" ), true ); /* a bias after the product */
  nzNetWriteZTK( net, GATE_ZTK1, NZ_SAVE_LEARNING );
  n1 = net_read_ztk( GATE_ZTK1 );
  result = n1 && nzNetCheck( n1 ) &&
    nzGanglionCombine( nzNetFindGanglion( n1, "ig" ) ) == &nz_combine_prod &&
    nzGanglionCombine( nzNetFindGanglion( n1, "c" ) ) == &nz_combine_sum &&
    nzGanglionBias( nzNetFindGanglion( n1, "h" ) ) && !nzGanglionBias( nzNetFindGanglion( n1, "ig" ) ) &&
    !nzGanglionBias( nzNetFindGanglion( n1, "c" ) ) &&
    nzNetNerveNum( n1 ) == nzNetNerveNum( net ) && gate_run_cmp( net, n1, 5, 0 );
  zAssert( nzNetWriteZTK + nzNetReadZTK (product ganglia and one-to-one nerves), result );
  result = nzNetWriteZBD( net, GATE_ZBD, NZ_SAVE_LEARNING ) && ( n2 = net_read_zbd( GATE_ZBD ) ) &&
    nzNetWriteZTK( n2, GATE_ZTK2, NZ_SAVE_LEARNING ) && io_file_cmp( GATE_ZTK1, GATE_ZTK2 ) &&
    gate_run_cmp( net, n2, 5, 0 );
  zAssert( nzNetWriteZBD + nzNetReadZBD (product ganglia and one-to-one nerves), result );
  net_free( n1 );
  net_free( n2 );
  net_free( net );
  remove( GATE_ZTK1 );
  remove( GATE_ZTK2 );
  remove( GATE_ZBD );
}

void assert_gate_struct(void)
{
  nzNet *net, *n0;
  nzGanglion *c;
  seq_t seq;
  double err;
  bool result;
  int id, i;
  const char *coupled[] = { "i", "f", "o", "g", "ig", "fc", "c", "tc", "h", NULL };

  seq_init( &seq );
  net = gate_net( 3, 4, 2, &seq );
  n0 = net_clone( net );
  c = nzNetFindGanglion( net, "c" );
  id = nzNetGanglionInsertNeuron( net, c, 2 );
  result = id == 4 && nzNetCheck( net );
  for( i=0; coupled[i]; i++ )
    if( nzGanglionNeuronNum( nzNetFindGanglion( net, coupled[i] ) ) != 5 ) result = false;
  zAssert( nzNetGanglionInsertNeuron (one-to-one coupling), result && gate_run_cmp( n0, net, 5, 0 ) );
  result = nzNetGradCheck( net, 4, seq_set, &seq, TOL, &err );
  zAssert( nzNetGradCheck (after insertion to coupled ganglia), result );
  eprintf( "(an error message is expected)\n" );
  result = nzNetGanglionDivideNeuron( net, c, 1 ) < 0 && nzNetCheck( net );
  zAssert( nzNetGanglionDivideNeuron (one-to-one coupling is rejected), result );
  result = nzNetGanglionDeleteNeuron( net, nzNetFindGanglion( net, "h" ), 4 ) && nzNetCheck( net );
  for( i=0; coupled[i]; i++ )
    if( nzGanglionNeuronNum( nzNetFindGanglion( net, coupled[i] ) ) != 4 ) result = false;
  zAssert( nzNetGanglionDeleteNeuron (one-to-one coupling), result && gate_run_cmp( n0, net, 5, 0 ) );
  nzNetGanglionReserve( net, c, 8 );
  result = nzNetCheck( net ) && gate_run_cmp( n0, net, 5, 0 ) &&
    nzNetGanglionShrink( net, c ) && nzNetCheck( net ) && gate_run_cmp( n0, net, 5, 0 );
  zAssert( nzNetGanglionReserve + nzNetGanglionShrink (one-to-one coupling), result );
  net_free( n0 );
  net_free( net );
}

/* spatial bias */

#define SPBIAS_ZTK1 "neuz_test_spbias1.ztk"
#define SPBIAS_ZTK2 "neuz_test_spbias2.ztk"
#define SPBIAS_ZBD  "neuz_test_spbias.zbd"

/* a network of an input of 2 channels on 3x2 positions, a hidden ganglion with a spatial bias, and an
 * output ganglion. */
nzNet *spbias_net(void)
{
  nzNet *net;
  nzGanglion *x, *h, *out;
  int sp[] = { 3, 2 };

  net = net_alloc( "spbias" );
  x = nzNetAddInput( net, "in", 2, 2, sp );
  h = nzNetAddGanglion( net, "h", 3, 2, sp, "tanh" );
  out = nzNetAddGanglion( net, "out", 2, 2, sp, "identity" );
  nzNetConnectGanglia( net, x, h, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, h, out, 0, NULL, false, NULL, NULL );
  nzNetSetBiasSpatial( net, h, true );
  nzSynapseInitUniform( nzGanglionBias( h ), -1, 1 );
  nzNetSetLoss( net, out, "squared", NULL );
  return net;
}

/* the outputs of two networks for the same random input. */
bool spbias_run_cmp(nzNet *n1, nzNet *n2, double tol)
{
  nzGanglion *i1, *i2, *o1, *o2;
  int i;

  i1 = nzNetFindGanglion( n1, "in" ); o1 = nzNetFindGanglion( n1, "out" );
  i2 = nzNetFindGanglion( n2, "in" ); o2 = nzNetFindGanglion( n2, "out" );
  for( i=0; i<zTensorElemNum(i1->y); i++ ) i1->y->buf[i] = i2->y->buf[i] = zRandF( -1, 1 );
  nzNetUpdate( n1 );
  nzNetUpdate( n2 );
  for( i=0; i<zTensorElemNum(o1->y); i++ )
    if( fabs( o1->y->buf[i] - o2->y->buf[i] ) > tol ) return false;
  return true;
}

void assert_spbias(void)
{
  nzNet *net, *n1, *n2 = NULL;
  nzGanglion *h;
  seq_t seq;
  double err, u[12], y[12];
  int i;
  bool result;

  /* gradient */
  seq_init( &seq );
  net = spbias_net();
  seq.in = nzNetFindGanglion( net, "in" );
  seq.out = nzNetFindGanglion( net, "out" );
  result = nzGanglionBiasIsSpatial( nzNetFindGanglion( net, "h" ) ) &&
    zTensorElemNum( nzGanglionBias( nzNetFindGanglion( net, "h" ) )->w ) == 3 * 1 * 3 * 2 &&
    nzNetGradCheck( net, 3, seq_set, &seq, TOL, &err );
  zAssert( nzNetSetBiasSpatial + nzNetGradCheck, result );
  /* rejected for a ganglion without spatial axes */
  n1 = net_alloc( "flat" );
  h = nzNetAddGanglion( n1, "h", 2, 0, NULL, "tanh" );
  zAssert( nzNetSetBiasSpatial (rejected without spatial axes), !nzNetSetBiasSpatial( n1, h, true ) && !nzGanglionBiasIsSpatial( h ) );
  net_free( n1 );
  /* conversion: a shared bias is copied to all positions, and the mean is shared */
  h = nzNetFindGanglion( net, "h" );
  nzNetSetBiasSpatial( net, h, false );
  nzSynapseInitUniform( nzGanglionBias( h ), -1, 1 );
  nzNetRefresh( net );
  for( i=0; i<12; i++ ) seq.in->y->buf[i] = u[i] = zRandF( -1, 1 );
  nzNetUpdate( net );
  memcpy( y, seq.out->y->buf, sizeof(double)*12 );
  result = nzNetSetBiasSpatial( net, h, true ) && nzGanglionBiasIsSpatial( h );
  nzNetRefresh( net );
  memcpy( seq.in->y->buf, u, sizeof(double)*12 );
  nzNetUpdate( net );
  for( i=0; i<12; i++ )
    if( fabs( seq.out->y->buf[i] - y[i] ) > TOL ) result = false;
  result = result && nzNetSetBiasSpatial( net, h, false ) && !nzGanglionBiasIsSpatial( h );
  nzNetRefresh( net );
  memcpy( seq.in->y->buf, u, sizeof(double)*12 );
  nzNetUpdate( net );
  for( i=0; i<12; i++ )
    if( fabs( seq.out->y->buf[i] - y[i] ) > TOL ) result = false;
  zAssert( nzNetSetBiasSpatial (conversion), result );
  net_free( net );
  /* insertion of a neuron */
  net = spbias_net();
  h = nzNetFindGanglion( net, "h" );
  result = nzNetGanglionAddNeuron( net, h ) >= 0 && nzNetCheck( net ) &&
    zTensorSize( nzGanglionBias( h )->w, 0 ) == 4;
  zAssert( nzNetGanglionAddNeuron (spatial bias), result );
  net_free( net );
  /* I/O */
  net = spbias_net();
  nzNetWriteZTK( net, SPBIAS_ZTK1, NZ_SAVE_LEARNING );
  n1 = net_read_ztk( SPBIAS_ZTK1 );
  result = n1 && nzNetCheck( n1 ) && nzGanglionBiasIsSpatial( nzNetFindGanglion( n1, "h" ) ) &&
    !nzGanglionBiasIsSpatial( nzNetFindGanglion( n1, "out" ) ) && spbias_run_cmp( net, n1, 0 );
  zAssert( nzNetWriteZTK + nzNetReadZTK (spatial bias), result );
  result = nzNetWriteZBD( net, SPBIAS_ZBD, NZ_SAVE_LEARNING ) && ( n2 = net_read_zbd( SPBIAS_ZBD ) ) &&
    nzNetWriteZTK( n2, SPBIAS_ZTK2, NZ_SAVE_LEARNING ) && io_file_cmp( SPBIAS_ZTK1, SPBIAS_ZTK2 ) &&
    spbias_run_cmp( net, n2, 0 );
  zAssert( nzNetWriteZBD + nzNetReadZBD (spatial bias), result );
  net_free( n1 );
  net_free( n2 );
  net_free( net );
  remove( SPBIAS_ZTK1 );
  remove( SPBIAS_ZTK2 );
  remove( SPBIAS_ZBD );
}

/* self-attention by modulated nerves */

/* a block of self-attention over L positions of an input of D channels with keys of d dimensions:
 *   S = softmax( w K^T Q + w' K^T Q(t-1) ),  O = V S,  n = layernorm( W_o O + x ),  out = g n + b,
 * where Q, K and V are computed from x at each position, and the softmax is over the keys. If prod is
 * true, O is the product of V S and V instead. */
nzNet *attention_net(int dim, int d, int len, bool prod)
{
  nzNet *net;
  nzGanglion *x, *q, *k, *v, *s, *o, *n, *out;
  int sp[1];

  sp[0] = len;
  net = net_alloc( "attention" );
  x = nzNetAddInput( net, "in", dim, 1, sp );
  q = nzNetAddGanglion( net, "q", d, 1, sp, "identity" );
  k = nzNetAddGanglion( net, "k", d, 1, sp, "identity" );
  v = nzNetAddGanglion( net, "v", d, 1, sp, "tanh" );
  s = nzNetAddGanglion( net, "s", len, 1, sp, "softmax" );
  o = nzNetAddGanglion( net, "o", d, 1, sp, "identity" );
  n = nzNetAddGanglion( net, "n", dim, 1, sp, "layernorm" );
  out = nzNetAddGanglion( net, "out", dim, 1, sp, "identity" );
  nzNetConnectGanglia( net, x, q, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, x, k, 0, NULL, false, NULL, NULL );
  nzNetConnectGanglia( net, x, v, 0, NULL, false, NULL, NULL );
  nzNetSetBias( net, s, false );
  nzNetSetBias( net, o, false );
  nzNetSetBias( net, n, false );
  zTensorSetAll( nzNetConnectGangliaMod( net, q, s, k, 0, NULL, true, NULL, NULL )->syn->w, 1/sqrt(d) );
  zTensorSetAll( nzNetConnectGangliaMod( net, q, s, k, 1, NULL, true, NULL, NULL )->syn->w, 0.3 );
  nzNetConnectGangliaMod( net, s, o, v, 0, NULL, false, NULL, NULL );
  if( prod ){
    nzNetSetCombine( net, o, "prod" );
    nzNetConnectGangliaElem( net, v, o, 0, NULL, NULL, NULL );
  }
  nzNetConnectGanglia( net, o, n, 0, NULL, false, NULL, NULL );
  nzNetFreezeSynapse( net, nzNetConnectGangliaElem( net, x, n, 0, NULL, NULL, NULL )->syn ); /* residual */
  nzNetConnectGangliaElem( net, n, out, 0, NULL, NULL, NULL );
  nzNetSetLoss( net, out, "squared", NULL );
  return net;
}

void assert_gradcheck_attention(void)
{
  nzNet *net;
  seq_t seq;
  double err;
  bool result = true;
  int i;

  for( i=0; i<2; i++ ){
    seq_init( &seq );
    net = attention_net( 3, 2, 4, i == 1 );
    seq.in = nzNetFindGanglion( net, "in" );
    seq.out = nzNetFindGanglion( net, "out" );
    nzNetSetBPTT( net, 1, 3 );
    if( !nzNetGradCheck( net, 4, seq_set, &seq, TOL, &err ) ){
      eprintf( "  failed: %s (%g)\n", i == 0 ? "sum" : "prod", err );
      result = false;
    }
    net_free( net );
  }
  zAssert( nzNetGradCheck (self-attention by modulated nerves and layer normalization), result );
}

void attention_jacobian_run(nzNet *net, double hist[][12], int nhist, const double u[])
{
  nzGanglion *in;
  int k;

  in = nzNetFindGanglion( net, "in" );
  nzNetRefresh( net );
  for( k=0; k<nhist; k++ ){
    memcpy( zTensorBufNC( nzGanglionY(in) ), hist[k], sizeof(double)*12 );
    nzNetUpdate( net );
  }
  memcpy( zTensorBufNC( nzGanglionY(in) ), u, sizeof(double)*12 );
  nzNetUpdate( net );
}

void assert_jacobian_attention(void)
{
  nzNet *net;
  nzGanglion *in, *out;
  zMat jac;
  double hist[2][12], u[12], up[12], yp[12], d = 1.0e-6;
  int i, j, c;
  bool result = true;

  for( c=0; c<2; c++ ){
    net = attention_net( 3, 2, 4, c == 1 );
    in = nzNetFindGanglion( net, "in" );
    out = nzNetFindGanglion( net, "out" );
    for( i=0; i<12; i++ ){
      u[i] = zRandF( -1, 1 );
      for( j=0; j<2; j++ ) hist[j][i] = zRandF( -1, 1 );
    }
    jac = zMatAlloc( 12, 12 );
    attention_jacobian_run( net, hist, 2, u );
    nzNetJacobian( net, in, out, jac );
    for( i=0; i<12; i++ ){ /* central difference */
      memcpy( up, u, sizeof(double)*12 );
      up[i] += d;
      attention_jacobian_run( net, hist, 2, up );
      memcpy( yp, zTensorBufNC( nzGanglionY(out) ), sizeof(double)*12 );
      up[i] -= 2*d;
      attention_jacobian_run( net, hist, 2, up );
      for( j=0; j<12; j++ )
        if( fabs( ( yp[j] - zTensorBufNC( nzGanglionY(out) )[j] ) / ( 2*d ) - zMatElemNC(jac,j,i) ) > 1.0e-5 * zMax( 1, fabs( zMatElemNC(jac,j,i) ) ) ) result = false;
    }
    zMatFree( jac );
    net_free( net );
  }
  zAssert( nzNetJacobian (self-attention by modulated nerves), result );
}

void assert_attention_struct(void)
{
  nzNet *net;
  nzGanglion *q, *k, *s;
  bool result;

  net = attention_net( 3, 2, 4, false );
  q = nzNetFindGanglion( net, "q" );
  k = nzNetFindGanglion( net, "k" );
  s = nzNetFindGanglion( net, "s" );
  /* the order of evaluation: the modulator precedes the destination */
  result = k->_order < s->_order && nzNetCheck( net );
  /* inconsistent shapes are rejected */
  result = result && !nzNetConnectGangliaMod( net, q, s, k, 0, NULL, false, NULL, NULL ) &&
    !nzNetConnectGangliaMod( net, q, s, NULL, 0, NULL, true, NULL, NULL );
  zAssert( nzNetConnectGangliaMod, result );
  result = nzNetGanglionAddNeuron( net, q ) < 0 && nzNetGanglionAddNeuron( net, k ) < 0 &&
    nzNetGanglionAddNeuron( net, s ) < 0 && !nzNetDeleteGanglion( net, k ) &&
    nzNetGanglionAddNeuron( net, nzNetFindGanglion( net, "out" ) ) >= 0;
  zAssert( nzNetGanglionAddNeuron (rejected for ganglia connected by a modulated nerve), result );
  zAssert( nzNetWriteZTK (rejected for a modulated nerve), !nzNetWriteZTK( net, "neuz_test_mod.ztk", 0 ) );
  net_free( net );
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
  assert_clone();
  assert_struct();
  assert_divide();
  assert_divide_shared();
  assert_funcgrad();
  assert_rls();
  assert_rate_scale();
  assert_copy_synapse();
  assert_pick();
  assert_init();
  assert_bias();
  assert_gradcheck_conv();
  assert_conv_size();
  assert_jacobian();
  assert_tbptt();
  assert_opt();
  assert_armijo();
  assert_dropout_unit();
  assert_dropout_period();
  assert_dropout_grad();
  assert_dropout_jacobian();
  assert_dropout_io();
  assert_combine();
  assert_gradcheck_gate();
  assert_combine_bias();
  assert_jacobian_gate();
  assert_gate_io();
  assert_gate_struct();
  assert_spbias();
  assert_gradcheck_attention();
  assert_jacobian_attention();
  assert_attention_struct();
  return EXIT_SUCCESS;
}
