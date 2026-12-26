/* a small vision transformer (ViT) that tells the relative position of two glyphs in an image, compared
 * with the same network without the position embedding.
 * An image of SIZE x SIZE pixels with noise has a cross (X), a ring (O) and a distractor (=) of GLYPH x
 * GLYPH pixels at random positions without overlaps, which are independent of the patches of PATCH x
 * PATCH pixels the image is divided into. The class is whether X is on the left of O, where their
 * horizontal positions differ by at least GAP pixels.
 * The network is
 *   embed: patches -> DIM channels at each patch by a convolution of the kernel and the stride PATCH,
 *          plus the position embedding (a learned bias at each patch)
 *   BLOCK transformer blocks with pre-layer normalization:
 *     x <- x + sum_h W_h attention_h( layernorm(x) ),  x <- x + W_2 relu( W_1 layernorm(x) )
 *   pooling: attention of a learned query over the patches
 *   class: softmax over 2 classes
 *  A. Dosovitskiy et al., An image is worth 16x16 words: Transformers for image recognition at scale,
 *  Proc. of the 9th International Conference on Learning Representations, 2021.
 * Each head of the multi-head self-attention is a set of ganglia q, k, v (KEY channels at each patch),
 * s = softmax(k^T q / sqrt(KEY)) (as many neurons as patches at each patch) and o = v s, where s and o
 * receive modulated nerves of the modulators k and v. Patches are spatial positions of the ganglia.
 * Without the position embedding, the network cannot tell the positions of the patches, since every
 * part of it except the position embedding treats the patches equally.
 * Since every training image is a new one, the rate of the images told correctly before learning them is
 * an estimate of the accuracy for unseen images during the training. It is printed to stderr with the mean
 * loss and the elapsed time at every interval, and the accuracies for test images are printed at the end.
 * output files for gnuplot:
 *  out_vit_curve: the learning curve, where each row has the number of images learned, the mean losses of
 *                 the networks with and without the position embedding in an interval, and their rates
 *                 of the images told correctly in the interval.
 *                 plot "out_vit_curve" u 1:4 w l t "ViT", "" u 1:5 w l t "without position embedding"
 *  out_vit_image: test images, each of which is a block of SIZE rows of SIZE pixels.
 *                 plot "out_vit_image" index 0 matrix w image
 *  out_vit_pool: the weights of the pooling of the patches for the test images, each of which is a block
 *                of SIZE/PATCH rows of SIZE/PATCH values.
 *                plot "out_vit_pool" index 0 matrix w image */
#include <neuz/neuz.h>
#include <time.h>

#define SIZE  24  /* size of an image */
#define PATCH 6   /* size of a patch */
#define GLYPH 5   /* size of a glyph */
#define GAP   3   /* minimum difference of horizontal positions of X and O */
#define GRID  ( SIZE / PATCH )
#define NP    ( GRID * GRID ) /* number of patches */
#define DIM   16  /* number of channels of the embedding */
#define HEAD  2   /* number of heads */
#define KEY   ( DIM / HEAD ) /* number of channels of the keys of a head */
#define BLOCK 2   /* number of transformer blocks */
#define BATCH 16  /* number of images in a minibatch */

#define LEARNING_CURVE_FILE "out_vit_curve"
#define IMAGE_FILE          "out_vit_image"
#define POOL_FILE           "out_vit_pool"

/* glyphs */
static const char *glyph[][GLYPH] = {
  { "X...X", ".X.X.", "..X..", ".X.X.", "X...X" }, /* cross */
  { ".XXX.", "X...X", "X...X", "X...X", ".XXX." }, /* ring */
  { "XXXXX", ".....", "XXXXX", ".....", "XXXXX" }, /* distractor */
};

/* draw a glyph at a position of an image. */
void draw(double img[SIZE][SIZE], int type, int y, int x)
{
  int i, j;

  for( i=0; i<GLYPH; i++ )
    for( j=0; j<GLYPH; j++ )
      if( glyph[type][i][j] == 'X' ) img[y+i][x+j] += 1;
}

/* check if two glyphs at positions are apart by at least one pixel. */
#define apart(y1,x1,y2,x2) ( abs( (y1) - (y2) ) > GLYPH || abs( (x1) - (x2) ) > GLYPH )

/* an image of a cross, a ring and a distractor at random positions; returns the class (1 if the cross is
 * on the left of the ring, 0 otherwise). */
int sample(double img[SIZE][SIZE])
{
  int i, j, yx, xx, yo, xo, yd, xd;

  for( i=0; i<SIZE; i++ )
    for( j=0; j<SIZE; j++ ) img[i][j] = zRandF( -0.2, 0.2 );
  yx = zRandI( 0, SIZE-GLYPH ); xx = zRandI( 0, SIZE-GLYPH );
  do{
    yo = zRandI( 0, SIZE-GLYPH ); xo = zRandI( 0, SIZE-GLYPH );
  } while( abs( xo - xx ) < GAP || !apart( yx, xx, yo, xo ) );
  do{
    yd = zRandI( 0, SIZE-GLYPH ); xd = zRandI( 0, SIZE-GLYPH );
  } while( !apart( yx, xx, yd, xd ) || !apart( yo, xo, yd, xd ) );
  draw( img, 0, yx, xx );
  draw( img, 1, yo, xo );
  draw( img, 2, yd, xd );
  return xx < xo ? 1 : 0;
}

/* a vision transformer. */
typedef struct{
  nzNet net;
  nzGanglion *in, *out, *pool; /* pool: the weights of the pooling */
} vit_t;

/* pass the outputs of a ganglion to another of the same shape through a frozen one-to-one nerve (for a
 * residual connection and the input of a layer normalization). */
bool vit_pass(nzNet *net, nzGanglion *src, nzGanglion *dest)
{
  nzNerve *nerve;

  return ( nerve = nzNetConnectGangliaElem( net, src, dest, 0, NULL, NULL, NULL ) ) &&
         nzNetFreezeSynapse( net, nerve->syn );
}

/* add a ganglion of n neurons on the patches. */
nzGanglion *vit_add(nzNet *net, const char *prefix, const char *suffix, int n, const char *func)
{
  char name[BUFSIZ];
  int sp[] = { GRID, GRID };

  zStrCopy( name, prefix, BUFSIZ );
  zStrCat( name, "_", BUFSIZ );
  zStrCat( name, suffix, BUFSIZ );
  return nzNetAddGanglion( net, name, n, 2, sp, func );
}

/* connect a modulated nerve, the scalar weight of which is fixed. */
bool vit_mod(nzNet *net, nzGanglion *src, nzGanglion *dest, nzGanglion *mod, bool transpose, double w)
{
  nzNerve *nerve;

  if( !( nerve = nzNetConnectGangliaMod( net, src, dest, mod, 0, NULL, transpose, NULL, NULL ) ) ) return false;
  zTensorSetAll( nzSynapseW( nerve->syn ), w );
  return nzNetFreezeSynapse( net, nerve->syn );
}

/* add a head of self-attention from a normalized ganglion n to a residual ganglion r. */
bool vit_head(nzNet *net, const char *prefix, nzGanglion *n, nzGanglion *r)
{
  nzGanglion *q, *k, *v, *s, *o;

  return ( q = vit_add( net, prefix, "q", KEY, "identity" ) ) &&
         ( k = vit_add( net, prefix, "k", KEY, "identity" ) ) &&
         ( v = vit_add( net, prefix, "v", KEY, "identity" ) ) &&
         ( s = vit_add( net, prefix, "s", NP, "softmax" ) ) &&
         ( o = vit_add( net, prefix, "o", KEY, "identity" ) ) &&
         nzNetConnectGanglia( net, n, q, 0, NULL, false, NULL, NULL ) &&
         nzNetConnectGanglia( net, n, k, 0, NULL, false, NULL, NULL ) &&
         nzNetConnectGanglia( net, n, v, 0, NULL, false, NULL, NULL ) &&
         nzNetSetBias( net, s, false ) && nzNetSetBias( net, o, false ) &&
         vit_mod( net, q, s, k, true, 1.0 / sqrt( KEY ) ) && /* s = softmax(k^T q / sqrt(KEY)) */
         vit_mod( net, s, o, v, false, 1.0 ) &&              /* o = v s */
         nzNetConnectGanglia( net, o, r, 0, NULL, false, NULL, NULL );
}

/* add a transformer block to x, and return the output. */
nzGanglion *vit_block(nzNet *net, int b, nzGanglion *x)
{
  char prefix[16];
  nzGanglion *n1, *r1, *n2, *f, *r2;
  int h;

  sprintf( prefix, "b%d", b );
  if( !( n1 = vit_add( net, prefix, "n1", DIM, "layernorm" ) ) ||
      !( r1 = vit_add( net, prefix, "r1", DIM, "identity" ) ) ||
      !( n2 = vit_add( net, prefix, "n2", DIM, "layernorm" ) ) ||
      !( f = vit_add( net, prefix, "f", 2*DIM, "relu" ) ) ||
      !( r2 = vit_add( net, prefix, "r2", DIM, "identity" ) ) ||
      !nzNetSetBias( net, n1, false ) || !nzNetSetBias( net, n2, false ) ||
      !vit_pass( net, x, n1 ) || !vit_pass( net, x, r1 ) ) return NULL;
  for( h=0; h<HEAD; h++ ){
    sprintf( prefix, "b%d_h%d", b, h );
    if( !vit_head( net, prefix, n1, r1 ) ) return NULL;
  }
  if( !vit_pass( net, r1, n2 ) || !vit_pass( net, r1, r2 ) ||
      !nzNetConnectGanglia( net, n2, f, 0, NULL, false, NULL, NULL ) ||
      !nzNetConnectGanglia( net, f, r2, 0, NULL, false, NULL, NULL ) ) return NULL;
  return r2;
}

/* create a vision transformer with or without the position embedding. */
bool vit_create(vit_t *vit, const char *name, bool pos)
{
  nzNet *net = &vit->net;
  nzGanglion *x, *n, *kp, *vp, *query, *pooled;
  int size[] = { SIZE, SIZE }, patch[] = { PATCH, PATCH };
  int b;

  nzNetInit( net );
  if( !zNameSet( net, name ) ||
      !( vit->in = nzNetAddInput( net, "image", 1, 2, size ) ) ||
      !( x = nzNetAddGanglionConv( net, "embed", DIM, vit->in, patch, patch, NULL, "identity" ) ) ||
      ( pos && !nzNetSetBiasSpatial( net, x, true ) ) ) goto FAILURE; /* position embedding */
  for( b=0; b<BLOCK; b++ )
    if( !( x = vit_block( net, b, x ) ) ) goto FAILURE;
  /* pooling by the attention of a learned query, which is given by the bias of a ganglion without inputs */
  if( !( n = vit_add( net, "pool", "n", DIM, "layernorm" ) ) || !nzNetSetBias( net, n, false ) || !vit_pass( net, x, n ) ||
      !( kp = vit_add( net, "pool", "k", DIM, "identity" ) ) ||
      !( vp = vit_add( net, "pool", "v", DIM, "identity" ) ) ||
      !( query = nzNetAddGanglion( net, "pool_q", DIM, 0, NULL, "identity" ) ) ||
      !( vit->pool = nzNetAddGanglion( net, "pool_s", NP, 0, NULL, "softmax" ) ) ||
      !( pooled = nzNetAddGanglion( net, "pool_o", DIM, 0, NULL, "identity" ) ) ||
      !nzNetSetBias( net, vit->pool, false ) || !nzNetSetBias( net, pooled, false ) ||
      !nzNetConnectGanglia( net, n, kp, 0, NULL, false, NULL, NULL ) ||
      !nzNetConnectGanglia( net, n, vp, 0, NULL, false, NULL, NULL ) ||
      !vit_mod( net, query, vit->pool, kp, true, 1.0 / sqrt( DIM ) ) ||
      !vit_mod( net, vit->pool, pooled, vp, false, 1.0 ) ||
      !( vit->out = nzNetAddGanglion( net, "class", 2, 0, NULL, "softmax" ) ) ||
      !nzNetConnectGanglia( net, pooled, vit->out, 0, NULL, false, NULL, NULL ) ||
      !nzNetSetLoss( net, vit->out, "crossentropy", NULL ) ||
      !nzNetSetBPTT( net, BATCH, 1 ) ) goto FAILURE; /* a minibatch of BATCH images */
  nzNetTrainer(net)->rate = 0.001;
  eprintf( "%s: %d ganglia, %d nerves, worst-case multiply-adds per image = %g\n",
    name, nzNetGanglionNum(net), nzNetNerveNum(net), nzNetCost( net ) );
  nzNetLockCapacity( net );
  return true;
 FAILURE:
  nzNetDestroy( net );
  return false;
}

/* run a network for an image, and learn if requested; returns the loss. */
double vit_step(vit_t *vit, double img[SIZE][SIZE], int type, bool learn)
{
  int i, j;

  for( i=0; i<SIZE; i++ )
    for( j=0; j<SIZE; j++ ) nzGanglionSetChannelElem2D( vit->in, 0, i, j, img[i][j] );
  nzGanglionSetTargetElem( vit->out, 0, type == 0 ? 1 : 0 );
  nzGanglionSetTargetElem( vit->out, 1, type == 1 ? 1 : 0 );
  nzNetUpdate( &vit->net );
  return learn ? nzNetTrain( &vit->net ) : nzNetLoss( &vit->net );
}

/* the class told by a network. */
#define vit_class(vit) ( nzGanglionYElem( (vit)->out, 1 ) > 0.5 ? 1 : 0 )

/* accuracy for test images. */
double vit_accuracy(vit_t *vit, int num)
{
  double img[SIZE][SIZE];
  int k, type, correct = 0;

  for( k=0; k<num; k++ ){
    type = sample( img );
    vit_step( vit, img, type, false );
    if( vit_class( vit ) == type ) correct++;
  }
  return (double)correct / num;
}

/* train a network for an image; returns the loss, and counts the image if told correctly before learning. */
double vit_learn(vit_t *vit, double img[SIZE][SIZE], int type, int *correct)
{
  double loss;

  loss = vit_step( vit, img, type, true ); /* the outputs are computed before the weights are updated */
  if( vit_class( vit ) == type ) (*correct)++;
  return loss;
}

/* train the networks on the same images. */
bool train(vit_t *vit, vit_t *nopos, const char *filename)
{
  const int step_num = 120000;      /* number of images for training */
  const int report_interval = 2000; /* interval of images to report the progress */
  const int test_num = 1000;        /* number of test images */
  FILE *fp;
  double img[SIZE][SIZE], l1 = 0, l2 = 0;
  int k, type, c1 = 0, c2 = 0;
  clock_t start;

  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  eprintf( "rates of images told correctly and mean losses (with / without position embedding)\n" );
  start = clock();
  for( k=1; k<=step_num; k++ ){
    type = sample( img );
    l1 += vit_learn( vit, img, type, &c1 );
    l2 += vit_learn( nopos, img, type, &c2 );
    if( k % report_interval == 0 ){
      l1 /= report_interval; l2 /= report_interval;
      fprintf( fp, "%d %g %g %g %g\n", k, l1, l2, (double)c1/report_interval, (double)c2/report_interval );
      eprintf( "%6d images (%5.1f s): rate %.3f / %.3f, loss %.4f / %.4f\n",
        k, (double)( clock() - start ) / CLOCKS_PER_SEC,
        (double)c1/report_interval, (double)c2/report_interval, l1, l2 );
      l1 = l2 = 0;
      c1 = c2 = 0;
    }
  }
  fclose( fp );
  eprintf( "accuracy for %d test images: %g / %g\n", test_num, vit_accuracy( vit, test_num ), vit_accuracy( nopos, test_num ) );
  return true;
}

/* output test images and the weights of the pooling of the patches. */
bool output(vit_t *vit, const char *imagefile, const char *poolfile)
{
  const int num = 4; /* number of test images */
  FILE *fi, *fp;
  double img[SIZE][SIZE];
  int k, i, type;

  if( !( fi = fopen( imagefile, "w" ) ) ){
    ZOPENERROR( imagefile );
    return false;
  }
  if( !( fp = fopen( poolfile, "w" ) ) ){
    ZOPENERROR( poolfile );
    fclose( fi );
    return false;
  }
  for( k=0; k<num; k++ ){
    type = sample( img );
    vit_step( vit, img, type, false );
    eprintf( "test image %d: class %d, told %d\n", k, type, vit_class( vit ) );
    for( i=0; i<SIZE; i++ ) zRawVecValueNLFPrint( fi, img[i], SIZE );
    for( i=0; i<GRID; i++ ) zRawVecValueNLFPrint( fp, zTensorBufNC( nzGanglionY(vit->pool) ) + i*GRID, GRID );
    fprintf( fi, "\n\n" );
    fprintf( fp, "\n\n" );
  }
  fclose( fi );
  fclose( fp );
  return true;
}

int main(int argc, char *argv[])
{
  vit_t vit, nopos;
  int ret = EXIT_FAILURE;

  zRandInit();
  if( !vit_create( &vit, "ViT", true ) ) return EXIT_FAILURE;
  if( !vit_create( &nopos, "ViT without position embedding", false ) ){
    nzNetDestroy( &vit.net );
    return EXIT_FAILURE;
  }
  if( train( &vit, &nopos, LEARNING_CURVE_FILE ) &&
      output( &vit, IMAGE_FILE, POOL_FILE ) ) ret = EXIT_SUCCESS;
  nzNetDestroy( &vit.net );
  nzNetDestroy( &nopos.net );
  return ret;
}
