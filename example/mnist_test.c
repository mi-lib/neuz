/* a convolutional network that classifies the handwritten digits of the MNIST database.
 *  Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, Gradient-based learning applied to document recognition,
 *  Proceedings of the IEEE, 86(11), pp. 2278-2324, 1998.
 * usage: mnist_test <training images> <training labels> <test images> <test labels>
 * The arguments are the four files of the database in the IDX format decompressed by gunzip, namely,
 * train-images-idx3-ubyte, train-labels-idx1-ubyte, t10k-images-idx3-ubyte and t10k-labels-idx1-ubyte.
 * The network is
 *   input: 1 channel x 28 x 28 pixels (scaled to [0,1])
 *   c1: 8 channels x 14 x 14 by a convolution of the kernel 3, the stride 2 and the padding 1, relu
 *   c2: 16 channels x 7 x 7 by a convolution of the kernel 3, the stride 2 and the padding 1, relu
 *   class: softmax over 10 classes, fully connected to c2
 * Since every training image is learned once in an epoch, the rate of the images told correctly before
 * learning them is an estimate of the accuracy for unseen images during the training. It is printed to
 * stderr with the mean loss and the elapsed time at every interval, and the accuracy for the test images
 * is printed at the end of each epoch.
 * output file for gnuplot:
 *  out_mnist_curve: the learning curve, where each row has the number of images learned, the mean loss
 *                   in an interval and the rate of the images told correctly in the interval.
 *                   plot "out_mnist_curve" u 1:3 w l */
#include <neuz/neuz.h>
#include <time.h>

#define SIZE  28 /* size of an image */
#define CLASS 10 /* number of classes */
#define BATCH 16 /* number of images in a minibatch */
#define EPOCH 1  /* number of epochs */

#define LEARNING_CURVE_FILE "out_mnist_curve"

/* MNIST data set */
typedef struct{
  int num;      /* number of images */
  ubyte *image; /* SIZE x SIZE pixels for each image */
  ubyte *label; /* class of each image */
} mnist_t;

/* a 32-bit unsigned integer in the big-endian order. */
bool idx_read_int(FILE *fp, int *val)
{
  ubyte b[4];

  if( fread( b, 1, 4, fp ) != 4 ) return false;
  *val = ( (int)b[0] << 24 ) | ( (int)b[1] << 16 ) | ( (int)b[2] << 8 ) | (int)b[3];
  return true;
}

/* read a file in the IDX format of unsigned bytes of dim dimensions, where the size of each item (the
 * product of the sizes of the axes except the first) has to be size; returns the data and the number of
 * items. Since the magic number tells the type and the number of dimensions, it detects a wrong order of
 * the arguments. */
ubyte *idx_read(const char *filename, int dim, int size, int *num)
{
  FILE *fp;
  ubyte *data = NULL;
  int magic, len, i, n;

  if( !( fp = fopen( filename, "rb" ) ) ){
    ZOPENERROR( filename );
    return NULL;
  }
  if( !idx_read_int( fp, &magic ) || magic != ( 0x800 | dim ) ){
    ZRUNERROR( "%s: not an IDX file of unsigned bytes of %d dimensions", filename, dim );
    goto TERMINATE;
  }
  for( n=1, i=0; i<dim; i++ ){
    if( !idx_read_int( fp, &len ) ) goto TERMINATE;
    if( i == 0 ) *num = len; else n *= len;
  }
  if( n != size ){
    ZRUNERROR( "%s: unexpected size of an item %d", filename, n );
    goto TERMINATE;
  }
  if( !( data = zAlloc( ubyte, *num * size ) ) ) goto TERMINATE;
  if( fread( data, 1, *num * size, fp ) != (size_t)( *num * size ) ){
    ZRUNERROR( "%s: data are short", filename );
    zFree( data );
  }
 TERMINATE:
  fclose( fp );
  return data;
}

/* read a pair of an image file and a label file. */
bool mnist_read(mnist_t *mnist, const char *imagefile, const char *labelfile)
{
  int num;

  mnist->image = mnist->label = NULL;
  if( !( mnist->image = idx_read( imagefile, 3, SIZE*SIZE, &mnist->num ) ) ||
      !( mnist->label = idx_read( labelfile, 1, 1, &num ) ) ) goto FAILURE;
  if( num != mnist->num ){
    ZRUNERROR( "numbers of images and labels differ (%d / %d)", mnist->num, num );
    goto FAILURE;
  }
  eprintf( "%d images from %s and %s\n", mnist->num, imagefile, labelfile );
  return true;
 FAILURE:
  zFree( mnist->image );
  zFree( mnist->label );
  return false;
}

void mnist_destroy(mnist_t *mnist)
{
  zFree( mnist->image );
  zFree( mnist->label );
}

/* a convolutional network. */
typedef struct{
  nzNet net;
  nzGanglion *in, *out;
} cnn_t;

bool cnn_create(cnn_t *cnn)
{
  nzNet *net = &cnn->net;
  nzGanglion *c1, *c2;
  int size[] = { SIZE, SIZE }, k3[] = { 3, 3 }, s2[] = { 2, 2 }, p1[] = { 1, 1 };

  nzNetInit( net );
  if( !zNameSet( net, "MNIST CNN" ) ||
      !( cnn->in = nzNetAddInput( net, "image", 1, 2, size ) ) ||
      !( c1 = nzNetAddGanglionConv( net, "c1", 8, cnn->in, k3, s2, p1, "relu" ) ) ||
      !( c2 = nzNetAddGanglionConv( net, "c2", 16, c1, k3, s2, p1, "relu" ) ) ||
      !( cnn->out = nzNetAddGanglion( net, "class", CLASS, 0, NULL, "softmax" ) ) ||
      !nzNetConnectGanglia( net, c2, cnn->out, 0, NULL, false, NULL, NULL ) ||
      !nzNetSetLoss( net, cnn->out, "crossentropy", NULL ) ||
      !nzNetSetBPTT( net, BATCH, 1 ) ){ /* a minibatch of BATCH images */
    nzNetDestroy( net );
    return false;
  }
  nzNetTrainer(net)->rate = 0.001;
  eprintf( "%s: %d ganglia, %d nerves, worst-case multiply-adds per image = %g\n",
    zName(net), nzNetGanglionNum(net), nzNetNerveNum(net), nzNetCost( net ) );
  nzNetLockCapacity( net );
  return true;
}

/* run the network for the k-th image of a data set, and learn if requested; returns the loss. */
double cnn_step(cnn_t *cnn, mnist_t *mnist, int k, bool learn)
{
  ubyte *img;
  int i, j;

  img = mnist->image + k*SIZE*SIZE;
  for( i=0; i<SIZE; i++ )
    for( j=0; j<SIZE; j++ ) nzGanglionSetChannelElem2D( cnn->in, 0, i, j, img[i*SIZE+j] / 255.0 );
  for( i=0; i<CLASS; i++ )
    nzGanglionSetTargetElem( cnn->out, i, i == mnist->label[k] ? 1 : 0 );
  nzNetUpdate( &cnn->net );
  return learn ? nzNetTrain( &cnn->net ) : nzNetLoss( &cnn->net );
}

/* the class told by the network. */
int cnn_class(cnn_t *cnn)
{
  int i, c = 0;

  for( i=1; i<CLASS; i++ )
    if( nzGanglionYElem( cnn->out, i ) > nzGanglionYElem( cnn->out, c ) ) c = i;
  return c;
}

/* accuracy for a data set. */
double cnn_accuracy(cnn_t *cnn, mnist_t *mnist)
{
  int k, correct = 0;

  for( k=0; k<mnist->num; k++ ){
    cnn_step( cnn, mnist, k, false );
    if( cnn_class( cnn ) == mnist->label[k] ) correct++;
  }
  return (double)correct / mnist->num;
}

/* train the network in random orders of the training images. */
bool train(cnn_t *cnn, mnist_t *training, mnist_t *test, const char *filename)
{
  const int report_interval = 5000; /* interval of images to report the progress */
  FILE *fp;
  double loss = 0;
  int *order, e, k, i, tmp, count = 0, correct = 0;
  clock_t start;

  if( !( order = zAlloc( int, training->num ) ) ) return false;
  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    zFree( order );
    return false;
  }
  for( k=0; k<training->num; k++ ) order[k] = k;
  start = clock();
  for( e=0; e<EPOCH; e++ ){
    for( k=training->num-1; k>0; k-- ){ /* shuffle */
      i = zRandI( 0, k );
      tmp = order[k]; order[k] = order[i]; order[i] = tmp;
    }
    for( k=0; k<training->num; k++ ){
      loss += cnn_step( cnn, training, order[k], true ); /* the outputs are computed before learning */
      if( cnn_class( cnn ) == training->label[order[k]] ) correct++;
      if( ++count % report_interval == 0 ){
        loss /= report_interval;
        fprintf( fp, "%d %g %g\n", count, loss, (double)correct/report_interval );
        eprintf( "%6d images (%5.1f s): rate %.4f, loss %.4f\n",
          count, (double)( clock() - start ) / CLOCKS_PER_SEC, (double)correct/report_interval, loss );
        loss = 0;
        correct = 0;
      }
    }
    eprintf( "epoch %d: accuracy for %d test images: %g\n", e+1, test->num, cnn_accuracy( cnn, test ) );
  }
  fclose( fp );
  zFree( order );
  return true;
}

int main(int argc, char *argv[])
{
  mnist_t training, test;
  cnn_t cnn;
  int ret = EXIT_FAILURE;

  if( argc < 5 ){
    eprintf( "usage: %s <training images> <training labels> <test images> <test labels>\n", argv[0] );
    return EXIT_FAILURE;
  }
  zRandInit();
  if( !mnist_read( &training, argv[1], argv[2] ) ) return EXIT_FAILURE;
  if( !mnist_read( &test, argv[3], argv[4] ) ) goto TERMINATE1;
  if( !cnn_create( &cnn ) ) goto TERMINATE2;
  if( train( &cnn, &training, &test, LEARNING_CURVE_FILE ) ) ret = EXIT_SUCCESS;
  nzNetDestroy( &cnn.net );
 TERMINATE2:
  mnist_destroy( &test );
 TERMINATE1:
  mnist_destroy( &training );
  return ret;
}
