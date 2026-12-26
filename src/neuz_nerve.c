/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_nerve - types of nerves.
 */

#include <neuz/neuz_nerve_internal.h>

/* A type of a nerve is a table of functions (nzNerveCom). The kernels of the forward and the backward
 * computations are chosen by the prepare function of the type for the shapes of the ganglia, and are
 * kept in the nerve, so that the computation of a time step does not branch on the type or the shapes. */

/* ********************************************************** */
/* common
 * ********************************************************** */

/* check if spatial shapes of two ganglia are the same. */
static bool _nzGanglionSpatialIsEqual(const nzGanglion *g1, const nzGanglion *g2)
{
  int i;

  if( g1->z->rank != g2->z->rank ) return false;
  for( i=1; i<g1->z->rank; i++ )
    if( g1->z->size[i] != g2->z->size[i] ) return false;
  return true;
}

/* axis of the weights that corresponds to the neurons of the destination (0) or the source (1). */
static int _nzNerveAxisDefault(const nzNerve *nerve, bool dest)
{
  return dest ? 0 : 1;
}

/* fan-out of a nerve whose weights have kernel axes after the axes of neurons. */
static int _nzNerveFanOutKernel(const nzNerve *nerve)
{
  int i, n;

  n = nzGanglionNeuronNum( nerve->dest );
  for( i=2; i<nerve->syn->w->rank; i++ ) n *= zTensorSize( nerve->syn->w, i );
  return n;
}

/* range of uniform random initial weights for the fan-in and the fan-out of a nerve (Glorot's method, or
 * He's method for rectified linear units), or zero for a bias. */
static double _nzNerveInitRange(const nzNerve *nerve)
{
  int fan_in, fan_out;

  if( _nzNerveIsBias( nerve ) ) return 0;
  fan_in = nerve->com->fan_in( nerve );
  fan_out = nerve->com->fan_out( nerve );
  if( nerve->dest->func.com == &nz_func_relu || nerve->dest->func.com == &nz_func_leakyrelu )
    return fan_in > 0 ? sqrt( 6.0 / fan_in ) : 0;
  return fan_in + fan_out > 0 ? sqrt( 6.0 / ( fan_in + fan_out ) ) : 0;
}

/* initialize the weights of a nerve by uniform random numbers in the range for its fan-in and fan-out. */
static void _nzNerveInitRandom(nzNerve *nerve)
{
  double r;

  if( _nzNerveIsBias( nerve ) ){
    zTensorZero( nerve->syn->w );
    return;
  }
  r = _nzNerveInitRange( nerve );
  nzSynapseInitUniform( nerve->syn, -r, r );
}

/* random values of the new row of the weights of a nerve entering a new neuron. */
/* (no work array is used so that it works without allocation in a control loop.) */
static void _nzNerveInitRowRandom(nzNerve *nerve, int pos)
{
  zTensor w;
  int axis, i, j, nrow, len, inner, a;
  double r, *p;

  w = nerve->syn->w;
  axis = nerve->com->axis( nerve, true );
  r = _nzNerveInitRange( nerve );
  nrow = zTensorRowNum( w );
  len = zTensorRowLen( w );
  if( axis == w->rank - 1 ){
    for( i=0; i<nrow; i++ ) zTensorRowBufNC( w, i )[pos] = zRandF( -r, r );
    return;
  }
  for( inner=1, a=axis+1; a<w->rank-1; a++ ) inner *= w->size[a];
  for( i=0; i<nrow; i++ ){
    if( ( i / inner ) % w->size[axis] != pos ) continue;
    for( p=zTensorRowBufNC( w, i ), j=0; j<len; j++ ) p[j] = zRandF( -r, r );
  }
}

/* ********************************************************** */
/* product of matrices over spatial positions
 * ********************************************************** */

/* number of spatial positions processed at once by _nzMatMulAdd. */
#define _NZ_MATMUL_BLOCK 32

/* z_i += a sum_j w_ij y_j for i=0,...,nd-1 and j=0,...,ns-1, where w_ij = w[i*wsi+j*wsj], and y_j = y+j*nsy
 * and z_i = z+i*nsz are vectors of np contiguous values. */
/* (the sum is accumulated in a block of spatial positions and added to z at once, so that the result does
 * not depend on the order of nerves entering the same ganglion, as the other kernels.) */
static void _nzMatMulAdd(int nd, int ns, int np, const double *w, int wsi, int wsj, double a, const double *y, int nsy, double *z, int nsz)
{
  int i, j, p, p0, nb;
  const double *yj;
  double *zi, wij, s[_NZ_MATMUL_BLOCK];

  for( p0=0; p0<np; p0+=_NZ_MATMUL_BLOCK ){
    nb = zMin( np - p0, _NZ_MATMUL_BLOCK );
    for( i=0; i<nd; i++ ){
      for( p=0; p<nb; p++ ) s[p] = 0;
      for( j=0; j<ns; j++ ){
        if( ( wij = w[i*wsi+j*wsj] ) == 0 ) continue;
        for( yj=y+j*nsy+p0, p=0; p<nb; p++ ) s[p] += wij * yj[p];
      }
      for( zi=z+i*nsz+p0, p=0; p<nb; p++ ) zi[p] += a * s[p];
    }
  }
}

/* vector-Jacobian product of _nzMatMulAdd for the adjoint gz of z: gw_ij += a gz_i^T y_j (unless gw is
 * the null pointer), and gy_j += a w_ij gz_i (unless gy is the null pointer); returns sum_ij w_ij gz_i^T y_j
 * if dot is true, which is the adjoint of a. */
static double _nzMatMulAddVJP(int nd, int ns, int np, const double *w, int wsi, int wsj, double a, const double *y, int nsy, const double *gz, int nsz, double *gw, double *gy, bool dot)
{
  int i, j, p, wo;
  const double *gzi, *yj;
  double *gyj, s, wij, d = 0;

  for( i=0; i<nd; i++ ){
    gzi = gz + i*nsz;
    for( j=0; j<ns; j++ ){
      wo = i*wsi + j*wsj;
      if( gw || dot ){
        for( yj=y+j*nsy, s=0, p=0; p<np; p++ ) s += gzi[p] * yj[p];
        if( gw ) gw[wo] += a * s;
        d += w[wo] * s;
      }
      if( gy && ( wij = a * w[wo] ) != 0 )
        for( gyj=gy+j*nsy, p=0; p<np; p++ ) gyj[p] += wij * gzi[p];
    }
  }
  return d;
}

/* ********************************************************** */
/* dense nerve
 * ********************************************************** */

/* weight of a dense nerve between ganglia of the same spatial shape. */
#define _nzDenseW(w,transpose,i,j) ( (transpose) ? (w)->buf[(j)*(w)->stride[0]+(i)] : (w)->buf[(i)*(w)->stride[0]+(j)] )

/* forward kernel from a ganglion with spatial axes to a ganglion without spatial axes. */
static void _nzNerveDenseForwardFlat(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const nzGanglion *src = nerve->src;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p;
  const double *wb, *yb;
  double s;

  nd = nzGanglionNeuronNum( nerve->dest );
  ns = nzGanglionNeuronNum( src );
  nsd = _nzGanglionNS( nerve->dest );
  nss = _nzGanglionNS( src );
  for( i=0; i<nd; i++ ){
    for( s=0, j=0; j<ns; j++ ){
      wb = w->buf + i*w->stride[0] + j*w->stride[1];
      yb = ysrc + j*nss;
      for( p=0; p<src->_sp_num; p++ ) s += wb[p] * yb[p];
    }
    zdest[i*nsd] += s;
  }
}

/* forward kernel from a ganglion without spatial axes to a ganglion with spatial axes (broadcast). */
static void _nzNerveDenseForwardBroadcast(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const nzGanglion *dest = nerve->dest;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p;
  double s;

  nd = nzGanglionNeuronNum( dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( dest );
  nss = _nzGanglionNS( nerve->src );
  for( i=0; i<nd; i++ ){
    for( s=0, j=0; j<ns; j++ ) s += _nzDenseW( w, nerve->transpose, i, j ) * ysrc[j*nss];
    for( p=0; p<dest->_sp_num; p++ ) zdest[i*nsd+p] += s;
  }
}

/* forward kernel between ganglia without spatial axes and without transpose. */
static void _nzNerveDenseForwardVec(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j;
  const double *wb;
  double s;

  nd = nzGanglionNeuronNum( nerve->dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( nerve->dest );
  nss = _nzGanglionNS( nerve->src );
  for( i=0; i<nd; i++ ){
    wb = w->buf + i*w->stride[0];
    for( s=0, j=0; j<ns; j++ ) s += wb[j] * ysrc[j*nss];
    zdest[i*nsd] += s;
  }
}

/* backward kernel from a ganglion with spatial axes to a ganglion without spatial axes. */
static void _nzNerveDenseBackwardFlat(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const nzGanglion *src = nerve->src;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p, wi, soff;
  double gzi;

  nd = nzGanglionNeuronNum( nerve->dest );
  ns = nzGanglionNeuronNum( src );
  nsd = _nzGanglionNS( nerve->dest );
  nss = _nzGanglionNS( src );
  for( i=0; i<nd; i++ ){
    if( ( gzi = gz[i*nsd] ) == 0 ) continue;
    for( j=0; j<ns; j++ )
      for( p=0; p<src->_sp_num; p++ ){
        wi = i*w->stride[0] + j*w->stride[1] + p;
        soff = j*nss + p;
        if( gw ) gw[wi] += gzi * ysrc[soff];
        if( gysrc ) gysrc[soff] += w->buf[wi] * gzi;
      }
  }
}

/* backward kernel from a ganglion without spatial axes to a ganglion with spatial axes; the adjoint is
 * summed over all spatial positions. */
static void _nzNerveDenseBackwardBroadcast(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const nzGanglion *dest = nerve->dest;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p, wi;
  double gzi;

  nd = nzGanglionNeuronNum( dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( dest );
  nss = _nzGanglionNS( nerve->src );
  for( i=0; i<nd; i++ ){
    for( gzi=0, p=0; p<dest->_sp_num; p++ ) gzi += gz[i*nsd+p];
    if( gzi == 0 ) continue;
    for( j=0; j<ns; j++ ){
      wi = nerve->transpose ? j*w->stride[0] + i : i*w->stride[0] + j;
      if( gw ) gw[wi] += gzi * ysrc[j*nss];
      if( gysrc ) gysrc[j*nss] += w->buf[wi] * gzi;
    }
  }
}

/* forward kernel between ganglia of the same spatial shape. */
static void _nzNerveDenseForward(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const zTensorStruct *w = nerve->syn->w;

  _nzMatMulAdd( nzGanglionNeuronNum(nerve->dest), nzGanglionNeuronNum(nerve->src), nerve->dest->_sp_num,
    w->buf, nerve->transpose ? 1 : w->stride[0], nerve->transpose ? w->stride[0] : 1, 1,
    ysrc, _nzGanglionNS(nerve->src), zdest, _nzGanglionNS(nerve->dest) );
}

/* backward kernel between ganglia of the same spatial shape (also used between ganglia without spatial axes). */
static void _nzNerveDenseBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const zTensorStruct *w = nerve->syn->w;

  _nzMatMulAddVJP( nzGanglionNeuronNum(nerve->dest), nzGanglionNeuronNum(nerve->src), nerve->dest->_sp_num,
    w->buf, nerve->transpose ? 1 : w->stride[0], nerve->transpose ? w->stride[0] : 1, 1,
    ysrc, _nzGanglionNS(nerve->src), gz, _nzGanglionNS(nerve->dest), gw, gysrc, false );
}

/* the shape and the capacity of the weights of a dense nerve. */
static bool _nzNerveDenseShape(const nzNerve *nerve, int *rank, int shape[], int capacity[])
{
  nzGanglion *src, *dest;
  int i, nsp;

  src = nerve->src;
  dest = nerve->dest;
  shape[0] = nzGanglionNeuronNum(dest);  capacity[0] = nzGanglionNeuronCapacity(dest);
  shape[1] = nzGanglionNeuronNum(src);   capacity[1] = nzGanglionNeuronCapacity(src);
  nsp = src->z->rank - 1;
  if( _nzGanglionSpatialIsEqual( src, dest ) || src->z->rank == 1 ){ /* the latter broadcasts to dest */
    *rank = 2;
    if( nerve->transpose ){
      zSwap( int, shape[0], shape[1] );
      zSwap( int, capacity[0], capacity[1] );
    }
    return true;
  }
  if( dest->z->rank == 1 && !nerve->transpose ){
    for( i=0; i<nsp; i++ ) shape[i+2] = capacity[i+2] = src->z->size[i+1];
    *rank = nsp + 2;
    return true;
  }
  ZRUNERROR( NZ_ERR_SHAPE_MISMATCH, zName(src), zName(dest) );
  return false;
}

/* check if the weights of a dense nerve have the expected shape. */
static bool _nzNerveDenseCheck(const nzNerve *nerve)
{
  const zTensorStruct *w, *sz, *dz;
  int i, nsp;

  w = nerve->syn->w;
  sz = nerve->src->z;
  dz = nerve->dest->z;
  nsp = sz->rank - 1;
  if( dz->rank == 1 && sz->rank > 1 ){
    if( w->rank != nsp + 2 ) return false;
    for( i=0; i<nsp; i++ )
      if( w->size[i+2] != sz->size[i+1] ) return false;
  } else
  if( sz->rank == 1 ){ /* broadcast */
    if( w->rank != 2 ) return false;
  } else{
    if( w->rank != 2 || dz->rank != sz->rank ) return false;
    for( i=1; i<sz->rank; i++ )
      if( sz->size[i] != dz->size[i] ) return false;
  }
  return w->size[nerve->com->axis(nerve,true)] == dz->size[0] && w->size[nerve->com->axis(nerve,false)] == sz->size[0];
}

/* axis of the weights of a dense nerve that corresponds to the neurons of the destination or the source. */
static int _nzNerveDenseAxis(const nzNerve *nerve, bool dest)
{
  if( nerve->transpose ) return dest ? 1 : 0;
  return dest ? 0 : 1;
}

/* fan-in and fan-out of a dense nerve. */
static int _nzNerveDenseFanIn(const nzNerve *nerve)
{
  int n;

  n = nzGanglionNeuronNum( nerve->src );
  if( nerve->dest->z->rank == 1 ) n *= nerve->src->_sp_num;
  return n;
}

static int _nzNerveDenseFanOut(const nzNerve *nerve)
{
  return nzGanglionNeuronNum( nerve->dest );
}

/* choose the kernels of a dense nerve. */
static bool _nzNerveDensePrepare(nzNerve *nerve)
{
  if( nerve->dest->z->rank == 1 && nerve->src->z->rank > 1 ){
    nerve->_forward = _nzNerveDenseForwardFlat;
    nerve->_backward = _nzNerveDenseBackwardFlat;
  } else
  if( nerve->src->z->rank == 1 && nerve->dest->z->rank > 1 ){
    nerve->_forward = _nzNerveDenseForwardBroadcast;
    nerve->_backward = _nzNerveDenseBackwardBroadcast;
  } else{
    nerve->_forward = nerve->dest->_sp_num == 1 && !nerve->transpose ?
      _nzNerveDenseForwardVec : _nzNerveDenseForward;
    nerve->_backward = _nzNerveDenseBackward;
  }
  return true;
}

/* number of multiply-adds of a dense nerve. */
static double _nzNerveDenseCost(const nzNerve *nerve)
{
  double c;

  c = (double)nzGanglionNeuronNum( nerve->dest ) * nzGanglionNeuronNum( nerve->src );
  if( nerve->src->z->rank == 1 && nerve->dest->z->rank > 1 ) /* broadcast */
    return c + (double)nzGanglionNeuronNum( nerve->dest ) * nerve->dest->_sp_num;
  return c * ( nerve->dest->z->rank == 1 ? nerve->src->_sp_num : nerve->dest->_sp_num );
}

const nzNerveCom nz_nerve_dense = {
  "dense",
  _nzNerveDenseShape, _nzNerveDenseCheck, _nzNerveDenseAxis, _nzNerveDenseFanIn, _nzNerveDenseFanOut,
  _nzNerveInitRandom, _nzNerveInitRowRandom, _nzNerveDensePrepare, _nzNerveDenseCost,
};

/* ********************************************************** */
/* convolution nerve
 * ********************************************************** */

/* position of a source element of a convolution; returns false if it is in the zero padding. */
/* p is the index of the destination position and q is the index of the kernel position, both of which
 * are decomposed into indices of axes by division. */
static bool _nzConvSrc(const nzNerve *nerve, int p, int q, int *soff, int *woff)
{
  const zTensorStruct *sz, *dz, *w;
  int a, nsp, o, k, s;

  sz = nerve->src->z;
  dz = nerve->dest->z;
  w = nerve->syn->w;
  nsp = sz->rank - 1;
  *soff = *woff = 0;
  for( a=nsp-1; a>=0; a-- ){
    o = p % dz->size[a+1]; p /= dz->size[a+1];
    k = q % w->size[a+2];  q /= w->size[a+2];
    s = o * nerve->stride[a] - nerve->pad[a] + k;
    if( s < 0 || s >= sz->size[a+1] ) return false;
    *soff += s * sz->stride[a+1];
    *woff += k * w->stride[a+2];
  }
  return true;
}

/* number of kernel positions of a convolution nerve. */
static int _nzConvKernelNum(const nzNerve *nerve)
{
  int a, n = 1;

  for( a=2; a<nerve->syn->w->rank; a++ ) n *= nerve->syn->w->size[a];
  return n;
}

/* the pair of offsets of the source element and the weight for the q-th kernel position at the p-th
 * destination position, prepared by _nzNerveConvPrepare(); the offset of the source is -1 in the zero
 * padding. */
#define _nzConvOff(nerve,nk,p,q) ( (nerve)->_conv_off + 2*( (p)*(nk) + (q) ) )

/* forward kernel of a convolution nerve. */
static void _nzNerveConvForward(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const nzGanglion *dest = nerve->dest;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p, q, nk;
  const int *off;
  const double *wij, *yj;
  double s;

  nd = nzGanglionNeuronNum( dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( dest );
  nss = _nzGanglionNS( nerve->src );
  nk = _nzConvKernelNum( nerve );
  for( p=0; p<dest->_sp_num; p++ ){
    off = _nzConvOff( nerve, nk, p, 0 );
    for( i=0; i<nd; i++ ){
      for( s=0, j=0; j<ns; j++ ){
        wij = w->buf + i*w->stride[0] + j*w->stride[1];
        yj = ysrc + j*nss;
        for( q=0; q<nk; q++ )
          if( off[2*q] >= 0 ) s += wij[off[2*q+1]] * yj[off[2*q]];
      }
      zdest[i*nsd+p] += s;
    }
  }
}

/* backward kernel of a convolution nerve. */
static void _nzNerveConvBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const nzGanglion *dest = nerve->dest;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p, q, nk, wo, so;
  const int *off;
  double gzi;

  nd = nzGanglionNeuronNum( dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( dest );
  nss = _nzGanglionNS( nerve->src );
  nk = _nzConvKernelNum( nerve );
  for( p=0; p<dest->_sp_num; p++ ){
    off = _nzConvOff( nerve, nk, p, 0 );
    for( i=0; i<nd; i++ ){
      if( ( gzi = gz[i*nsd+p] ) == 0 ) continue;
      for( j=0; j<ns; j++ ){
        wo = i*w->stride[0] + j*w->stride[1];
        so = j*nss;
        for( q=0; q<nk; q++ ){
          if( off[2*q] < 0 ) continue;
          if( gw ) gw[wo+off[2*q+1]] += gzi * ysrc[so+off[2*q]];
          if( gysrc ) gysrc[so+off[2*q]] += w->buf[wo+off[2*q+1]] * gzi;
        }
      }
    }
  }
}

/* the shape and the capacity of the weights of a convolution nerve. */
static bool _nzNerveConvShape(const nzNerve *nerve, int *rank, int shape[], int capacity[])
{
  nzGanglion *src, *dest;
  int i, nsp, len;

  src = nerve->src;
  dest = nerve->dest;
  shape[0] = nzGanglionNeuronNum(dest);  capacity[0] = nzGanglionNeuronCapacity(dest);
  shape[1] = nzGanglionNeuronNum(src);   capacity[1] = nzGanglionNeuronCapacity(src);
  nsp = src->z->rank - 1;
  if( nsp == 0 || dest->z->rank != src->z->rank ){
    ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(dest) );
    return false;
  }
  for( i=0; i<nsp; i++ ){
    shape[i+2] = capacity[i+2] = nerve->ksize[i];
    len = _nzConvLen( src->z->size[i+1], nerve->ksize[i], nerve->stride[i], nerve->pad[i] );
    if( len <= 0 || dest->z->size[i+1] != len ){
      ZRUNERROR( NZ_ERR_CONV_SHAPE, zName(dest), zName(src) );
      return false;
    }
  }
  *rank = nsp + 2;
  return true;
}

/* check if the weights of a convolution nerve have the expected shape. */
static bool _nzNerveConvCheck(const nzNerve *nerve)
{
  const zTensorStruct *w, *sz, *dz;
  int i, nsp, len;

  w = nerve->syn->w;
  sz = nerve->src->z;
  dz = nerve->dest->z;
  nsp = sz->rank - 1;
  if( w->rank != nsp + 2 || dz->rank != sz->rank ) return false;
  for( i=0; i<nsp; i++ ){
    len = sz->size[i+1] + 2*nerve->pad[i] - w->size[i+2];
    if( len < 0 || dz->size[i+1] != len / nerve->stride[i] + 1 ) return false;
  }
  return w->size[0] == dz->size[0] && w->size[1] == sz->size[0];
}

/* fan-in of a convolution nerve. */
static int _nzNerveConvFanIn(const nzNerve *nerve)
{
  return nzGanglionNeuronNum( nerve->src ) * _nzConvKernelNum( nerve );
}

/* choose the kernels of a convolution nerve, and prepare the offsets of the source elements and the
 * weights for all pairs of the destination positions and the kernel positions. */
static bool _nzNerveConvPrepare(nzNerve *nerve)
{
  int p, q, nk, *off;

  nk = _nzConvKernelNum( nerve );
  if( !nerve->_conv_off && !( nerve->_conv_off = zAlloc( int, 2*nerve->dest->_sp_num*nk ) ) ){
    ZALLOCERROR();
    return false;
  }
  for( p=0; p<nerve->dest->_sp_num; p++ )
    for( q=0; q<nk; q++ ){
      off = _nzConvOff( nerve, nk, p, q );
      if( !_nzConvSrc( nerve, p, q, &off[0], &off[1] ) ) off[0] = -1;
    }
  nerve->_forward = _nzNerveConvForward;
  nerve->_backward = _nzNerveConvBackward;
  return true;
}

/* number of multiply-adds of a convolution nerve. */
static double _nzNerveConvCost(const nzNerve *nerve)
{
  return (double)nzGanglionNeuronNum( nerve->dest ) * nzGanglionNeuronNum( nerve->src ) *
    nerve->dest->_sp_num * _nzConvKernelNum( nerve );
}

const nzNerveCom nz_nerve_conv = {
  "conv",
  _nzNerveConvShape, _nzNerveConvCheck, _nzNerveAxisDefault, _nzNerveConvFanIn, _nzNerveFanOutKernel,
  _nzNerveInitRandom, _nzNerveInitRowRandom, _nzNerveConvPrepare, _nzNerveConvCost,
};

/* ********************************************************** */
/* one-to-one nerve
 * ********************************************************** */

/* forward kernel of a one-to-one nerve. */
static void _nzNerveElemForward(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const nzGanglion *dest = nerve->dest;
  const double *w = nerve->syn->w->buf;
  int n, ns, i, p, off;

  n = nzGanglionNeuronNum( dest );
  ns = _nzGanglionNS( dest );
  for( i=0; i<n; i++ )
    for( p=0; p<dest->_sp_num; p++ ){
      off = i*ns + p;
      zdest[off] += w[i] * ysrc[off];
    }
}

/* backward kernel of a one-to-one nerve. */
static void _nzNerveElemBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const nzGanglion *dest = nerve->dest;
  const double *w = nerve->syn->w->buf;
  int n, ns, i, p, off;

  n = nzGanglionNeuronNum( dest );
  ns = _nzGanglionNS( dest );
  for( i=0; i<n; i++ )
    for( p=0; p<dest->_sp_num; p++ ){
      off = i*ns + p;
      if( gw ) gw[i] += gz[off] * ysrc[off];
      if( gysrc ) gysrc[off] += w[i] * gz[off];
    }
}

/* the shape and the capacity of the weights of a one-to-one nerve; the two ganglia have to have the same
 * shape and the same stride. */
static bool _nzNerveElemShape(const nzNerve *nerve, int *rank, int shape[], int capacity[])
{
  int i;

  if( !zTensorSizeIsEqual( nerve->src->z, nerve->dest->z ) ) goto FAILURE;
  for( i=0; i<nerve->src->z->rank; i++ )
    if( nerve->src->z->stride[i] != nerve->dest->z->stride[i] ) goto FAILURE;
  *rank = 1;
  shape[0] = nzGanglionNeuronNum( nerve->dest );
  capacity[0] = nzGanglionNeuronCapacity( nerve->dest );
  return true;
 FAILURE:
  ZRUNERROR( NZ_ERR_SHAPE_MISMATCH, zName(nerve->src), zName(nerve->dest) );
  return false;
}

/* check if the weights of a one-to-one nerve have the expected shape. */
static bool _nzNerveElemCheck(const nzNerve *nerve)
{
  int i;

  if( !zTensorSizeIsEqual( nerve->src->z, nerve->dest->z ) ) return false;
  for( i=0; i<nerve->src->z->rank; i++ )
    if( nerve->src->z->stride[i] != nerve->dest->z->stride[i] ) return false;
  return nerve->syn->w->rank == 1 && zTensorSize( nerve->syn->w, 0 ) == nzGanglionNeuronNum( nerve->dest );
}

/* the weights of a one-to-one nerve share the axis of neurons of the destination and the source. */
static int _nzNerveElemAxis(const nzNerve *nerve, bool dest)
{
  return 0;
}

/* fan-in and fan-out of a one-to-one nerve. */
static int _nzNerveElemFan(const nzNerve *nerve)
{
  return 1;
}

/* weights of a one-to-one nerve are initialized to one, namely, the identity map. */
static void _nzNerveElemInit(nzNerve *nerve)
{
  zTensorSetAll( nerve->syn->w, 1 );
}

static void _nzNerveElemInitRow(nzNerve *nerve, int pos)
{
  zTensorElem1NC( nerve->syn->w, pos ) = 1;
}

/* choose the kernels of a one-to-one nerve. */
static bool _nzNerveElemPrepare(nzNerve *nerve)
{
  nerve->_forward = _nzNerveElemForward;
  nerve->_backward = _nzNerveElemBackward;
  return true;
}

/* number of multiply-adds of a one-to-one nerve. */
static double _nzNerveElemCost(const nzNerve *nerve)
{
  return (double)nzGanglionNeuronNum( nerve->dest ) * nerve->dest->_sp_num;
}

const nzNerveCom nz_nerve_elem = {
  "elem",
  _nzNerveElemShape, _nzNerveElemCheck, _nzNerveElemAxis, _nzNerveElemFan, _nzNerveElemFan,
  _nzNerveElemInit, _nzNerveElemInitRow, _nzNerveElemPrepare, _nzNerveElemCost,
};

/* ********************************************************** */
/* spread nerve
 * ********************************************************** */

/* forward kernel of a spread nerve. */
static void _nzNerveSpreadForward(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  const nzGanglion *dest = nerve->dest;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p;
  const double *wb;
  double yj;

  nd = nzGanglionNeuronNum( dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( dest );
  nss = _nzGanglionNS( nerve->src );
  for( i=0; i<nd; i++ )
    for( j=0; j<ns; j++ ){
      if( ( yj = ysrc[j*nss] ) == 0 ) continue;
      wb = w->buf + i*w->stride[0] + j*w->stride[1];
      for( p=0; p<dest->_sp_num; p++ ) zdest[i*nsd+p] += wb[p] * yj;
    }
}

/* backward kernel of a spread nerve. */
static void _nzNerveSpreadBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  const nzGanglion *dest = nerve->dest;
  const zTensorStruct *w = nerve->syn->w;
  int nd, ns, nss, nsd, i, j, p, wi, doff;

  nd = nzGanglionNeuronNum( dest );
  ns = nzGanglionNeuronNum( nerve->src );
  nsd = _nzGanglionNS( dest );
  nss = _nzGanglionNS( nerve->src );
  for( i=0; i<nd; i++ )
    for( j=0; j<ns; j++ )
      for( p=0; p<dest->_sp_num; p++ ){
        doff = i*nsd + p;
        wi = i*w->stride[0] + j*w->stride[1] + p;
        if( gw ) gw[wi] += gz[doff] * ysrc[j*nss];
        if( gysrc ) gysrc[j*nss] += w->buf[wi] * gz[doff];
      }
}

/* the shape and the capacity of the weights of a spread nerve. */
static bool _nzNerveSpreadShape(const nzNerve *nerve, int *rank, int shape[], int capacity[])
{
  const nzGanglion *dest = nerve->dest;
  int i;

  if( nerve->src->z->rank != 1 || dest->z->rank == 1 ){
    ZRUNERROR( NZ_ERR_SHAPE_MISMATCH, zName(nerve->src), zName(dest) );
    return false;
  }
  shape[0] = nzGanglionNeuronNum(dest);        capacity[0] = nzGanglionNeuronCapacity(dest);
  shape[1] = nzGanglionNeuronNum(nerve->src);  capacity[1] = nzGanglionNeuronCapacity(nerve->src);
  for( i=1; i<dest->z->rank; i++ ) shape[i+1] = capacity[i+1] = dest->z->size[i];
  *rank = dest->z->rank + 1;
  return true;
}

/* check if the weights of a spread nerve have the expected shape. */
static bool _nzNerveSpreadCheck(const nzNerve *nerve)
{
  const zTensorStruct *w = nerve->syn->w, *dz = nerve->dest->z;
  int i;

  if( nerve->src->z->rank != 1 || w->rank != dz->rank + 1 ) return false;
  for( i=1; i<dz->rank; i++ )
    if( w->size[i+1] != dz->size[i] ) return false;
  return w->size[0] == dz->size[0] && w->size[1] == nerve->src->z->size[0];
}

static int _nzNerveSpreadFanIn(const nzNerve *nerve)
{
  return nzGanglionNeuronNum( nerve->src );
}

/* choose the kernels of a spread nerve. */
static bool _nzNerveSpreadPrepare(nzNerve *nerve)
{
  nerve->_forward = _nzNerveSpreadForward;
  nerve->_backward = _nzNerveSpreadBackward;
  return true;
}

/* number of multiply-adds of a spread nerve. */
static double _nzNerveSpreadCost(const nzNerve *nerve)
{
  return (double)nzGanglionNeuronNum( nerve->dest ) * nzGanglionNeuronNum( nerve->src ) * nerve->dest->_sp_num;
}

const nzNerveCom nz_nerve_spread = {
  "spread",
  _nzNerveSpreadShape, _nzNerveSpreadCheck, _nzNerveAxisDefault, _nzNerveSpreadFanIn, _nzNerveFanOutKernel,
  _nzNerveInitRandom, _nzNerveInitRowRandom, _nzNerveSpreadPrepare, _nzNerveSpreadCost,
};

/* ********************************************************** */
/* modulated nerve
 * ********************************************************** */

/* forward kernel of a modulated nerve. */
static void _nzNerveModForward(const nzNerve *nerve, const double *ysrc, double *zdest)
{
  int nsm;

  nsm = _nzGanglionNS( nerve->mod );
  _nzMatMulAdd( nzGanglionNeuronNum(nerve->dest), nzGanglionNeuronNum(nerve->src), nerve->dest->_sp_num,
    nerve->_ym, nerve->transpose ? 1 : nsm, nerve->transpose ? nsm : 1, nerve->syn->w->buf[0],
    ysrc, _nzGanglionNS(nerve->src), zdest, _nzGanglionNS(nerve->dest) );
}

/* backward kernel of a modulated nerve, which also propagates the adjoint to the modulator. */
static void _nzNerveModBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc)
{
  int nsm;
  double d;

  nsm = _nzGanglionNS( nerve->mod );
  d = _nzMatMulAddVJP( nzGanglionNeuronNum(nerve->dest), nzGanglionNeuronNum(nerve->src), nerve->dest->_sp_num,
    nerve->_ym, nerve->transpose ? 1 : nsm, nerve->transpose ? nsm : 1, nerve->syn->w->buf[0],
    ysrc, _nzGanglionNS(nerve->src), gz, _nzGanglionNS(nerve->dest), nerve->_gym, gysrc, gw != NULL );
  if( gw ) gw[0] += d;
}

/* check if the ganglia connected by a modulated nerve have consistent shapes. */
static bool _nzNerveModGangliaAreValid(const nzNerve *nerve)
{
  const nzGanglion *mod = nerve->mod;
  int a, b;

  if( !mod || mod->z->rank < 2 || !_nzGanglionSpatialIsEqual( nerve->src, nerve->dest ) ) return false;
  a = nzGanglionNeuronNum( mod );
  b = mod->_sp_num;
  if( nerve->transpose ) zSwap( int, a, b );
  return nzGanglionNeuronNum( nerve->dest ) == a && nzGanglionNeuronNum( nerve->src ) == b;
}

/* the shape of the weight of a modulated nerve (a scalar). */
static bool _nzNerveModShape(const nzNerve *nerve, int *rank, int shape[], int capacity[])
{
  if( !_nzNerveModGangliaAreValid( nerve ) ){
    ZRUNERROR( NZ_ERR_MOD_SHAPE, zName(nerve->src), zName(nerve->dest), nerve->mod ? zName(nerve->mod) : "(null)" );
    return false;
  }
  *rank = 1;
  shape[0] = capacity[0] = 1;
  return true;
}

/* check if the weight of a modulated nerve has the expected shape. */
static bool _nzNerveModCheck(const nzNerve *nerve)
{
  return nerve->syn->w->rank == 1 && zTensorSize( nerve->syn->w, 0 ) == 1 && _nzNerveModGangliaAreValid( nerve );
}

/* a modulated nerve has no axis of the weight along neurons. */
static int _nzNerveModAxis(const nzNerve *nerve, bool dest){ return -1; }

static int _nzNerveModFan(const nzNerve *nerve){ return 1; }

/* the scalar weight of a modulated nerve is initialized to 1. */
static void _nzNerveModInit(nzNerve *nerve)
{
  zTensorSetAll( nerve->syn->w, 1.0 );
}

static void _nzNerveModInitRow(nzNerve *nerve, int pos){}

static bool _nzNerveModPrepare(nzNerve *nerve)
{
  nerve->_forward = _nzNerveModForward;
  nerve->_backward = _nzNerveModBackward;
  return true;
}

/* number of multiply-adds of a modulated nerve. */
static double _nzNerveModCost(const nzNerve *nerve)
{
  return (double)nzGanglionNeuronNum( nerve->dest ) * nzGanglionNeuronNum( nerve->src ) * nerve->dest->_sp_num;
}

const nzNerveCom nz_nerve_mod = {
  "mod",
  _nzNerveModShape, _nzNerveModCheck, _nzNerveModAxis, _nzNerveModFan, _nzNerveModFan,
  _nzNerveModInit, _nzNerveModInitRow, _nzNerveModPrepare, _nzNerveModCost,
};

/* ********************************************************** */
/* nerves entering a ganglion
 * ********************************************************** */

/* set the outputs of the modulator of a nerve k steps before the current time. */
void _nzNerveSetModAt(nzNerve *nerve, int k)
{
  if( !nerve->mod ) return;
  _nzNerveSetMod( nerve, k == 0 ? nerve->mod->y->buf : _nzRingSlot( &nerve->mod->_yh, k-1 ), NULL );
}

/* free a nerve. */
void _nzNerveFree(nzNerve *nerve)
{
  if( !nerve ) return;
  zNameFree( nerve );
  zFree( nerve->ksize );
  zFree( nerve->stride );
  zFree( nerve->pad );
  zFree( nerve->_conv_off );
  zFree( nerve );
}

/* the nerve of the bias of a ganglion. */
nzNerve *_nzGanglionBiasNerve(const nzGanglion *g)
{
  int i;

  for( i=0; i<g->_in_num; i++ )
    if( _nzNerveIsBias( g->_in[i] ) ) return g->_in[i];
  return NULL;
}

/* check if a ganglion has a bias of different values at spatial positions. */
bool nzGanglionBiasIsSpatial(const nzGanglion *g)
{
  nzNerve *nerve;

  return ( nerve = _nzGanglionBiasNerve( g ) ) && nerve->com == &nz_nerve_spread;
}

/* the synapse of the bias of a ganglion. */
nzSynapse *nzGanglionBias(const nzGanglion *g)
{
  nzNerve *nerve;

  return ( nerve = _nzGanglionBiasNerve( g ) ) ? nerve->syn : NULL;
}

/* ********************************************************** */
/* query
 * ********************************************************** */

static const nzNerveCom *_nz_nerve_list[] = {
  &nz_nerve_dense, &nz_nerve_conv, &nz_nerve_elem, &nz_nerve_spread, &nz_nerve_mod, NULL,
};

/* find a built-in type of nerves by its name. */
const nzNerveCom *nzNerveQuery(const char *name)
{
  const nzNerveCom **cp;

  for( cp=_nz_nerve_list; *cp; cp++ )
    if( strcmp( (*cp)->typestr, name ) == 0 ) return *cp;
  ZRUNERROR( NZ_ERR_UNKNOWN_NERVE, name );
  return NULL;
}
