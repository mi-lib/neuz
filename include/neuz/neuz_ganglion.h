/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_ganglion.h
 * \brief ganglion, namely, a group of neurons.
 * \author Zhidao
 */

#ifndef __NEUZ_GANGLION_H__
#define __NEUZ_GANGLION_H__

#include <neuz/neuz_loss.h>
#include <neuz/neuz_combine.h>
#include <neuz/neuz_synapse.h>

__BEGIN_DECLS

/*! \brief types of ganglia. */
enum{
  NZ_GANGLION_NORMAL = 0, /*!< ganglion that receives nerves */
  NZ_GANGLION_INPUT,      /*!< ganglion whose outputs are given from outside */
  NZ_GANGLION_CONST,      /*!< ganglion of one neuron whose output is always 1 (bias) */
};

/*! \brief the name of the constant ganglion for biases, which every network has internally. It cannot
 * be used as the name of another ganglion. */
#define NZ_BIAS_NAME "bias"

/*! \brief units of dropout. */
enum{
  NZ_DROPOUT_ELEM = 0, /*!< each element */
  NZ_DROPOUT_NEURON,   /*!< each neuron at all spatial positions together */
  NZ_DROPOUT_GANGLION, /*!< the whole ganglion */
};

ZDECL_STRUCT( nzNerve );

/*! \struct nzRLS
 * \brief recursive least squares learner of a ganglion.
 *
 * RLS updates the weights of all trainable dense nerves entering a ganglion so as to minimize the
 * exponentially-forgotten sum of squared errors, sharing one inverse correlation matrix P among them.
 * It is used, for example, to train the readout of a reservoir (FORCE learning).
 *  D. Sussillo and L. F. Abbott, Generating coherent patterns of activity from chaotic neural networks,
 *  Neuron, 63(4), pp. 544--557, 2009.
 * \a lambda is the forgetting factor, and P is initialized as I / \a delta.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzRLS ){
  double lambda, delta;
  zTensor P;
  zTensor _phi, _pphi; /* workspace */
};

/*! \struct nzGanglion
 * \brief ganglion, namely, a group of neurons.
 *
 * A ganglion has the inputs \a z and the outputs \a y of its neurons as tensors of the shape (neuron,
 * spatial axes...). The first axis is the axis of neurons, which can be changed by inserting and
 * deleting neurons, and the other axes are spatial axes (e.g. the axes of an image for convolution).
 * A neuron is identified by an ID that is unique in the ganglion.
 * The inputs z are the combination \a combine of the contributions of the incoming nerves except the
 * bias, to which the bias is added (see nzCombineCom).
 * A ganglion without dynamics computes y = F(z) at the same time, where F is the output function.
 * A ganglion with dynamics has internal states \a x of the shape (state, neuron, spatial axes...), and
 * outputs y = F(x_0), so that it works as a delay in a loop.
 * A loss can be attached to a ganglion with the targets \a target.
 * \a dropout is the rate of dropout by the unit \a dropout_unit (see nzNetSetDropout()).
 * The members are not supposed to be accessed directly; use the macros and functions.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzGanglion ){
  Z_NAMED_CLASS;
  int type;
  zTensor z, y;
  zTensor target, loss_weight;
  const nzCombineCom *combine;
  nzFunc func;
  nzDyn dyn;
  zTensor x;
  nzLoss loss;
  nzRLS *rls;
  double dropout;
  int dropout_unit;
  zIndex id;        /* IDs of neurons */
  zIndex disabled;  /* flags of disabled neurons */
  int id_next;      /* ID to be issued next */
  /* internal workspace */
  zTensorRing _yh, _zh, _xh; /* history */
  zTensorRing _gyh;  /* adjoint of y in a window of BPTT */
  zTensor _gz, _dy;  /* adjoint of z (or a tangent of z) and a tangent of y */
  zTensor _gx, _gxn; /* adjoints of x at the current and the next time */
  int _sp_num;       /* number of spatial positions */
  int *_sp_off;      /* offsets of spatial positions */
  nzNerve **_in;     /* incoming nerves */
  int _in_num;
  int _order;        /* index in the topological order */
  zTensor _mask;     /* mask of dropout */
  zTensorRing _mh;   /* history of masks of dropout in a window of BPTT */
  zTensor _y0;       /* outputs before dropout (workspace) */
  int _mark;         /* mark for structural change */
  zTensor _funcgrad; /* sum of the derivatives of the output function (the null pointer if not used) */
  int _funcgrad_count; /* number of the accumulated derivatives */
  zTensor _c;        /* contributions of nerves and a workspace (m+1, neuron, spatial axes...) for a
                        combination other than the sum (the null pointer for the sum) */
  const double **_cp; /* pointers to the contributions at an element */
  int _c_num;        /* number of the contributions m */
  void (* _input)(nzGanglion *g);  /* computation of the inputs */
  void (* _backward_in)(nzGanglion *g, int k, int kmax, bool accumulate); /* backward of the inputs */
  void (* _jvp_in)(nzGanglion *g); /* tangent of the inputs */
#ifdef __cplusplus
  int neuronNum() const;
  int neuronCapacity() const;
  int capacityLeft() const;
  int rank() const;
  int spatialNum() const;
  bool hasDyn() const;
  bool hasLoss() const;
  bool isSource() const;
  int neuronID(int pos) const;
  int neuronPos(int id) const;
  bool neuronIsDisabled(int pos) const;
  bool setY(const zVec v);
  bool getY(zVec v) const;
  bool setTarget(const zVec v);
  double yElem(int i) const;
  void setYElem(int i, double val);
  double targetElem(int i) const;
  void setTargetElem(int i, double val);
  double channelElem1D(int c, int i) const;
  void setChannelElem1D(int c, int i, double val);
  double targetChannelElem1D(int c, int i) const;
  void setTargetChannelElem1D(int c, int i, double val);
  double channelElem2D(int c, int i, int j) const;
  void setChannelElem2D(int c, int i, int j, double val);
  double targetChannelElem2D(int c, int i, int j) const;
  void setTargetChannelElem2D(int c, int i, int j, double val);
  bool convSpatialSize(const int ksize[], const int stride[], const int pad[], int spatial[]) const;
  void initState();
  zTensor gradY(zTensor view, int shape[], int stride[]) const;
  bool disableNeuron(int id);
  bool enableNeuron(int id);
  void renumber(int *map);
  nzSynapse *bias() const;
  bool biasIsSpatial() const;
  void resetFuncGrad();
  bool getFuncGrad(zVec v) const;
#endif /* __cplusplus */
};

#define nzGanglionType(g)       (g)->type
#define nzGanglionZ(g)          (g)->z
#define nzGanglionY(g)          (g)->y
#define nzGanglionX(g)          (g)->x
#define nzGanglionCombine(g)    (g)->combine
#define nzGanglionFunc(g)       ( &(g)->func )
#define nzGanglionDyn(g)        ( &(g)->dyn )
#define nzGanglionLoss(g)       ( &(g)->loss )
#define nzGanglionTarget(g)     (g)->target
#define nzGanglionLossWeight(g) (g)->loss_weight
#define nzGanglionNeuronNum(g)  zTensorShape( (g)->z, 0 )
#define nzGanglionNeuronCapacity(g) zTensorCapacity( (g)->z, 0 )
#define nzGanglionCapacityLeft(g) zTensorCapacityLeft( (g)->z, 0 )
#define nzGanglionRank(g)       zTensorRank( (g)->z )
#define nzGanglionSpatialNum(g) (g)->_sp_num
#define nzGanglionHasDyn(g)     ( !nzDynIsNone( &(g)->dyn ) )
#define nzGanglionHasLoss(g)    ( !nzLossIsNone( &(g)->loss ) )
#define nzGanglionDropout(g)    (g)->dropout
#define nzGanglionDropoutUnit(g) (g)->dropout_unit
#define nzGanglionIsSource(g)   ( (g)->type != NZ_GANGLION_NORMAL )

/*! \brief access an element of the outputs or the targets of a ganglion of rank 1.
 *
 * nzGanglionYElem() and nzGanglionTargetElem() are the output and the target of the neuron at \a i of a
 * ganglion \a g, respectively. nzGanglionSetYElem() and nzGanglionSetTargetElem() set them for \a val.
 * They are only for a ganglion without spatial axes (e.g. not for an input of an image), where \a i is
 * the position of a neuron (not the ID). The targets exist only for a ganglion with a loss. The range of
 * \a i is not checked.
 */
#define nzGanglionYElem(g,i)              zTensorElem1NC( (g)->y, i )
#define nzGanglionSetYElem(g,i,val)       ( nzGanglionYElem(g,i) = (val) )
#define nzGanglionTargetElem(g,i)         zTensorElem1NC( (g)->target, i )
#define nzGanglionSetTargetElem(g,i,val)  ( nzGanglionTargetElem(g,i) = (val) )

/*! \brief access an element of the outputs or the targets of a ganglion with channels.
 *
 * nzGanglionChannelElem1D() and nzGanglionTargetChannelElem1D() are the output and the target at a
 * spatial position \a i of the channel (neuron) at \a c of a ganglion \a g with one spatial axis (e.g. a
 * signal), respectively. nzGanglionSetChannelElem1D() and nzGanglionSetTargetChannelElem1D() set them
 * for \a val.
 * nzGanglionChannelElem2D(), nzGanglionTargetChannelElem2D(), nzGanglionSetChannelElem2D() and
 * nzGanglionSetTargetChannelElem2D() are those at a spatial position (\a i, \a j) of \a g with two
 * spatial axes (e.g. an image), where \a i and \a j are along the first and the second spatial axes.
 * \a c is the position of a neuron (not the ID). The targets exist only for a ganglion with a loss.
 * The ranges of the indices are not checked.
 */
#define nzGanglionChannelElem1D(g,c,i)              zTensorElem2NC( (g)->y, c, i )
#define nzGanglionSetChannelElem1D(g,c,i,val)       ( nzGanglionChannelElem1D(g,c,i) = (val) )
#define nzGanglionTargetChannelElem1D(g,c,i)        zTensorElem2NC( (g)->target, c, i )
#define nzGanglionSetTargetChannelElem1D(g,c,i,val) ( nzGanglionTargetChannelElem1D(g,c,i) = (val) )
#define nzGanglionChannelElem2D(g,c,i,j)              zTensorElem3NC( (g)->y, c, i, j )
#define nzGanglionSetChannelElem2D(g,c,i,j,val)       ( nzGanglionChannelElem2D(g,c,i,j) = (val) )
#define nzGanglionTargetChannelElem2D(g,c,i,j)        zTensorElem3NC( (g)->target, c, i, j )
#define nzGanglionSetTargetChannelElem2D(g,c,i,j,val) ( nzGanglionTargetChannelElem2D(g,c,i,j) = (val) )

/*! \brief ID of a neuron at a position, and position of a neuron of an ID.
 *
 * nzGanglionNeuronID() returns the ID of the neuron at \a pos of a ganglion \a g.
 * nzGanglionNeuronPos() returns the position of the neuron of ID \a id in \a g, or -1 if not found.
 */
#define nzGanglionNeuronID(g,pos) zIndexElemNC( (g)->id, pos )
__NEUZ_EXPORT int nzGanglionNeuronPos(const nzGanglion *g, int id);

/*! \brief set and get the outputs or the targets of a ganglion of rank 1 by a vector.
 *
 * nzGanglionSetY() copies a vector \a v to the outputs of a ganglion \a g (e.g. an input ganglion).
 * nzGanglionGetY() copies the outputs of \a g to \a v.
 * nzGanglionSetTarget() copies \a v to the targets of \a g.
 * nzGanglionInitState() sets the internal states of \a g for the initial values of its dynamics.
 * The size of \a v has to be the same with the number of elements of \a g.
 * \return
 * They return the true value if they succeed, or the false value if the sizes are different.
 */
__NEUZ_EXPORT bool nzGanglionSetY(nzGanglion *g, const zVec v);
__NEUZ_EXPORT bool nzGanglionGetY(const nzGanglion *g, zVec v);
__NEUZ_EXPORT void nzGanglionInitState(nzGanglion *g);
__NEUZ_EXPORT bool nzGanglionSetTarget(nzGanglion *g, const zVec v);

/*! \brief the gradient of the loss with respect to the outputs of a ganglion.
 *
 * nzGanglionGradY() returns the gradient of the loss with respect to the outputs of a ganglion \a g at
 * the latest time computed by nzNetAccumGrad() or nzNetTrain(), as a view \a view with the arrays
 * \a shape and \a stride prepared by the user (of the rank of \a g).
 * For an input ganglion, it is the vector-Jacobian product of the network, which can be given to
 * another network as the error signal of a linear loss.
 */
__NEUZ_EXPORT zTensor nzGanglionGradY(const nzGanglion *g, zTensor view, int shape[], int stride[]);

/*! \brief disable and enable neurons.
 *
 * nzGanglionDisableNeuron() fixes the output of the neuron of ID \a id of a ganglion \a g at zero and
 * excludes it from learning, and nzGanglionEnableNeuron() undoes it.
 * nzGanglionNeuronIsDisabled() checks if the neuron at \a pos of \a g is disabled.
 * \return
 * nzGanglionDisableNeuron() and nzGanglionEnableNeuron() return the true value if they succeed, or the
 * false value if \a id is not found.
 */
__NEUZ_EXPORT bool nzGanglionDisableNeuron(nzGanglion *g, int id);
__NEUZ_EXPORT bool nzGanglionEnableNeuron(nzGanglion *g, int id);
#define nzGanglionNeuronIsDisabled(g,pos) ( zIndexElemNC( (g)->disabled, pos ) != 0 )

/*! \brief renumber neurons.
 *
 * nzGanglionRenumber() renumbers the IDs of the neurons of a ganglion \a g to 0, 1, ..., n-1 in order.
 * If \a map is not the null pointer, it has to be an array of (the ID to be issued next before
 * renumbering) integers, and the new ID of the neuron of an old ID i is stored to map[i] (-1 for a
 * deleted ID).
 */
__NEUZ_EXPORT void nzGanglionRenumber(nzGanglion *g, int *map);

/*! \brief spatial shape of the result of a convolution.
 *
 * nzGanglionConvSpatialSize() computes the spatial shape of the result of the convolution of a ganglion
 * \a src with kernel sizes \a ksize, strides \a stride and zero paddings \a pad (the null pointers for
 * 1 and 0; the same as those of nzNetConnectGangliaConv()), and stores it to \a spatial, which has to
 * have the size of the number of spatial axes of \a src. The size of each axis is ( l + 2 p - k ) / s + 1
 * rounded down, where l is the size of the axis of \a src, and k, s and p are the kernel size, the stride
 * and the padding.
 * \return
 * nzGanglionConvSpatialSize() returns the false value if \a src has no spatial axes or a kernel is
 * larger than the padded axis. Otherwise, the true value is returned.
 */
__NEUZ_EXPORT bool nzGanglionConvSpatialSize(const nzGanglion *src, const int ksize[], const int stride[], const int pad[], int spatial[]);

/*! \brief statistics of the derivatives of the output function of a ganglion.
 *
 * nzGanglionResetFuncGrad() resets the statistics of the derivatives of the output function of a
 * ganglion \a g, which are enabled by nzNetGanglionEnableFuncGrad().
 * nzGanglionGetFuncGrad() puts the mean of the derivatives of the neurons of \a g into a vector \a v,
 * whose size has to be the number of neurons. \a v is zero if no derivative has been accumulated.
 * \return
 * nzGanglionGetFuncGrad() returns the true value if it succeeds, or the false value if the statistics
 * are not enabled or the size of \a v is wrong.
 */
__NEUZ_EXPORT void nzGanglionResetFuncGrad(nzGanglion *g);
__NEUZ_EXPORT bool nzGanglionGetFuncGrad(const nzGanglion *g, zVec v);

#ifdef __cplusplus
inline int nzGanglion::neuronNum() const { return nzGanglionNeuronNum( this ); }
inline int nzGanglion::neuronCapacity() const { return nzGanglionNeuronCapacity( this ); }
inline int nzGanglion::capacityLeft() const { return nzGanglionCapacityLeft( this ); }
inline int nzGanglion::rank() const { return nzGanglionRank( this ); }
inline int nzGanglion::spatialNum() const { return nzGanglionSpatialNum( this ); }
inline bool nzGanglion::hasDyn() const { return nzGanglionHasDyn( this ); }
inline bool nzGanglion::hasLoss() const { return nzGanglionHasLoss( this ); }
inline bool nzGanglion::isSource() const { return nzGanglionIsSource( this ); }
inline int nzGanglion::neuronID(int pos) const { return nzGanglionNeuronID( this, pos ); }
inline int nzGanglion::neuronPos(int id) const { return nzGanglionNeuronPos( this, id ); }
inline bool nzGanglion::neuronIsDisabled(int pos) const { return nzGanglionNeuronIsDisabled( this, pos ); }
inline bool nzGanglion::setY(const zVec v){ return nzGanglionSetY( this, v ); }
inline bool nzGanglion::getY(zVec v) const { return nzGanglionGetY( this, v ); }
inline bool nzGanglion::setTarget(const zVec v){ return nzGanglionSetTarget( this, v ); }
inline double nzGanglion::yElem(int i) const { return nzGanglionYElem( this, i ); }
inline void nzGanglion::setYElem(int i, double val){ nzGanglionSetYElem( this, i, val ); }
inline double nzGanglion::targetElem(int i) const { return nzGanglionTargetElem( this, i ); }
inline void nzGanglion::setTargetElem(int i, double val){ nzGanglionSetTargetElem( this, i, val ); }
inline double nzGanglion::channelElem1D(int c, int i) const { return nzGanglionChannelElem1D( this, c, i ); }
inline void nzGanglion::setChannelElem1D(int c, int i, double val){ nzGanglionSetChannelElem1D( this, c, i, val ); }
inline double nzGanglion::targetChannelElem1D(int c, int i) const { return nzGanglionTargetChannelElem1D( this, c, i ); }
inline void nzGanglion::setTargetChannelElem1D(int c, int i, double val){ nzGanglionSetTargetChannelElem1D( this, c, i, val ); }
inline double nzGanglion::channelElem2D(int c, int i, int j) const { return nzGanglionChannelElem2D( this, c, i, j ); }
inline void nzGanglion::setChannelElem2D(int c, int i, int j, double val){ nzGanglionSetChannelElem2D( this, c, i, j, val ); }
inline double nzGanglion::targetChannelElem2D(int c, int i, int j) const { return nzGanglionTargetChannelElem2D( this, c, i, j ); }
inline void nzGanglion::setTargetChannelElem2D(int c, int i, int j, double val){ nzGanglionSetTargetChannelElem2D( this, c, i, j, val ); }
inline void nzGanglion::initState(){ nzGanglionInitState( this ); }
inline zTensor nzGanglion::gradY(zTensor view, int shape[], int stride[]) const { return nzGanglionGradY( this, view, shape, stride ); }
inline bool nzGanglion::disableNeuron(int id){ return nzGanglionDisableNeuron( this, id ); }
inline bool nzGanglion::enableNeuron(int id){ return nzGanglionEnableNeuron( this, id ); }
inline void nzGanglion::renumber(int *map = NULL){ nzGanglionRenumber( this, map ); }
inline void nzGanglion::resetFuncGrad(){ nzGanglionResetFuncGrad( this ); }
inline bool nzGanglion::getFuncGrad(zVec v) const { return nzGanglionGetFuncGrad( this, v ); }
inline bool nzGanglion::convSpatialSize(const int ksize[], const int stride[], const int pad[], int spatial[]) const { return nzGanglionConvSpatialSize( this, ksize, stride, pad, spatial ); }
#endif /* __cplusplus */

__END_DECLS

#endif /* __NEUZ_GANGLION_H__ */
