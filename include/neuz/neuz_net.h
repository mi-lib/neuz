/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_net.h
 * \brief neural network of ganglia, nerves and synapses.
 * \author Zhidao
 */

#ifndef __NEUZ_NET_H__
#define __NEUZ_NET_H__

#include <neuz/neuz_trainer.h>

__BEGIN_DECLS

/* ********************************************************** */
/* synapse
 * ********************************************************** */

/*! \struct nzSynapse
 * \brief synapse, namely, a tensor of weights shared by nerves.
 *
 * A synapse holds the weights \a w, the accumulated gradient \a g, and the states \a m and \a v of the
 * optimizer (the null pointers if not used). The weights of a dense nerve are a matrix whose rows and
 * columns correspond to the neurons of the destination and the source ganglia, respectively.
 * \a rate_scale multiplies the learning rate (0 to freeze the weights).
 * The members are not supposed to be modified directly except the values of the weights. Use
 * nzNetSetSynapseRateScale() to change \a rate_scale.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzSynapse ){
  Z_NAMED_CLASS;
  zTensor w;
  zTensor g;
  zTensor m, v;
  double rate_scale;
  int _ref;   /* number of nerves referring the synapse */
  bool _rls;  /* the weights are updated by RLS */
  int _mark;  /* mark for structural change */
};

#define nzSynapseW(s)              (s)->w
#define nzSynapseRateScale(s)      (s)->rate_scale
#define nzSynapseIsFrozen(s)       ( (s)->rate_scale == 0 )

/*! \brief initialize weights of a synapse by random numbers.
 *
 * nzSynapseInitUniform() sets the weights of a synapse \a s for uniform random numbers in [\a min, \a max].
 * nzSynapseInitGlorot() sets the weights of a synapse \a syn for uniform random numbers in [-a, a],
 * where a = sqrt( 6 / ( \a fan_in + \a fan_out ) ).
 *  X. Glorot and Y. Bengio, Understanding the difficulty of training deep feedforward neural networks,
 *  International Conference on Artificial Intelligence and Statistics (AISTATS), pp. 249--256, 2010.
 * nzSynapseInitHe() sets them for uniform random numbers in [-a, a], where a = sqrt( 6 / \a fan_in ),
 * which has the variance 2 / \a fan_in for rectified linear units.
 *  K. He, X. Zhang, S. Ren and J. Sun, Delving deep into rectifiers: Surpassing human-level performance
 *  on ImageNet classification, IEEE International Conference on Computer Vision (ICCV), pp. 1026--1034,
 *  2015.
 */
__NEUZ_EXPORT void nzSynapseInitGlorot(nzSynapse *syn, int fan_in, int fan_out);
__NEUZ_EXPORT void nzSynapseInitHe(nzSynapse *syn, int fan_in);
#define nzSynapseInitUniform(s,min,max) zTensorRandUniform( (s)->w, min, max )

/* ********************************************************** */
/* ganglion
 * ********************************************************** */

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
ZDECL_STRUCT( nzRLS );

/*! \struct nzGanglion
 * \brief ganglion, namely, a group of neurons.
 *
 * A ganglion has the inputs \a z and the outputs \a y of its neurons as tensors of the shape (neuron,
 * spatial axes...). The first axis is the axis of neurons, which can be changed by inserting and
 * deleting neurons, and the other axes are spatial axes (e.g. the axes of an image for convolution).
 * A neuron is identified by an ID that is unique in the ganglion.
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
  void resetFuncGrad();
  bool getFuncGrad(zVec v) const;
#endif /* __cplusplus */
};

#define nzGanglionType(g)       (g)->type
#define nzGanglionZ(g)          (g)->z
#define nzGanglionY(g)          (g)->y
#define nzGanglionX(g)          (g)->x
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

/*! \brief the synapse of the bias of a ganglion.
 *
 * nzGanglionBias() returns the synapse of the bias of a ganglion \a g (see nzNetSetBias()), through
 * which its value and the rate scale are accessed, or the null pointer if \a g has no bias.
 */
__NEUZ_EXPORT nzSynapse *nzGanglionBias(const nzGanglion *g);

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
inline nzSynapse *nzGanglion::bias() const { return nzGanglionBias( this ); }
#endif /* __cplusplus */

/* ********************************************************** */
/* nerve
 * ********************************************************** */

/*! \brief types of nerves. */
enum{
  NZ_NERVE_DENSE = 0, /*!< all-to-all connection between neurons */
  NZ_NERVE_CONV,      /*!< convolution along spatial axes */
};

/*! \struct nzNerve
 * \brief nerve, namely, a connection from a ganglion to another through a synapse with a delay.
 *
 * A nerve adds W y_src(t - delay) to z_dst(t), where W is the weights of the synapse \a syn.
 * A dense nerve between ganglia of the same spatial shape applies W at each spatial position, where the
 * shape of W is (neurons of dst, neurons of src) (or the transpose if \a transpose is true). A dense
 * nerve from a ganglion with spatial axes to a ganglion without spatial axes connects all elements,
 * where the shape of W is (neurons of dst, neurons of src, spatial axes of src...).
 * A convolution nerve applies W of the shape (neurons of dst, neurons of src, kernel sizes...) with
 * strides \a stride and zero paddings \a pad along spatial axes.
 */
ZDEF_DECLED_STRUCT( __NEUZ_CLASS_EXPORT, nzNerve ){
  Z_NAMED_CLASS;
  int type;
  nzGanglion *src, *dst;
  int delay;
  nzSynapse *syn;
  bool transpose;
  int *ksize, *stride, *pad; /* for convolution */
  int *_wsp_off;     /* offsets of spatial positions of weights for a dense nerve from a spatial ganglion */
};

/* ********************************************************** */
/* recursive least squares
 * ********************************************************** */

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
ZDEF_DECLED_STRUCT( __NEUZ_CLASS_EXPORT, nzRLS ){
  double lambda, delta;
  zTensor P;
  zTensor _phi, _pphi; /* workspace */
};

/* ********************************************************** */
/* network
 * ********************************************************** */

/*! \brief flags of what to save. */
#define NZ_SAVE_LEARNING 0x1 /*!< states of the optimizer and RLS */
#define NZ_SAVE_STATE    0x2 /*!< internal states of ganglia */

/*! \struct nzNet
 * \brief neural network.
 *
 * A network consists of ganglia connected by nerves. Every loop has to contain a delay, namely, a nerve
 * with a positive delay or a ganglion with dynamics; a loop without delay (algebraic loop) is an error.
 * \a dt is the time step. \a trainer is the setting and the state of training.
 * The members are not supposed to be accessed directly; use the macros and functions.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzNet ){
  Z_NAMED_CLASS;
  double dt;
  nzTrainer trainer;
  nzGanglion **ganglion;
  int ganglion_num;
  nzNerve **nerve;
  int nerve_num;
  nzSynapse **synapse;
  int synapse_num;
  /* internal workspace */
  nzGanglion **_order; /* ganglia in the order of evaluation */
  double *_work;
  int _work_size;
  int _t;              /* number of steps since refresh */
  int _grad_count;     /* number of accumulated gradients */
  double _loss_sum;    /* sum of the losses of the accumulated gradients */
  int _dropout_t;      /* number of steps since the masks of dropout are drawn */
  bool _dropout_hold;  /* the masks of dropout are held */
  bool _locked;
#ifdef __cplusplus
  nzNet();
  ~nzNet();
  nzNet(const nzNet &) = delete;
  nzNet &operator=(const nzNet &) = delete;
  void init();
  void destroy();
  double getDT() const;
  nzTrainer *getTrainer();
  int getGanglionNum() const;
  nzGanglion *getGanglion(int i) const;
  int getNerveNum() const;
  nzNerve *getNerve(int i) const;
  int getSynapseNum() const;
  nzSynapse *getSynapse(int i) const;
  bool capacityIsLocked() const;
  nzGanglion *findGanglion(const char *name) const;
  nzNerve *findNerve(const char *name) const;
  nzSynapse *findSynapse(const char *name) const;
  int copySynapse(const nzNet *src);
  nzGanglion *addGanglion(const char *name, int n, const char *func);
  nzGanglion *addGanglion(const char *name, int n, int spatial_num, const int spatial[], const char *func);
  nzGanglion *addGanglionConv(const char *name, int n, nzGanglion *src, const int ksize[], const int stride[], const int pad[], const char *func);
  nzGanglion *addInput(const char *name, int n);
  nzGanglion *addInput(const char *name, int n, int spatial_num, const int spatial[]);
  bool setFunc(nzGanglion *g, const char *name, const double *prm);
  bool setDyn(nzGanglion *g, const char *name, const double *prm);
  bool setLoss(nzGanglion *g, const char *name, const double *prm);
  bool setLossWeight(nzGanglion *g);
  bool setRLS(nzGanglion *g, double lambda, double delta);
  bool unsetRLS(nzGanglion *g);
  bool setSynapseRateScale(nzSynapse *syn, double r);
  bool freezeSynapse(nzSynapse *syn);
  bool setDropout(nzGanglion *g, double p, int unit);
  bool setBias(nzGanglion *g, bool bias);
  void enableDropout();
  void disableDropout();
  nzNerve *connectGanglia(nzGanglion *src, nzGanglion *dst, int delay, nzSynapse *syn, bool transpose, const char *name, const char *synname);
  nzNerve *connectGangliaConv(nzGanglion *src, nzGanglion *dst, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, const char *name, const char *synname);
  bool deleteNerve(nzNerve *nerve);
  bool deleteGanglion(nzGanglion *g);
  bool setDT(double dt);
  bool setBPTT(int k, int h);
  bool setTrainType(int type);
  void refresh();
  void update();
  double loss() const;
  double accumGrad();
  bool trainOnce();
  void clearGrad();
  void trainRLS();
  double train();
  double cost() const;
  zMat jacobian(const nzGanglion *in, const nzGanglion *out, zMat jac);
  void lockCapacity();
  void unlockCapacity();
  int addNeuron(nzGanglion *g);
  int insertNeuron(nzGanglion *g, int pos);
  bool deleteNeuron(nzGanglion *g, int id);
  int divideNeuron(nzGanglion *g, int id);
  bool enableFuncGrad(nzGanglion *g);
  void disableFuncGrad(nzGanglion *g);
  int chooseMother(const nzGanglion *g) const;
  bool reserve(nzGanglion *g, int capacity);
  bool shrink(nzGanglion *g);
  bool check() const;
  bool gradCheck(int step, void (* set)(nzNet*, int, void*), void *data, double tol, double *maxerr);
  nzNet *fromZTK(ZTK *ztk, const char *dir);
  nzNet *readZTK(const char *filename);
  void fprintZTK(FILE *fp, int flags) const;
  bool writeZTK(const char *filename, int flags) const;
  nzNet *readZBD(const char *filename);
  bool writeZBD(const char *filename, int flags) const;
  nzNet *clone(nzNet *clone) const;
  nzNet *clone(nzNet &clone) const;
  nzNet *pick(nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, nzNet *sub) const;
  nzNet *pick(nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, nzNet &sub) const;
#endif /* __cplusplus */
};

#define nzNetName(net)          zName(net)
#define nzNetDT(net)            (net)->dt
#define nzNetTrainer(net)  ( &(net)->trainer )
#define nzNetGanglionNum(net)   (net)->ganglion_num
#define nzNetGanglion(net,i)    (net)->ganglion[(i)]
#define nzNetNerveNum(net)      (net)->nerve_num
#define nzNetNerve(net,i)       (net)->nerve[(i)]
#define nzNetSynapseNum(net)    (net)->synapse_num
#define nzNetSynapse(net,i)     (net)->synapse[(i)]
#define nzNetCapacityIsLocked(net) (net)->_locked

/*! \brief initialize and destroy a network.
 *
 * nzNetInit() initializes a network \a net to be empty without a name. The time step is 1, and the
 * setting of training is initialized by nzTrainerInit(). It does not allocate memory. Use zNameSet()
 * to name \a net.
 * nzNetDestroy() destroys all internal objects of \a net, and initializes it again.
 */
__NEUZ_EXPORT void nzNetInit(nzNet *net);
__NEUZ_EXPORT void nzNetDestroy(nzNet *net);

/*! \brief find a ganglion, a nerve and a synapse by name. */
__NEUZ_EXPORT nzGanglion *nzNetFindGanglion(const nzNet *net, const char *name);
__NEUZ_EXPORT nzNerve *nzNetFindNerve(const nzNet *net, const char *name);
__NEUZ_EXPORT nzSynapse *nzNetFindSynapse(const nzNet *net, const char *name);

/*! \brief copy weights of synapses from a network to another.
 *
 * nzNetCopySynapse() copies the weights of synapses of a network \a src to those of the corresponding
 * synapses of another network \a dest. A nerve of \a dest corresponds to a nerve of \a src that has the
 * same type, the same delay, and the source and the destination ganglia of the same names (the first one
 * if there are many), and the synapse of the former corresponds to that of the latter. The biases
 * correspond in the same way, since every network has the constant ganglion for biases of the same name.
 * Synapses of \a dest without corresponding synapses are not changed. The optimizer states are not
 * copied.
 * \return
 * nzNetCopySynapse() returns the number of the synapses of \a dest whose weights are copied. If a
 * synapse of \a dest corresponds to synapses of different shapes or to more than one synapse of \a src,
 * it returns -1 without changing \a dest.
 */
__NEUZ_EXPORT int nzNetCopySynapse(nzNet *dest, const nzNet *src);

/*! \brief add a ganglion to a network.
 *
 * nzNetAddGanglion() adds a ganglion named \a name of \a n neurons to a network \a net. \a spatial_num
 * is the number of spatial axes, and \a spatial is the array of their sizes (the null pointer if
 * \a spatial_num is 0). \a func is the name of the output function.
 * nzNetAddInput() adds an input ganglion, whose outputs are given from outside.
 * A ganglion added by nzNetAddGanglion() has a bias, which is initialized to zero (see nzNetSetBias()).
 * The capacity of the axis of neurons is the same with \a n; use nzNetGanglionReserve() to increase it.
 * A name is required, which must not contain '/', and must be unique in the network.
 * They allocate memory, and fail while the capacity of \a net is locked.
 * \return
 * nzNetAddGanglion() and nzNetAddInput() return a pointer to the new ganglion, or the null pointer if
 * they fail.
 */
__NEUZ_EXPORT nzGanglion *nzNetAddGanglion(nzNet *net, const char *name, int n, int spatial_num, const int spatial[], const char *func);
__NEUZ_EXPORT nzGanglion *nzNetAddInput(nzNet *net, const char *name, int n, int spatial_num, const int spatial[]);

/*! \brief set properties of a ganglion.
 *
 * nzNetSetFunc() sets the output function named \a name with parameters \a prm (the default values if
 * the null pointer is given) to a ganglion \a g in a network \a net.
 * nzNetSetDyn() sets dynamics named \a name with parameters \a prm (the default values if the null
 * pointer is given) to \a g. If \a name is the null pointer, \a g becomes a ganglion without dynamics.
 * The output function is not changed.
 * nzNetSetLoss() attaches a loss function named \a name with parameters \a prm (the default values if
 * the null pointer is given) to \a g, and allocates the targets. If \a name is the null pointer, the
 * loss is detached.
 * nzNetSetLossWeight() allocates the weights of elements of the loss of \a g, all of which are 1.
 * nzNetSetRLS() attaches an RLS learner with a forgetting factor \a lambda and the initial inverse
 * correlation matrix I / \a delta to \a g. \a g has to have the identity output function, no dynamics,
 * no spatial axes and the squared or the linear loss, and all nerves entering \a g with non-frozen
 * synapses have to be dense nerves from ganglia without spatial axes. nzNetUnsetRLS() detaches it.
 * They allocate memory, and fail while the capacity of \a net is locked (except nzNetSetFunc()).
 * \return
 * They return the true value if they succeed, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetSetFunc(nzNet *net, nzGanglion *g, const char *name, const double *prm);
__NEUZ_EXPORT bool nzNetSetDyn(nzNet *net, nzGanglion *g, const char *name, const double *prm);
__NEUZ_EXPORT bool nzNetSetLoss(nzNet *net, nzGanglion *g, const char *name, const double *prm);
__NEUZ_EXPORT bool nzNetSetLossWeight(nzNet *net, nzGanglion *g);
__NEUZ_EXPORT bool nzNetSetRLS(nzNet *net, nzGanglion *g, double lambda, double delta);
__NEUZ_EXPORT bool nzNetUnsetRLS(nzNet *net, nzGanglion *g);

/*! \brief set the scale of the learning rate of a synapse.
 *
 * nzNetSetSynapseRateScale() sets the scale of the learning rate of a synapse \a syn in a network \a net
 * for \a r. The weights of \a syn are frozen if \a r is 0.
 * nzNetFreezeSynapse() freezes the weights of \a syn.
 * Since the synapses learned by RLS learners are those not frozen, freezing or unfreezing \a syn
 * re-prepares the RLS learners, the inverse correlation matrices of which are reset if their sizes
 * change. Freezing or unfreezing allocates memory, and fails while the capacity of \a net is locked.
 * \return
 * They return the true value if they succeed, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetSetSynapseRateScale(nzNet *net, nzSynapse *syn, double r);
#define nzNetFreezeSynapse(net,syn) nzNetSetSynapseRateScale( net, syn, 0 )

/*! \brief dropout of a ganglion.
 *
 * nzNetSetDropout() sets dropout of a ganglion \a g of a network \a net with a rate \a p (0 <= p < 1;
 * 0 for no dropout) by a unit \a unit. While dropout is enabled, nzNetUpdate() multiplies the outputs
 * of \a g by a mask, each unit of which is 0 with the probability \a p and 1/(1-p) otherwise, so that
 * the expected outputs do not change. The gradient flows through the mask in the backward pass.
 * A new mask is drawn every \a dropout_period steps of the setting of training (see nzTrainer) and at
 * the first step after nzNetRefresh(). Holding a mask over a sequence suits a recurrent network.
 *  Y. Gal and Z. Ghahramani, A theoretically grounded application of dropout in recurrent neural
 *  networks, Advances in Neural Information Processing Systems (NIPS), 29, pp. 1019--1027, 2016.
 * The unit is one of the following:
 * NZ_DROPOUT_ELEM: each element is dropped independently.
 *  N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, Dropout: A simple way to
 *  prevent neural networks from overfitting, Journal of Machine Learning Research, 15(56),
 *  pp. 1929--1958, 2014.
 * NZ_DROPOUT_NEURON: each neuron is dropped at all spatial positions together, which suits a ganglion
 * with spatial axes (spatial dropout).
 *  J. Tompson, R. Goroshin, A. Jain, Y. LeCun and C. Bregler, Efficient object localization using
 *  convolutional networks, IEEE Conference on Computer Vision and Pattern Recognition (CVPR),
 *  pp. 648--656, 2015.
 * NZ_DROPOUT_GANGLION: the whole ganglion is dropped. For a ganglion on a path parallel to a skip
 * connection, it drops the path as residual blocks are dropped in stochastic depth.
 *  G. Huang, Y. Sun, Z. Liu, D. Sedra and K. Q. Weinberger, Deep networks with stochastic depth,
 *  European Conference on Computer Vision (ECCV), pp. 646--661, 2016.
 * nzNetEnableDropout() and nzNetDisableDropout() enable and disable dropout of all ganglia of \a net
 * (enabled by default). Disable it to use a trained network without perturbation. Note that dropout
 * also perturbs the outputs of a network that is used in a control loop during online learning.
 * Only a normal ganglion can have dropout, and a ganglion with an RLS learner cannot. An RLS learner
 * uses the outputs of its sources after dropout as they are.
 * nzNetSetDropout() allocates memory, and fails while the capacity of \a net is locked unless \a g
 * already has dropout and \a p is positive.
 * \return
 * nzNetSetDropout() returns the true value if it succeeds, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetSetDropout(nzNet *net, nzGanglion *g, double p, int unit);

/*! \brief bias of a ganglion.
 *
 * nzNetSetBias() gives a bias to a ganglion \a g of a network \a net if \a bias is true, or removes it
 * otherwise. A bias of a ganglion is a nerve from the constant ganglion of the output 1, whose synapse
 * has the shape (neurons of \a g, 1) and is initialized to zero. It adds the same value to all spatial
 * positions of a neuron, namely, a bias of a channel of a convolution layer. Only a normal ganglion can
 * have a bias, which it has by default.
 * nzNetSetBias() allocates memory, and fails while the capacity of \a net is locked.
 * \return
 * nzNetSetBias() returns the true value if it succeeds, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetSetBias(nzNet *net, nzGanglion *g, bool bias);
#define nzNetEnableDropout(net)  ( (net)->trainer.dropout = true )
#define nzNetDisableDropout(net) ( (net)->trainer.dropout = false )

/*! \brief add a nerve to a network.
 *
 * nzNetConnectGanglia() adds a dense nerve from a ganglion \a src to another ganglion \a dst with a delay
 * \a delay (>= 0) to a network \a net. If \a syn is the null pointer, a new synapse named \a synname
 * (the null pointer for no name) is created and initialized by random numbers (by nzSynapseInitHe() if
 * the output function of \a dst is relu or leakyrelu, or nzSynapseInitGlorot() otherwise). Otherwise,
 * \a syn is shared, which is transposed if \a transpose is true.
 * A dense nerve from a ganglion without spatial axes to a ganglion with spatial axes adds the same
 * values at all spatial positions of \a dst (broadcast).
 * \a src cannot be the constant ganglion for biases; use nzNetSetBias() instead.
 * nzNetConnectGangliaConv() adds a convolution nerve with kernel sizes \a ksize, strides \a stride and
 * zero paddings \a pad (all are arrays of the number of spatial axes; the null pointers for 1 and 0).
 * The spatial shape of \a dst has to be that of the result of the convolution.
 * \a name is the name of the nerve (the null pointer for no name).
 * They allocate memory, and fail if the nerve makes an algebraic loop or while the capacity of \a net is
 * locked.
 * \return
 * nzNetConnectGanglia() and nzNetConnectGangliaConv() return a pointer to the new nerve, or the null pointer if
 * they fail.
 */
__NEUZ_EXPORT nzNerve *nzNetConnectGanglia(nzNet *net, nzGanglion *src, nzGanglion *dst, int delay, nzSynapse *syn, bool transpose, const char *name, const char *synname);
__NEUZ_EXPORT nzNerve *nzNetConnectGangliaConv(nzNet *net, nzGanglion *src, nzGanglion *dst, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, const char *name, const char *synname);

/*! \brief spatial shape of the result of a convolution, and a ganglion that receives a convolution.
 *
 * nzGanglionConvSpatialSize() computes the spatial shape of the result of the convolution of a ganglion
 * \a src with kernel sizes \a ksize, strides \a stride and zero paddings \a pad (the same as those of
 * nzNetConnectGangliaConv()), and stores it to \a spatial, which has to have the size of the number of
 * spatial axes of \a src. The size of each axis is ( l + 2 p - k ) / s + 1 rounded down, where l is the
 * size of the axis of \a src, and k, s and p are the kernel size, the stride and the padding.
 * nzNetAddGanglionConv() adds a ganglion named \a name of \a n channels (neurons) with an output function
 * named \a func to a network \a net, the spatial shape of which is computed by
 * nzGanglionConvSpatialSize(), and connects \a src to it by a convolution nerve without delay by
 * nzNetConnectGangliaConv(). The nerve and its synapse have no names.
 * \return
 * nzGanglionConvSpatialSize() returns the false value if \a src has no spatial axes or a kernel is
 * larger than the padded axis. Otherwise, the true value is returned.
 * nzNetAddGanglionConv() returns a pointer to the new ganglion, or the null pointer if it fails, when
 * nothing is added to \a net.
 */
__NEUZ_EXPORT bool nzGanglionConvSpatialSize(const nzGanglion *src, const int ksize[], const int stride[], const int pad[], int spatial[]);
__NEUZ_EXPORT nzGanglion *nzNetAddGanglionConv(nzNet *net, const char *name, int n, nzGanglion *src, const int ksize[], const int stride[], const int pad[], const char *func);

/*! \brief delete a nerve and a ganglion from a network.
 *
 * nzNetDeleteNerve() deletes a nerve \a nerve from a network \a net. The synapse of \a nerve is also
 * deleted if no other nerve refers it.
 * nzNetDeleteGanglion() deletes a ganglion \a g from \a net, which must not be connected by any nerve
 * except its bias. The bias is deleted together.
 * They fail while the capacity of \a net is locked.
 * \return
 * They return the true value if they succeed, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetDeleteNerve(nzNet *net, nzNerve *nerve);
__NEUZ_EXPORT bool nzNetDeleteGanglion(nzNet *net, nzGanglion *g);

/*! \brief set the time step and the setting of BPTT of a network.
 *
 * nzNetSetDT() sets the time step of a network \a net for \a dt.
 * nzNetSetBPTT() sets the window of truncated BPTT for \a h steps (>= 1) and the interval of weight
 * updates for \a k steps (>= 1).
 * nzNetSetTrainType() sets the type of the optimizer, and allocates its states.
 * They allocate memory, and fail while the capacity of \a net is locked.
 * \return
 * They return the true value if they succeed, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetSetDT(nzNet *net, double dt);
__NEUZ_EXPORT bool nzNetSetBPTT(nzNet *net, int k, int h);
__NEUZ_EXPORT bool nzNetSetTrainType(nzNet *net, int type);

/*! \brief run a network.
 *
 * nzNetRefresh() sets the internal states of all ganglia for their initial values, and clears the
 * history. Call it between independent sequences. The accumulated gradient is kept, so that it can be
 * accumulated over sequences in batch learning.
 * nzNetUpdate() advances a network \a net by one time step: the outputs of ganglia with dynamics are
 * computed from their internal states, the inputs and the outputs of ganglia without dynamics are
 * computed in the order of evaluation from the outputs of the source ganglia (given in advance for
 * input ganglia), and then the internal states are advanced.
 * Neither of them allocates memory.
 */
__NEUZ_EXPORT void nzNetRefresh(nzNet *net);
__NEUZ_EXPORT void nzNetUpdate(nzNet *net);

/*! \brief learning of a network.
 *
 * nzNetLoss() returns the sum of the losses of all ganglia with losses at the current time.
 * nzNetAccumGrad() computes the gradient of the current loss with respect to the weights by truncated
 * BPTT, and accumulates it.
 * nzNetTrainOnce() updates the weights once by the optimizer with the accumulated gradient, and clears it.
 * nzNetClearGrad() clears the accumulated gradient, which is needed only to discard it without
 * updating the weights.
 * nzNetTrainRLS() updates the weights of the nerves entering ganglia with RLS learners.
 * nzNetTrain() trains a network for a time step of online learning: it calls nzNetAccumGrad() and
 * nzNetTrainRLS(), and nzNetTrainOnce() every k calls, where k is the interval of weight updates of
 * BPTT. Call it after nzNetUpdate() and setting the targets. For batch learning, call nzNetAccumGrad()
 * for samples and nzNetTrainOnce() after them.
 * With the optimizer NZ_TRAIN_ARMIJO, nzNetTrainOnce() judges the step tried at the previous call by
 * the mean loss of the current batch. If Armijo's condition holds, it accepts the step and tries a new
 * step along the current gradient; otherwise, it shrinks the step and discards the current gradient.
 * The guarantee of the decrease of the loss holds only if every batch consists of the same samples and
 * dropout is disabled. The clipping and the weight decay are not applied. NZ_TRAIN_ARMIJO cannot be
 * used for online learning by nzNetTrain(), which is an error.
 * None of them allocates memory.
 * \return
 * nzNetLoss(), nzNetAccumGrad() and nzNetTrain() return the loss at the current time.
 * nzNetTrainOnce() returns the false value if the step is given up after it has been shrunk
 * NZ_TRAIN_ARMIJO_SHRINK_MAX times, where the weights are restored; it suggests that the learning rate
 * is too large. Otherwise, it returns the true value.
 */
__NEUZ_EXPORT double nzNetLoss(const nzNet *net);
__NEUZ_EXPORT double nzNetAccumGrad(nzNet *net);
__NEUZ_EXPORT bool nzNetTrainOnce(nzNet *net);
__NEUZ_EXPORT void nzNetClearGrad(nzNet *net);
__NEUZ_EXPORT void nzNetTrainRLS(nzNet *net);
__NEUZ_EXPORT double nzNetTrain(nzNet *net);

/*! \brief the worst-case number of multiply-adds in a time step.
 *
 * nzNetCost() estimates the number of multiply-adds of nzNetUpdate() and nzNetTrain() in a time step
 * of a network \a net in the worst case, which helps to choose the window of BPTT for a real-time loop.
 */
__NEUZ_EXPORT double nzNetCost(const nzNet *net);

/*! \brief the Jacobian matrix of the outputs of a ganglion with respect to the outputs of another.
 *
 * nzNetJacobian() computes the Jacobian matrix of the outputs of a ganglion \a out with respect to the
 * outputs of a ganglion \a in at the current time (after nzNetUpdate()), and stores it to \a jac, whose
 * size has to be (the number of elements of \a out) x (the number of elements of \a in). Paths through
 * delays do not contribute, since they affect only later times.
 * It does not allocate memory.
 * \return
 * nzNetJacobian() returns \a jac, or the null pointer if the size of \a jac is wrong.
 */
__NEUZ_EXPORT zMat nzNetJacobian(nzNet *net, const nzGanglion *in, const nzGanglion *out, zMat jac);

/* ********************************************************** */
/* structural change
 * ********************************************************** */

/*! \brief lock and unlock the capacity of a network.
 *
 * While the capacity of a network \a net is locked by nzNetLockCapacity(), no function reallocates
 * memory of \a net; operations that need reallocation fail instead. Insertion and deletion of neurons
 * within the capacity are allowed. nzNetUnlockCapacity() unlocks it.
 */
#define nzNetLockCapacity(net)   ( (net)->_locked = true )
#define nzNetUnlockCapacity(net) ( (net)->_locked = false )

/*! \brief insert, delete and divide neurons.
 *
 * nzNetGanglionAddNeuron() adds a neuron to the end of a ganglion \a g of a network \a net, and
 * nzNetGanglionInsertNeuron() inserts a neuron at \a pos. The weights from the sources to the new neuron
 * are initialized by small random numbers in the same way with a new nerve, and the weights from the
 * new neuron to the destinations are zero, so that the outputs of the network do not change at the
 * moment. The states of the optimizer are zero, and the inverse correlation matrix of an RLS learner is
 * extended by the initial value.
 * nzNetGanglionDeleteNeuron() deletes the neuron of ID \a id from \a g. The inverse correlation matrix of
 * an RLS learner is shrunk by the Schur complement, which is exact.
 * nzNetGanglionDivideNeuron() divides the neuron of ID \a id of \a g into two, as
 *  T. Chen, I. Goodfellow and J. Shlens, Net2Net: Accelerating learning via knowledge transfer,
 *  International Conference on Learning Representations (ICLR), 2016.
 * The new neuron is inserted next to the original one, and copies its incoming weights and states. Each
 * outgoing weight is divided into the two neurons by a random ratio r and 1-r, where |r-1/2| is in
 * [NZ_DIVIDE_RATIO_DEV_MIN, NZ_DIVIDE_RATIO_DEV_MAX], so that the outputs of the network do not change
 * and the two neurons learn differently. The states of the optimizer of the new neuron are zero. Neurons
 * of input ganglia, ganglia with losses and disabled neurons cannot be divided.
 * If a synapse connected to \a g is shared by nerves of other ganglia, the neurons at the same position
 * of those ganglia are inserted, deleted and divided together. A synapse shared by a nerve and a
 * transposed nerve that make it both incoming and outgoing weights of neurons to be divided prevents the
 * division.
 * If the capacity is not enough, they increase it, which fails while the capacity of \a net is locked.
 * All capacities are checked before any change, so that \a net is not changed if they fail.
 * \return
 * nzNetGanglionAddNeuron(), nzNetGanglionInsertNeuron() and nzNetGanglionDivideNeuron() return the ID of
 * the new neuron of \a g, or -1 if they fail. nzNetGanglionDeleteNeuron() returns the true value if it
 * succeeds, or the false value otherwise.
 */
__NEUZ_EXPORT int nzNetGanglionAddNeuron(nzNet *net, nzGanglion *g);
__NEUZ_EXPORT int nzNetGanglionInsertNeuron(nzNet *net, nzGanglion *g, int pos);
__NEUZ_EXPORT bool nzNetGanglionDeleteNeuron(nzNet *net, nzGanglion *g, int id);
__NEUZ_EXPORT int nzNetGanglionDivideNeuron(nzNet *net, nzGanglion *g, int id);

#define NZ_DIVIDE_RATIO_DEV_MIN 0.125
#define NZ_DIVIDE_RATIO_DEV_MAX 0.25

/*! \brief derivatives of the output functions of neurons and the choice of a neuron to be divided.
 *
 * nzNetGanglionEnableFuncGrad() makes a ganglion \a g of a network \a net accumulate the derivative of
 * the output function of each neuron, averaged over the spatial positions, at every nzNetAccumGrad(),
 * namely, during learning. The derivative is evaluated at the input of the output function (the internal
 * state for a ganglion with dynamics). A small derivative means that the neuron is saturated and learns
 * slowly. If the statistics have been already enabled, they are reset. nzNetGanglionEnableFuncGrad()
 * allocates memory, and fails while the capacity of \a net is locked, for an input ganglion and for an
 * output function that is not elementwise (softmax). nzNetGanglionDisableFuncGrad() disables it.
 * nzGanglionResetFuncGrad() resets the statistics of \a g.
 * nzGanglionGetFuncGrad() puts the mean of the derivatives of the neurons of \a g into a vector \a v,
 * whose size has to be the number of neurons. \a v is zero if no derivative has been accumulated.
 * The statistics follow insertion, deletion and division of neurons; a new neuron inserted has no
 * accumulated derivative, and a new neuron divided has the same with the original one. They are neither
 * saved in files nor copied by nzNetClone().
 * nzNetGanglionChooseMother() chooses a neuron of \a g to be divided by nzNetGanglionDivideNeuron(),
 * which maximizes the product of the L2 norm of the outgoing weights and the mean derivative, namely, a
 * neuron that contributes much to the outputs and is not saturated. Disabled neurons are not chosen.
 * \return
 * nzNetGanglionEnableFuncGrad() and nzGanglionGetFuncGrad() return the true value if they succeed, or
 * the false value otherwise.
 * nzNetGanglionChooseMother() returns the ID of the chosen neuron, or -1 if the statistics are not
 * enabled, no derivative has been accumulated, or all neurons are disabled.
 */
__NEUZ_EXPORT bool nzNetGanglionEnableFuncGrad(nzNet *net, nzGanglion *g);
__NEUZ_EXPORT void nzNetGanglionDisableFuncGrad(nzNet *net, nzGanglion *g);
__NEUZ_EXPORT void nzGanglionResetFuncGrad(nzGanglion *g);
__NEUZ_EXPORT bool nzGanglionGetFuncGrad(const nzGanglion *g, zVec v);
__NEUZ_EXPORT int nzNetGanglionChooseMother(const nzNet *net, const nzGanglion *g);

/*! \brief reserve and shrink the capacity of a ganglion.
 *
 * nzNetGanglionReserve() increases the capacity of the axis of neurons of a ganglion \a g of a network
 * \a net to \a capacity, together with the synapses of the nerves connected to \a g and RLS learners.
 * nzNetGanglionShrink() decreases it to the number of neurons. The IDs are not changed.
 * They fail while the capacity of \a net is locked.
 * \return
 * They return the true value if they succeed, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetGanglionReserve(nzNet *net, nzGanglion *g, int capacity);
__NEUZ_EXPORT bool nzNetGanglionShrink(nzNet *net, nzGanglion *g);

/*! \brief check the consistency of a network.
 *
 * nzNetCheck() checks if the shapes of all tensors of a network \a net are consistent with each other.
 * It is called after structural changes automatically. Compile neuZ with __NEUZ_DEBUG to call it in
 * every nzNetUpdate().
 * \return
 * nzNetCheck() returns the true value if \a net is consistent, or the false value otherwise.
 */
__NEUZ_EXPORT bool nzNetCheck(const nzNet *net);

/* ********************************************************** */
/* gradient check
 * ********************************************************** */

/*! \brief check the gradient computed by backpropagation.
 *
 * nzNetGradCheck() compares the gradient of the sum of the losses over \a step time steps with respect
 * to all weights computed by BPTT with the numerical derivatives by Ridders' method (see
 * nzDiffRidders()). Before each time step, \a set( \a net, k, \a data ) is called with the step k to set
 * the inputs and the targets. The network is refreshed before each sequence, and the weights are
 * restored at the end. Elements at kinks are excluded with a warning. The masks of dropout drawn last
 * are held during the check.
 * It allocates memory to extend the window of BPTT temporarily.
 * \return
 * nzNetGradCheck() returns the true value if the absolute difference of every element is within
 * \a tol (1 + |numerical derivative|) plus the estimated error of the numerical derivative, or the
 * false value otherwise. The maximum relative difference is stored to \a maxerr if it is not the null
 * pointer.
 */
__NEUZ_EXPORT bool nzNetGradCheck(nzNet *net, int step, void (* set)(nzNet*, int, void*), void *data, double tol, double *maxerr);

/* ********************************************************** */
/* I/O
 * ********************************************************** */

#define ZTK_TAG_NEUZ_NET                 "neuz::net"
#define ZTK_TAG_NEUZ_GANGLION            "neuz::ganglion"
#define ZTK_TAG_NEUZ_SYNAPSE             "neuz::synapse"
#define ZTK_TAG_NEUZ_NERVE               "neuz::nerve"

#define ZTK_KEY_NEUZ_NET_NAME            "name"
#define ZTK_KEY_NEUZ_NET_ZBD             "zbd"
#define ZTK_KEY_NEUZ_NET_DT              "dt"
#define ZTK_KEY_NEUZ_NET_BPTT            "bptt"
#define ZTK_KEY_NEUZ_NET_TRAINTYPE       "traintype"
#define ZTK_KEY_NEUZ_NET_RATE            "rate"
#define ZTK_KEY_NEUZ_NET_MOMENTUM        "momentum"
#define ZTK_KEY_NEUZ_NET_BETA            "beta"
#define ZTK_KEY_NEUZ_NET_EPS             "eps"
#define ZTK_KEY_NEUZ_NET_DECAY           "decay"
#define ZTK_KEY_NEUZ_NET_CLIP            "clip"
#define ZTK_KEY_NEUZ_NET_SCHEDULE        "schedule"
#define ZTK_KEY_NEUZ_NET_DROPOUT_PERIOD  "dropout_period"
#define ZTK_KEY_NEUZ_NET_STEP            "step"
#define ZTK_KEY_NEUZ_NET_LINESEARCH      "linesearch"

#define ZTK_KEY_NEUZ_GANGLION_NAME       "name"
#define ZTK_KEY_NEUZ_GANGLION_TYPE       "type"
#define ZTK_KEY_NEUZ_GANGLION_SIZE       "size"
#define ZTK_KEY_NEUZ_GANGLION_FUNC       "func"
#define ZTK_KEY_NEUZ_GANGLION_DYN        "dyn"
#define ZTK_KEY_NEUZ_GANGLION_LOSS       "loss"
#define ZTK_KEY_NEUZ_GANGLION_BIAS       "bias"
#define ZTK_KEY_NEUZ_GANGLION_DROPOUT    "dropout"
#define ZTK_KEY_NEUZ_GANGLION_CAPACITY   "capacity"
#define ZTK_KEY_NEUZ_GANGLION_ID         "id"
#define ZTK_KEY_NEUZ_GANGLION_RLS        "rls"
#define ZTK_KEY_NEUZ_GANGLION_LOSSWEIGHT "lossweight"
#define ZTK_KEY_NEUZ_GANGLION_NEXTID     "nextid"
#define ZTK_KEY_NEUZ_GANGLION_DISABLED   "disabled"
#define ZTK_KEY_NEUZ_GANGLION_X          "x"
#define ZTK_KEY_NEUZ_GANGLION_P          "P"

#define ZTK_KEY_NEUZ_SYNAPSE_NAME        "name"
#define ZTK_KEY_NEUZ_SYNAPSE_RATE        "rate"
#define ZTK_KEY_NEUZ_SYNAPSE_VALUE       "value"
#define ZTK_KEY_NEUZ_SYNAPSE_M           "m"
#define ZTK_KEY_NEUZ_SYNAPSE_V           "v"

#define ZTK_KEY_NEUZ_NERVE_NAME          "name"
#define ZTK_KEY_NEUZ_NERVE_FROM          "from"
#define ZTK_KEY_NEUZ_NERVE_TO            "to"
#define ZTK_KEY_NEUZ_NERVE_DELAY         "delay"
#define ZTK_KEY_NEUZ_NERVE_SYNAPSE       "synapse"
#define ZTK_KEY_NEUZ_NERVE_TRANSPOSE     "transpose"
#define ZTK_KEY_NEUZ_NERVE_KERNEL        "kernel"
#define ZTK_KEY_NEUZ_NERVE_STRIDE        "stride"
#define ZTK_KEY_NEUZ_NERVE_PAD           "pad"

/*! \brief read and write a network in ZTK format.
 *
 * A network is described by tags [neuz::net], [neuz::ganglion], [neuz::synapse] and [neuz::nerve].
 * The key "zbd" of [neuz::net] specifies a binary file (relative to the ZTK file) that contains a whole
 * network; it is read first, and then the other tags override it: keys of a ganglion, a synapse or a
 * nerve of the same name (a nerve without a name is identified by the source, the destination and the
 * delay) replace the values, and the others are added. Nothing can be deleted by overriding.
 * A normal ganglion has a bias unless the key "bias" of [neuz::ganglion] is false. The key can also give
 * the name of the synapse of the bias, as "bias: true name". [neuz::nerve] cannot have the constant
 * ganglion for biases as the source.
 *
 * nzNetFromZTK() creates a network \a net from a ZTK format processor \a ztk. \a dir is the directory
 * of the ZTK file, which is used for a relative path of a binary file (the null pointer for the current
 * directory).
 * nzNetReadZTK() creates a network \a net from a ZTK file \a filename.
 * They initialize \a net by nzNetInit() at first, which does not destroy the former contents of \a net,
 * and destroy it if they fail.
 * nzNetFPrintZTK() prints a network \a net in ZTK format to a file \a fp. \a flags is a combination of
 * NZ_SAVE_LEARNING and NZ_SAVE_STATE that specify what to save other than the structure and weights.
 * nzNetWriteZTK() writes \a net to a ZTK file \a filename.
 * \return
 * nzNetFromZTK() and nzNetReadZTK() return \a net, or the null pointer if they fail.
 * nzNetWriteZTK() returns the true value if it succeeds, or the false value otherwise.
 */
__NEUZ_EXPORT nzNet *nzNetFromZTK(nzNet *net, ZTK *ztk, const char *dir);
__NEUZ_EXPORT nzNet *nzNetReadZTK(nzNet *net, const char *filename);
__NEUZ_EXPORT void nzNetFPrintZTK(FILE *fp, const nzNet *net, int flags);
__NEUZ_EXPORT bool nzNetWriteZTK(const nzNet *net, const char *filename, int flags);

/*! \brief read and write a network in a binary file.
 *
 * nzNetWriteZBD() writes a whole network \a net to a binary file \a filename based on the ZBD format of
 * ZEDA. \a flags is the same with nzNetFPrintZTK(). The capacities are not saved.
 * nzNetReadZBD() creates a network \a net from a binary file \a filename.
 * nzNetClone() creates a deep copy \a clone of \a net through binary data on memory, including the
 * states of learning and the internal states (but not the capacities and the history).
 * nzNetPick() creates a network \a sub that is a copy of a part of \a net from \a in_num ganglia \a in
 * to \a out_num ganglia \a out. It traces the nerves backward from \a out, and stops at \a in. \a sub
 * has the ganglia, the nerves and the synapses that are traced, with the same contents as nzNetClone().
 * The ganglia \a in are input ganglia of \a sub without the incoming nerves and the bias. Input ganglia
 * of \a net that are reached without passing \a in are also input ganglia of \a sub. Hence, \a in can
 * be omitted by giving zero to \a in_num if the part to be picked starts from input ganglia of \a net.
 * nzNetReadZBD(), nzNetClone() and nzNetPick() initialize \a net, \a clone and \a sub, respectively,
 * by nzNetInit() at first, which does not destroy the former contents, and destroy them if they fail.
 * \return
 * nzNetWriteZBD() returns the true value if it succeeds, or the false value otherwise.
 * nzNetReadZBD(), nzNetClone() and nzNetPick() return \a net, \a clone and \a sub, respectively, or
 * the null pointer if they fail. nzNetPick() fails if \a in or \a out includes a ganglion that does
 * not belong to \a net or the constant ganglion for biases, or if \a out_num is less than one.
 */
#define NZ_ZBD_VERSION 1
__NEUZ_EXPORT bool nzNetWriteZBD(const nzNet *net, const char *filename, int flags);
__NEUZ_EXPORT nzNet *nzNetReadZBD(nzNet *net, const char *filename);
__NEUZ_EXPORT nzNet *nzNetClone(const nzNet *net, nzNet *clone);
__NEUZ_EXPORT nzNet *nzNetPick(const nzNet *net, nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, nzNet *sub);

#ifdef __cplusplus
inline nzNet::nzNet(){ nzNetInit( this ); }
inline nzNet::~nzNet(){ nzNetDestroy( this ); }
inline void nzNet::init(){ nzNetInit( this ); }
inline void nzNet::destroy(){ nzNetDestroy( this ); }
inline double nzNet::getDT() const { return nzNetDT( this ); }
inline nzTrainer *nzNet::getTrainer(){ return nzNetTrainer( this ); }
inline int nzNet::getGanglionNum() const { return nzNetGanglionNum( this ); }
inline nzGanglion *nzNet::getGanglion(int i) const { return i >= 0 && i < nzNetGanglionNum(this) ? nzNetGanglion( this, i ) : NULL; }
inline int nzNet::getNerveNum() const { return nzNetNerveNum( this ); }
inline nzNerve *nzNet::getNerve(int i) const { return i >= 0 && i < nzNetNerveNum(this) ? nzNetNerve( this, i ) : NULL; }
inline int nzNet::getSynapseNum() const { return nzNetSynapseNum( this ); }
inline nzSynapse *nzNet::getSynapse(int i) const { return i >= 0 && i < nzNetSynapseNum(this) ? nzNetSynapse( this, i ) : NULL; }
inline bool nzNet::capacityIsLocked() const { return nzNetCapacityIsLocked( this ); }
inline nzGanglion *nzNet::findGanglion(const char *name) const { return nzNetFindGanglion( this, name ); }
inline nzNerve *nzNet::findNerve(const char *name) const { return nzNetFindNerve( this, name ); }
inline nzSynapse *nzNet::findSynapse(const char *name) const { return nzNetFindSynapse( this, name ); }
inline int nzNet::copySynapse(const nzNet *src){ return nzNetCopySynapse( this, src ); }
inline nzGanglion *nzNet::addGanglion(const char *name, int n, const char *func){ return nzNetAddGanglion( this, name, n, 0, NULL, func ); }
inline nzGanglion *nzNet::addGanglion(const char *name, int n, int spatial_num, const int spatial[], const char *func){ return nzNetAddGanglion( this, name, n, spatial_num, spatial, func ); }
inline nzGanglion *nzNet::addGanglionConv(const char *name, int n, nzGanglion *src, const int ksize[], const int stride[], const int pad[], const char *func){ return nzNetAddGanglionConv( this, name, n, src, ksize, stride, pad, func ); }
inline nzGanglion *nzNet::addInput(const char *name, int n){ return nzNetAddInput( this, name, n, 0, NULL ); }
inline nzGanglion *nzNet::addInput(const char *name, int n, int spatial_num, const int spatial[]){ return nzNetAddInput( this, name, n, spatial_num, spatial ); }
inline bool nzNet::setFunc(nzGanglion *g, const char *name, const double *prm = NULL){ return nzNetSetFunc( this, g, name, prm ); }
inline bool nzNet::setDyn(nzGanglion *g, const char *name, const double *prm = NULL){ return nzNetSetDyn( this, g, name, prm ); }
inline bool nzNet::setLoss(nzGanglion *g, const char *name, const double *prm = NULL){ return nzNetSetLoss( this, g, name, prm ); }
inline bool nzNet::setLossWeight(nzGanglion *g){ return nzNetSetLossWeight( this, g ); }
inline bool nzNet::setRLS(nzGanglion *g, double lambda, double delta){ return nzNetSetRLS( this, g, lambda, delta ); }
inline bool nzNet::unsetRLS(nzGanglion *g){ return nzNetUnsetRLS( this, g ); }
inline bool nzNet::setSynapseRateScale(nzSynapse *syn, double r){ return nzNetSetSynapseRateScale( this, syn, r ); }
inline bool nzNet::freezeSynapse(nzSynapse *syn){ return nzNetFreezeSynapse( this, syn ); }
inline bool nzNet::setDropout(nzGanglion *g, double p, int unit){ return nzNetSetDropout( this, g, p, unit ); }
inline bool nzNet::setBias(nzGanglion *g, bool bias){ return nzNetSetBias( this, g, bias ); }
inline void nzNet::enableDropout(){ nzNetEnableDropout( this ); }
inline void nzNet::disableDropout(){ nzNetDisableDropout( this ); }
inline nzNerve *nzNet::connectGanglia(nzGanglion *src, nzGanglion *dst, int delay = 0, nzSynapse *syn = NULL, bool transpose = false, const char *name = NULL, const char *synname = NULL){ return nzNetConnectGanglia( this, src, dst, delay, syn, transpose, name, synname ); }
inline nzNerve *nzNet::connectGangliaConv(nzGanglion *src, nzGanglion *dst, int delay, const int ksize[], const int stride[] = NULL, const int pad[] = NULL, nzSynapse *syn = NULL, const char *name = NULL, const char *synname = NULL){ return nzNetConnectGangliaConv( this, src, dst, delay, ksize, stride, pad, syn, name, synname ); }
inline bool nzNet::deleteNerve(nzNerve *nerve){ return nzNetDeleteNerve( this, nerve ); }
inline bool nzNet::deleteGanglion(nzGanglion *g){ return nzNetDeleteGanglion( this, g ); }
inline bool nzNet::setDT(double dt){ return nzNetSetDT( this, dt ); }
inline bool nzNet::setBPTT(int k, int h){ return nzNetSetBPTT( this, k, h ); }
inline bool nzNet::setTrainType(int type){ return nzNetSetTrainType( this, type ); }
inline void nzNet::refresh(){ nzNetRefresh( this ); }
inline void nzNet::update(){ nzNetUpdate( this ); }
inline double nzNet::loss() const { return nzNetLoss( this ); }
inline double nzNet::accumGrad(){ return nzNetAccumGrad( this ); }
inline bool nzNet::trainOnce(){ return nzNetTrainOnce( this ); }
inline void nzNet::clearGrad(){ nzNetClearGrad( this ); }
inline void nzNet::trainRLS(){ nzNetTrainRLS( this ); }
inline double nzNet::train(){ return nzNetTrain( this ); }
inline double nzNet::cost() const { return nzNetCost( this ); }
inline zMat nzNet::jacobian(const nzGanglion *in, const nzGanglion *out, zMat jac){ return nzNetJacobian( this, in, out, jac ); }
inline void nzNet::lockCapacity(){ nzNetLockCapacity( this ); }
inline void nzNet::unlockCapacity(){ nzNetUnlockCapacity( this ); }
inline int nzNet::addNeuron(nzGanglion *g){ return nzNetGanglionAddNeuron( this, g ); }
inline int nzNet::insertNeuron(nzGanglion *g, int pos){ return nzNetGanglionInsertNeuron( this, g, pos ); }
inline bool nzNet::deleteNeuron(nzGanglion *g, int id){ return nzNetGanglionDeleteNeuron( this, g, id ); }
inline int nzNet::divideNeuron(nzGanglion *g, int id){ return nzNetGanglionDivideNeuron( this, g, id ); }
inline bool nzNet::enableFuncGrad(nzGanglion *g){ return nzNetGanglionEnableFuncGrad( this, g ); }
inline void nzNet::disableFuncGrad(nzGanglion *g){ nzNetGanglionDisableFuncGrad( this, g ); }
inline int nzNet::chooseMother(const nzGanglion *g) const { return nzNetGanglionChooseMother( this, g ); }
inline void nzGanglion::resetFuncGrad(){ nzGanglionResetFuncGrad( this ); }
inline bool nzGanglion::getFuncGrad(zVec v) const { return nzGanglionGetFuncGrad( this, v ); }
inline bool nzGanglion::convSpatialSize(const int ksize[], const int stride[], const int pad[], int spatial[]) const { return nzGanglionConvSpatialSize( this, ksize, stride, pad, spatial ); }
inline bool nzNet::reserve(nzGanglion *g, int capacity){ return nzNetGanglionReserve( this, g, capacity ); }
inline bool nzNet::shrink(nzGanglion *g){ return nzNetGanglionShrink( this, g ); }
inline bool nzNet::check() const { return nzNetCheck( this ); }
inline bool nzNet::gradCheck(int step, void (* set)(nzNet*, int, void*), void *data, double tol, double *maxerr = NULL){ return nzNetGradCheck( this, step, set, data, tol, maxerr ); }
inline nzNet *nzNet::fromZTK(ZTK *ztk, const char *dir = NULL){ return nzNetFromZTK( this, ztk, dir ); }
inline nzNet *nzNet::readZTK(const char *filename){ return nzNetReadZTK( this, filename ); }
inline void nzNet::fprintZTK(FILE *fp, int flags = NZ_SAVE_LEARNING) const { nzNetFPrintZTK( fp, this, flags ); }
inline bool nzNet::writeZTK(const char *filename, int flags = NZ_SAVE_LEARNING) const { return nzNetWriteZTK( this, filename, flags ); }
inline nzNet *nzNet::readZBD(const char *filename){ return nzNetReadZBD( this, filename ); }
inline bool nzNet::writeZBD(const char *filename, int flags = NZ_SAVE_LEARNING) const { return nzNetWriteZBD( this, filename, flags ); }
inline nzNet *nzNet::clone(nzNet *clone) const { return nzNetClone( this, clone ); }
inline nzNet *nzNet::clone(nzNet &clone) const { return nzNetClone( this, &clone ); }
inline nzNet *nzNet::pick(nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, nzNet *sub) const { return nzNetPick( this, in, in_num, out, out_num, sub ); }
inline nzNet *nzNet::pick(nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, nzNet &sub) const { return nzNetPick( this, in, in_num, out, out_num, &sub ); }
#endif /* __cplusplus */

__END_DECLS

#endif /* __NEUZ_NET_H__ */
