/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_nerve.h
 * \brief nerve, namely, a connection from a ganglion to another through a synapse.
 * \author Zhidao
 */

#ifndef __NEUZ_NERVE_H__
#define __NEUZ_NERVE_H__

#include <neuz/neuz_ganglion.h>

__BEGIN_DECLS

/*! \struct nzNerveCom
 * \brief type of nerves.
 *
 * A nerve contributes W * y_src(t - delay) to the inputs of the destination ganglion, which is linear in
 * both the weights W of its synapse and the outputs y_src of the source ganglion. A type of nerves gives
 * the shape of W and the operation *.
 * \a shape computes the shape and the capacity of the weights for the ganglia, and \a check checks if
 * the weights have the expected shape.
 * \a axis is the axis of the weights that corresponds to the neurons of the destination (\a dst is
 * true) or the source (\a dst is false), along which the weights are extended and shrunk when neurons
 * are inserted and deleted.
 * \a fan_in and \a fan_out are the fan-in and the fan-out for the initialization of the weights.
 * \a init initializes the weights, and \a init_row initializes the weights of a new neuron of the
 * destination at \a pos.
 * \a prepare chooses the kernels of the forward and the backward computations of a nerve for the shapes
 * of the ganglia, which are called at every time step.
 * \a cost is the number of multiply-adds of the forward computation.
 */
ZDECL_STRUCT( nzNerveCom );
ZDEF_DECLED_STRUCT( __NEUZ_CLASS_EXPORT, nzNerveCom ){
  const char *typestr;
  bool (* shape)(const nzNerve *nerve, int *rank, int shape[], int capacity[]);
  bool (* check)(const nzNerve *nerve);
  int (* axis)(const nzNerve *nerve, bool dst);
  int (* fan_in)(const nzNerve *nerve);
  int (* fan_out)(const nzNerve *nerve);
  void (* init)(nzNerve *nerve);
  void (* init_row)(nzNerve *nerve, int pos);
  bool (* prepare)(nzNerve *nerve);
  double (* cost)(const nzNerve *nerve);
};

/*! \brief built-in types of nerves.
 *
 * nz_nerve_dense: all-to-all connection between neurons. Between ganglia of the same spatial shape, W of
 * the shape (neurons of dst, neurons of src) (or the transpose for a transposed nerve) is applied at
 * each spatial position. From a ganglion without spatial axes to a ganglion with spatial axes, the same
 * values are added at all spatial positions (broadcast). From a ganglion with spatial axes to a ganglion
 * without spatial axes, all elements are connected by W of the shape (neurons of dst, neurons of src,
 * spatial axes of src...).
 * nz_nerve_conv: convolution along spatial axes by W of the shape (neurons of dst, neurons of src, kernel
 * sizes...) with strides and zero paddings.
 * nz_nerve_elem: one-to-one connection between neurons of ganglia of the same shape, which multiplies
 * the output of each neuron of the source by the weight of the neuron (W of the shape (neurons)) at all
 * spatial positions. The two ganglia have the same number of neurons, so that a neuron inserted to or
 * deleted from one of them is inserted to or deleted from the other.
 * nz_nerve_spread: all-to-all connection from a ganglion without spatial axes to a ganglion with spatial
 * axes by W of the shape (neurons of dst, neurons of src, spatial axes of dst...), which has different
 * weights at each spatial position, namely, the transpose of a dense nerve from a ganglion with spatial
 * axes to a ganglion without spatial axes. It gives a bias at each spatial position (see
 * nzNetSetBiasSpatial()).
 * nz_nerve_mod: a modulated nerve between ganglia of the same spatial shape, the weights of which are
 * the outputs of a third ganglion (the modulator) of the shape (a, spatial axes...) at the same time
 * multiplied by the scalar weight of the synapse (W of the shape (1), initialized to 1). The outputs of
 * the modulator are regarded as a matrix M of a rows and as many columns as its spatial positions, and
 * M (or M^T for a transposed nerve) is applied at each spatial position as a dense nerve. Hence, the
 * self-attention softmax(K^T Q / sqrt(d)) and its application to V are represented by two modulated
 * nerves, the former of which is transposed and modulated by K, and the latter of which is modulated
 * by V. Neurons cannot be inserted to or deleted from the ganglia connected by a modulated nerve.
 *  J. Schmidhuber, Learning to control fast-weight memories: An alternative to dynamic recurrent
 *  networks, Neural Computation, 4(1), pp. 131--139, 1992.
 *  A. Vaswani et al., Attention is all you need, Advances in Neural Information Processing Systems 30,
 *  pp. 5998--6008, 2017.
 */
__NEUZ_EXPORT const nzNerveCom nz_nerve_dense;
__NEUZ_EXPORT const nzNerveCom nz_nerve_conv;
__NEUZ_EXPORT const nzNerveCom nz_nerve_elem;
__NEUZ_EXPORT const nzNerveCom nz_nerve_spread;
__NEUZ_EXPORT const nzNerveCom nz_nerve_mod;

/*! \brief find a built-in type of nerves by its name ("dense", "conv", "elem", "spread" or "mod").
 * \return
 * nzNerveQuery() returns a pointer to the type named \a name, or the null pointer if it is not found.
 */
__NEUZ_EXPORT const nzNerveCom *nzNerveQuery(const char *name);

/*! \struct nzNerve
 * \brief nerve, namely, a connection from a ganglion to another through a synapse with a delay.
 *
 * A nerve of a type \a com contributes W * y_src(t - delay) to the inputs of the destination ganglion,
 * where W is the weights of the synapse \a syn (see nzNerveCom).
 * \a transpose is for a dense nerve and a modulated nerve, \a ksize, \a stride and \a pad are for a
 * convolution nerve, and \a mod is the modulator of a modulated nerve (the null pointer otherwise).
 */
ZDEF_DECLED_STRUCT( __NEUZ_CLASS_EXPORT, nzNerve ){
  Z_NAMED_CLASS;
  const nzNerveCom *com;
  nzGanglion *src, *dst;
  int delay;
  nzSynapse *syn;
  bool transpose;
  int *ksize, *stride, *pad; /* for convolution */
  nzGanglion *mod;           /* modulator */
  /* internal workspace */
  int *_wsp_off;     /* offsets of spatial positions of weights for a dense nerve from a spatial ganglion */
  const double *_ym; /* outputs of the modulator used by the kernels of a modulated nerve */
  double *_gym;      /* adjoint of the outputs of the modulator (the null pointer if not propagated) */
  void (* _forward)(const nzNerve *nerve, const double *ysrc, double *zdst);
  void (* _backward)(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc);
};

#define nzNerveTypeStr(nerve) (nerve)->com->typestr

/*! \brief the synapse of the bias of a ganglion.
 *
 * nzGanglionBias() returns the synapse of the bias of a ganglion \a g (see nzNetSetBias()), through
 * which its value and the rate scale are accessed, or the null pointer if \a g has no bias.
 * nzGanglionBiasIsSpatial() checks if \a g has a bias of different values at spatial positions (see
 * nzNetSetBiasSpatial()).
 */
__NEUZ_EXPORT nzSynapse *nzGanglionBias(const nzGanglion *g);
__NEUZ_EXPORT bool nzGanglionBiasIsSpatial(const nzGanglion *g);

#ifdef __cplusplus
inline nzSynapse *nzGanglion::bias() const { return nzGanglionBias( this ); }
inline bool nzGanglion::biasIsSpatial() const { return nzGanglionBiasIsSpatial( this ); }
#endif /* __cplusplus */

__END_DECLS

#endif /* __NEUZ_NERVE_H__ */
