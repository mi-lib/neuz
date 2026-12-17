/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_synapse.h
 * \brief synapse, namely, a tensor of weights shared by nerves.
 * \author Zhidao
 */

#ifndef __NEUZ_SYNAPSE_H__
#define __NEUZ_SYNAPSE_H__

#include <neuz/neuz_misc.h>

__BEGIN_DECLS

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

__END_DECLS

#endif /* __NEUZ_SYNAPSE_H__ */
