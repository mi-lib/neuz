/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_loss.h
 * \brief loss functions.
 * \author Zhidao
 */

#ifndef __NEUZ_LOSS_H__
#define __NEUZ_LOSS_H__

#include <neuz/neuz_dyn.h>

__BEGIN_DECLS

/*! \brief the maximum number of parameters of a loss function. */
#define NZ_LOSS_PRM_NUM 2

/*! \struct nzLossCom
 * \brief loss function.
 *
 * A loss function is the sum of element-wise losses l(y, t, w) over the outputs y of a ganglion, where
 * t is the target value and w is the weight of each element (1 unless weights are given).
 * \a f computes l(y, t, w), and \a grad computes dl/dy.
 * \a prm is an array of NZ_LOSS_PRM_NUM parameters, the default values of which are \a prm_default.
 */
typedef struct{
  const char *typestr;
  int prm_num;
  const char *prm_name[NZ_LOSS_PRM_NUM];
  double prm_default[NZ_LOSS_PRM_NUM];
  double (* f)(double y, double t, double w, const double *prm);
  double (* grad)(double y, double t, double w, const double *prm);
} nzLossCom;

/*! \brief built-in loss functions.
 *
 * nz_loss_squared: squared error l = w (y - t)^2 / 2.
 * nz_loss_huber: Huber loss l = w (y - t)^2 / 2 for |y - t| <= d, and w d ( |y - t| - d / 2 ) otherwise,
 * where d is a parameter (1 by default).
 *  P. J. Huber, Robust estimation of a location parameter, The Annals of Mathematical Statistics,
 *  35(1), pp. 73--101, 1964.
 * nz_loss_crossentropy: cross entropy l = - w t log(y), where y is a probability (e.g. the output of
 * softmax or sigmoid) and t is the target probability. y is bounded below by a parameter (1e-12 by
 * default).
 * nz_loss_linear: linear loss l = w t y, where t is regarded as an error signal, namely, the gradient
 * of a loss with respect to y given from outside (e.g. the vector-Jacobian product of another network
 * or feedback-error learning).
 */
__NEUZ_EXPORT const nzLossCom nz_loss_squared;
__NEUZ_EXPORT const nzLossCom nz_loss_huber;
__NEUZ_EXPORT const nzLossCom nz_loss_crossentropy;
__NEUZ_EXPORT const nzLossCom nz_loss_linear;

/*! \brief find a built-in loss function by its name.
 * \return
 * nzLossQuery() returns a pointer to the loss function named \a name, or the null pointer if it is not
 * found.
 */
__NEUZ_EXPORT const nzLossCom *nzLossQuery(const char *name);

__END_DECLS

#endif /* __NEUZ_LOSS_H__ */
