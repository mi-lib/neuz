/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_trainer.h
 * \brief setting and state of training.
 * \author Zhidao
 */

#ifndef __NEUZ_TRAINER_H__
#define __NEUZ_TRAINER_H__

#include <neuz/neuz_loss.h>

__BEGIN_DECLS

/*! \brief types of optimizers.
 *
 * NZ_TRAIN_SGD: stochastic gradient descent w -= r g.
 *  H. Robbins and S. Monro, A stochastic approximation method, The Annals of Mathematical Statistics,
 *  22(3), pp. 400--407, 1951.
 * NZ_TRAIN_MOMENTUM: gradient descent with momentum m = a m + g, w -= r m (the heavy-ball method).
 *  B. T. Polyak, Some methods of speeding up the convergence of iteration methods, USSR Computational
 *  Mathematics and Mathematical Physics, 4(5), pp. 1--17, 1964.
 * NZ_TRAIN_ADAM: Adam (the default), which scales the step for each weight by the moving averages of the
 * gradient and its square.
 *  D. P. Kingma and J. Ba, Adam: A method for stochastic optimization, International Conference on
 *  Learning Representations (ICLR), 2015.
 * NZ_TRAIN_ARMIJO: gradient descent with the step size chosen by backtracking on Armijo's condition
 * L(w - a g) <= L(w) - c a |g|^2, which guarantees that the loss decreases monotonically and every limit
 * point of the weights is a stationary point. It is only for batch learning (see nzNetTrainOnce()).
 *  L. Armijo, Minimization of functions having Lipschitz continuous first partial derivatives, Pacific
 *  Journal of Mathematics, 16(1), pp. 1--3, 1966.
 *  D. P. Bertsekas, Nonlinear Programming, 2nd ed., Athena Scientific, 1999, Proposition 1.2.1.
 */
enum{ NZ_TRAIN_SGD = 0, NZ_TRAIN_MOMENTUM, NZ_TRAIN_ADAM, NZ_TRAIN_ARMIJO };

/*! \brief constants of the backtracking of NZ_TRAIN_ARMIJO.
 *
 * NZ_TRAIN_ARMIJO_C is the coefficient c of Armijo's condition. A step size starts from the learning
 * rate, and is multiplied by NZ_TRAIN_ARMIJO_SHRINK every time the condition fails, at most
 * NZ_TRAIN_ARMIJO_SHRINK_MAX times.
 */
#define NZ_TRAIN_ARMIJO_C          1.0e-4
#define NZ_TRAIN_ARMIJO_SHRINK     0.5
#define NZ_TRAIN_ARMIJO_SHRINK_MAX 8

/*! \brief types of learning-rate schedules.
 *
 * NZ_TRAIN_SCHED_CONST: r = r0 (the default).
 * NZ_TRAIN_SCHED_INV: r = r0 / ( 1 + a k ), where k is the number of updates before the current one, and
 * a = prm[0].
 * NZ_TRAIN_SCHED_STEP: r = r0 c^floor(k/K), where c = prm[0] and K = prm[1].
 * NZ_TRAIN_SCHED_EXP: r = r0 exp( -a k ), where a = prm[0].
 */
enum{ NZ_TRAIN_SCHED_CONST = 0, NZ_TRAIN_SCHED_INV, NZ_TRAIN_SCHED_STEP, NZ_TRAIN_SCHED_EXP };

/*! \struct nzTrainer
 * \brief setting and state of training.
 *
 * Gradient-based learning works by truncated backpropagation through time with a window of \a bptt_h
 * steps, and updates the weights every \a bptt_k steps by the optimizer of the type \a type.
 *  P. J. Werbos, Backpropagation through time: what it does and how to do it, Proceedings of the IEEE,
 *  78(10), pp. 1550--1560, 1990.
 *  R. J. Williams and J. Peng, An efficient gradient-based algorithm for on-line training of recurrent
 *  network trajectories, Neural Computation, 2(4), pp. 490--501, 1990.
 * \a rate is the base learning rate r0, which is multiplied by the rate scale of each synapse (0 to
 * freeze the synapse).
 * \a decay is the coefficient of the decoupled weight decay w -= r decay w, which is applied separately
 * from the gradient as in AdamW. In continuous time, it is the same with sigma-modification in
 * adaptive control, which keeps weights bounded under persistent disturbances.
 *  I. Loshchilov and F. Hutter, Decoupled weight decay regularization, International Conference on
 *  Learning Representations (ICLR), 2019.
 *  P. A. Ioannou and P. V. Kokotovic, Instability analysis and improvement of robustness of adaptive
 *  control, Automatica, 20(5), pp. 583--594, 1984.
 * \a clip is the threshold of the norm of the whole gradient; if the norm is larger than it, the
 * gradient is scaled to have the norm \a clip (0 for no clipping).
 *  R. Pascanu, T. Mikolov and Y. Bengio, On the difficulty of training recurrent neural networks,
 *  International Conference on Machine Learning (ICML), 2013.
 * \a dropout tells if dropout of ganglia is applied (see nzNetSetDropout()), and a mask of dropout is
 * drawn every \a dropout_period steps.
 * \a step is the number of updates.
 * \a ls_loss, \a ls_rate and \a ls_shrink are the state of the backtracking of NZ_TRAIN_ARMIJO: the loss
 * before the step on trial, the step size on trial (0 if no step is on trial) and the number of times
 * the step size has been shrunk.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzTrainer ){
  int bptt_k, bptt_h;
  int type;
  double rate;
  double momentum;
  double beta1, beta2, eps;
  double decay;
  double clip;
  int sched;
  double sched_prm[2];
  bool dropout;
  int dropout_period;
  int step;
  double ls_loss;
  double ls_rate;
  int ls_shrink;
};

/*! \brief initialize a setting of training with the default values.
 *
 * nzTrainerInit() sets k = h = 1 of BPTT, Adam with r0 = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
 * the momentum coefficient 0.9, no weight decay, no clipping, a constant schedule and dropout applied
 * with a new mask every step to \a trainer, and resets the state of the backtracking.
 * \return
 * nzTrainerInit() returns \a trainer.
 */
__NEUZ_EXPORT nzTrainer *nzTrainerInit(nzTrainer *trainer);

/*! \brief find the type of an optimizer or a schedule by its name.
 *
 * nzTrainerTypeQuery() returns the type of an optimizer named \a name ("sgd", "momentum", "adam" or
 * "armijo").
 * nzTrainerSchedQuery() returns the type of a schedule named \a name ("const", "inv", "step" or "exp").
 * Both return -1 if the name is unknown.
 * nzTrainerTypeStr() and nzTrainerSchedStr() return the names of the types.
 */
__NEUZ_EXPORT int nzTrainerTypeQuery(const char *name);
__NEUZ_EXPORT int nzTrainerSchedQuery(const char *name);
__NEUZ_EXPORT const char *nzTrainerTypeStr(int type);
__NEUZ_EXPORT const char *nzTrainerSchedStr(int sched);

/*! \brief the number of state tensors per weight tensor required by an optimizer (0, 1 or 2). */
__NEUZ_EXPORT int nzTrainerStateNum(const nzTrainer *trainer);

/*! \brief the current learning rate of an optimizer. */
__NEUZ_EXPORT double nzTrainerRate(const nzTrainer *trainer);

/*! \brief update weights by an optimizer.
 *
 * nzTrainerUpdate() updates weights \a w by the gradient \a g multiplied by \a gscale (for clipping), the
 * learning rate scaled by \a rscale, and the states \a m and \a v (the null pointers if not used).
 * \a trainer->step has to be incremented before the updates of all weight tensors at a time.
 * NZ_TRAIN_ARMIJO is not processed by it, but by nzNetTrainOnce().
 * It does not allocate memory.
 */
__NEUZ_EXPORT void nzTrainerUpdate(const nzTrainer *trainer, zTensor w, const zTensorStruct *g, double gscale, double rscale, zTensor m, zTensor v);

__END_DECLS

#endif /* __NEUZ_TRAINER_H__ */
