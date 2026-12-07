/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_misc.h
 * \brief miscellanies.
 * \author Zhidao
 */

#ifndef __NEUZ_MISC_H__
#define __NEUZ_MISC_H__

#include <zm/zm_tensor.h>
#include <neuz/neuz_export.h>
#include <neuz/neuz_errmsg.h>

__BEGIN_DECLS

/*! \brief the numerical derivative of a scalar function by Ridders' method.
 *
 * nzDiffRidders() computes the derivative of a function \a f at \a x by Richardson extrapolation of
 * central differences with step sizes h, h/c, h/c^2, ... (c = 1.4), and returns the value with the
 * smallest estimated error, which is stored to \a err.
 * The reference of the method is:
 *  C. J. F. Ridders, Accurate computation of F'(x) and F'(x) F''(x), Advances in Engineering Software,
 *  4(2), pp. 75--76, 1982.
 * and Richardson extrapolation goes back to:
 *  L. F. Richardson, The approximate arithmetical solution by finite differences of physical problems
 *  involving differential equations, with an application to the stresses in a masonry dam,
 *  Philosophical Transactions of the Royal Society A, 210, pp. 307--357, 1911.
 * \return
 * nzDiffRidders() returns the derivative.
 */
__NEUZ_EXPORT double nzDiffRidders(double (* f)(double, void*), void *data, double x, double h, double *err);

/*! \brief check if a scalar function has a kink at a point.
 *
 * nzDiffHasKink() compares the forward and the backward differences of a function \a f at \a x with
 * step sizes \a h and \a h/10. It returns the true value if their difference is larger than \a tol
 * (relative to their magnitudes) and does not decrease with the step size, which suggests a
 * non-differentiable point.
 */
__NEUZ_EXPORT bool nzDiffHasKink(double (* f)(double, void*), void *data, double x, double h, double tol);

__END_DECLS

#endif /* __NEUZ_MISC_H__ */
