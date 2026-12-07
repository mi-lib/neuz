/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_func.h
 * \brief output functions of ganglia.
 * \author Zhidao
 */

#ifndef __NEUZ_FUNC_H__
#define __NEUZ_FUNC_H__

#include <neuz/neuz_misc.h>

__BEGIN_DECLS

/*! \brief the maximum number of parameters of an output function. */
#define NZ_FUNC_PRM_NUM 2

/*! \struct nzFuncCom
 * \brief output function of a ganglion.
 *
 * An output function maps the inputs z of n neurons to the outputs y = F(z) at each spatial position.
 * The values of neurons are given as arrays with a stride \a s, namely, z[0], z[s], ..., z[(n-1)s].
 * \a f computes y = F(z).
 * \a vjp computes the vector-Jacobian product gz = (dF/dz)^T gy.
 * \a jvp computes the Jacobian-vector product dy = (dF/dz) dz.
 * \a prm is an array of NZ_FUNC_PRM_NUM parameters, the default values of which are \a prm_default.
 */
typedef struct{
  const char *typestr;
  int prm_num;
  const char *prm_name[NZ_FUNC_PRM_NUM];
  double prm_default[NZ_FUNC_PRM_NUM];
  void (* f)(int n, const double *z, double *y, int s, const double *prm);
  void (* vjp)(int n, const double *z, const double *y, const double *gy, double *gz, int s, const double *prm);
  void (* jvp)(int n, const double *z, const double *y, const double *dz, double *dy, int s, const double *prm);
} nzFuncCom;

/*! \brief built-in output functions.
 *
 * nz_func_identity: y = z.
 * nz_func_sigmoid: y = 1 / ( 1 + exp(-z) ).
 * nz_func_tanh: y = tanh(z).
 * nz_func_relu: y = max(0, z).
 * nz_func_leakyrelu: y = z for z >= 0, and a z otherwise, where a is a parameter (0.01 by default).
 * nz_func_softplus: y = log( 1 + exp(z) ).
 * nz_func_softmax: y_i = exp(z_i) / sum_j exp(z_j) over the neurons at each spatial position.
 */
__NEUZ_EXPORT const nzFuncCom nz_func_identity;
__NEUZ_EXPORT const nzFuncCom nz_func_sigmoid;
__NEUZ_EXPORT const nzFuncCom nz_func_tanh;
__NEUZ_EXPORT const nzFuncCom nz_func_relu;
__NEUZ_EXPORT const nzFuncCom nz_func_leakyrelu;
__NEUZ_EXPORT const nzFuncCom nz_func_softplus;
__NEUZ_EXPORT const nzFuncCom nz_func_softmax;

/*! \brief find a built-in output function by its name.
 * \return
 * nzFuncQuery() returns a pointer to the output function named \a name, or the null pointer if it
 * is not found.
 */
__NEUZ_EXPORT const nzFuncCom *nzFuncQuery(const char *name);

/*! \brief check the consistency of the vector-Jacobian and Jacobian-vector products of an output function.
 *
 * nzFuncDotTest() checks if u^T (J v) = (J^T u)^T v for random vectors u and v at random inputs of
 * \a n neurons, where J is the Jacobian of an output function \a func with parameters \a prm (the
 * default values if the null pointer is given), and also compares J v with the numerical derivative.
 * \return
 * nzFuncDotTest() returns the true value if the relative errors are within \a tol, or the false value
 * otherwise.
 */
__NEUZ_EXPORT bool nzFuncDotTest(const nzFuncCom *func, const double *prm, int n, double tol);

__END_DECLS

#endif /* __NEUZ_FUNC_H__ */
