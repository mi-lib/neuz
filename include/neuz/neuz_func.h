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
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzFuncCom ){
  const char *typestr;
  int prm_num;
  const char *prm_name[NZ_FUNC_PRM_NUM];
  double prm_default[NZ_FUNC_PRM_NUM];
  void (* f)(int n, const double *z, double *y, int s, const double *prm);
  void (* vjp)(int n, const double *z, const double *y, const double *gy, double *gz, int s, const double *prm);
  void (* jvp)(int n, const double *z, const double *y, const double *dz, double *dy, int s, const double *prm);
};

/*! \brief built-in output functions.
 *
 * nz_func_identity: y = z.
 * nz_func_sigmoid: y = 1 / ( 1 + exp(-z) ).
 * nz_func_tanh: y = tanh(z).
 * nz_func_relu: y = max(0, z).
 * nz_func_leakyrelu: y = z for z >= 0, and a z otherwise, where a is a parameter (0.01 by default).
 * nz_func_softplus: y = log( 1 + exp(z) ).
 * nz_func_softmax: y_i = exp(z_i) / sum_j exp(z_j) over the neurons at each spatial position.
 * nz_func_layernorm: y_i = ( z_i - m ) / sqrt( v + e ) over the neurons at each spatial position, where
 * m and v are the mean and the variance of z, and e is a parameter (1e-5 by default). The gain and the
 * offset of the layer normalization are given by a one-to-one nerve and a bias of the destination.
 *  J. L. Ba, J. R. Kiros and G. E. Hinton, Layer normalization, arXiv:1607.06450, 2016.
 */
__NEUZ_EXPORT const nzFuncCom nz_func_identity;
__NEUZ_EXPORT const nzFuncCom nz_func_sigmoid;
__NEUZ_EXPORT const nzFuncCom nz_func_tanh;
__NEUZ_EXPORT const nzFuncCom nz_func_relu;
__NEUZ_EXPORT const nzFuncCom nz_func_leakyrelu;
__NEUZ_EXPORT const nzFuncCom nz_func_softplus;
__NEUZ_EXPORT const nzFuncCom nz_func_softmax;
__NEUZ_EXPORT const nzFuncCom nz_func_layernorm;

/*! \brief find a built-in output function by its name.
 * \return
 * nzFuncQuery() returns a pointer to the output function named \a name, or the null pointer if it
 * is not found.
 */
__NEUZ_EXPORT const nzFuncCom *nzFuncQuery(const char *name);

/*! \struct nzFunc
 * \brief output function with parameters.
 *
 * \a com is the output function, and \a prm is the array of its parameters.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzFunc ){
  const nzFuncCom *com;
  double prm[NZ_FUNC_PRM_NUM];
};

#define nzFuncTypeStr(func) (func)->com->typestr
#define nzFuncPrmNum(func)  (func)->com->prm_num
#define nzFuncF(func,n,z,y,s)         (func)->com->f( n, z, y, s, (func)->prm )
#define nzFuncVJP(func,n,z,y,gy,gz,s) (func)->com->vjp( n, z, y, gy, gz, s, (func)->prm )
#define nzFuncJVP(func,n,z,y,dz,dy,s) (func)->com->jvp( n, z, y, dz, dy, s, (func)->prm )

/*! \brief set an output function with parameters.
 *
 * nzFuncSet() sets an output function \a com with parameters \a prm (the default values if the null
 * pointer is given) to \a func.
 * \return
 * nzFuncSet() returns \a func.
 */
__NEUZ_EXPORT nzFunc *nzFuncSet(nzFunc *func, const nzFuncCom *com, const double *prm);

/*! \brief check the consistency of the vector-Jacobian and Jacobian-vector products of an output function.
 *
 * nzFuncDotTest() checks if u^T (J v) = (J^T u)^T v for random vectors u and v at random inputs of
 * \a n neurons, where J is the Jacobian of an output function \a func, and also compares J v with the
 * numerical derivative.
 * \return
 * nzFuncDotTest() returns the true value if the relative errors are within \a tol, or the false value
 * otherwise.
 */
__NEUZ_EXPORT bool nzFuncDotTest(const nzFunc *func, int n, double tol);

__END_DECLS

#endif /* __NEUZ_FUNC_H__ */
