/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_combine.h
 * \brief combinations of the contributions of nerves to a ganglion.
 * \author Zhidao
 */

#ifndef __NEUZ_COMBINE_H__
#define __NEUZ_COMBINE_H__

#include <neuz/neuz_misc.h>

__BEGIN_DECLS

/*! \struct nzCombineCom
 * \brief combination of the contributions of nerves to the inputs of a ganglion.
 *
 * The inputs z of a ganglion are computed from the contributions c_0, ..., c_{m-1} of the m incoming
 * nerves except the bias as z = c_0 op c_1 op ... op c_{m-1} elementwise, and the bias is added to the
 * result. The values of n elements are given as arrays c[0], ..., c[m-1] and z.
 * \a f computes z.
 * \a vjp adds (dz/dc_k)^T gz to gc for the k-th contribution.
 * \a jvp adds (dz/dc_k) dc to dz for the k-th contribution.
 */
ZDEF_STRUCT( __NEUZ_CLASS_EXPORT, nzCombineCom ){
  const char *typestr;
  void (* f)(int m, const double *const c[], int n, double *z);
  void (* vjp)(int m, const double *const c[], int k, int n, const double *gz, double *gc);
  void (* jvp)(int m, const double *const c[], int k, int n, const double *dc, double *dz);
};

/*! \brief built-in combinations.
 *
 * nz_combine_sum: z = c_0 + c_1 + ... + c_{m-1} (0 for m = 0), the usual weighted sum of neurons.
 * nz_combine_prod: z = c_0 c_1 ... c_{m-1} (1 for m = 0), which works as gates of the contributions,
 * e.g. in a long short-term memory, and as a sigma-pi unit.
 *  S. Hochreiter and J. Schmidhuber, Long short-term memory, Neural Computation, 9(8), pp. 1735--1780,
 *  1997.
 *  D. E. Rumelhart, G. E. Hinton and J. L. McClelland, A general framework for parallel distributed
 *  processing, in Parallel Distributed Processing, Vol. 1, Chap. 2, MIT Press, 1986.
 */
__NEUZ_EXPORT const nzCombineCom nz_combine_sum;
__NEUZ_EXPORT const nzCombineCom nz_combine_prod;

/*! \brief find a built-in combination by its name.
 * \return
 * nzCombineQuery() returns a pointer to the combination named \a name, or the null pointer if it is
 * not found.
 */
__NEUZ_EXPORT const nzCombineCom *nzCombineQuery(const char *name);

#define nzCombineTypeStr(com)          (com)->typestr
#define nzCombineF(com,m,c,n,z)        (com)->f( m, c, n, z )
#define nzCombineVJP(com,m,c,k,n,gz,gc) (com)->vjp( m, c, k, n, gz, gc )
#define nzCombineJVP(com,m,c,k,n,dc,dz) (com)->jvp( m, c, k, n, dc, dz )

/*! \brief check the consistency of the vector-Jacobian and Jacobian-vector products of a combination.
 *
 * nzCombineDotTest() checks if u^T (J_k v) = (J_k^T u)^T v for random vectors u and v at random
 * contributions of \a m nerves to \a n elements, where J_k is the Jacobian of a combination \a com with
 * respect to the k-th contribution, and also compares J_k v with the numerical derivative.
 * \return
 * nzCombineDotTest() returns the true value if the relative errors are within \a tol, or the false
 * value otherwise.
 */
__NEUZ_EXPORT bool nzCombineDotTest(const nzCombineCom *com, int m, int n, double tol);

__END_DECLS

#endif /* __NEUZ_COMBINE_H__ */
