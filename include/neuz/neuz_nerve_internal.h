/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_nerve_internal.h
 * \brief internal functions of nerves.
 * \author Zhidao
 *
 * The functions and the macros declared in neuz_*_internal.h are used inside neuZ, and are open to users
 * who extend neuZ (e.g. a new type of nerves by nzNerveCom). They are not included by neuz.h, and their
 * specifications can be changed without keeping compatibility.
 * The internal headers form layers of synapses, ganglia, nerves and networks in this order, and each of
 * them includes that of the lower layer. A source file includes the internal header of its own layer,
 * and does not use functions of the upper layers.
 */

#ifndef __NEUZ_NERVE_INTERNAL_H__
#define __NEUZ_NERVE_INTERNAL_H__

#include <neuz/neuz_nerve.h>
#include <neuz/neuz_ganglion_internal.h>

__BEGIN_DECLS

/* contract: the weights of a nerve have a capacity only on the axes of the neurons of the destination
 * and the source, so that the weights for the spatial positions are contiguous; for weights of the shape
 * (destination neurons, source neurons, spatial axes...), the p-th spatial position of the (i,j) element
 * is at i*stride[0]+j*stride[1]+p. */

/* check if a nerve is the bias of its destination ganglion. */
#define _nzNerveIsBias(nerve) ( (nerve)->src->type == NZ_GANGLION_CONST )

/* set the outputs of the modulator and their adjoint used by the kernels of a modulated nerve. */
#define _nzNerveSetMod(nerve,ym,gym) do{ (nerve)->_ym = (ym); (nerve)->_gym = (gym); } while(0)

/* set the outputs of the modulator of a nerve (if any) k steps before the current time without the
 * adjoint (k = 0 before the history is updated, and k >= 1 after it). */
void _nzNerveSetModAt(nzNerve *nerve, int k);

/* free a nerve. */
void _nzNerveFree(nzNerve *nerve);

/* the shape and the capacity of the weights of a nerve. */
#define _nzNerveWeightShape(nerve,rank,shape,capacity) (nerve)->com->shape( nerve, rank, shape, capacity )

/* axis of the weights of a nerve that corresponds to the neurons of the destination or the source. */
#define _nzNerveAxis(nerve,dest) (nerve)->com->axis( nerve, dest )

/* initialize weights of a synapse of a nerve. */
#define _nzNerveInitWeight(nerve) (nerve)->com->init( nerve )

/* kernels of nerves chosen by the type: zdest += W * ysrc, and gw += (d(W * ysrc)/dW)^T gz and
 * gysrc += (d(W * ysrc)/dysrc)^T gz (gw and gysrc can be the null pointers). */
#define _nzNerveForward(nerve,ysrc,zdest)           (nerve)->_forward( nerve, ysrc, zdest )
#define _nzNerveBackward(nerve,gz,ysrc,gw,gysrc)    (nerve)->_backward( nerve, gz, ysrc, gw, gysrc )

/* the bias nerve of a ganglion. */
nzNerve *_nzGanglionBiasNerve(const nzGanglion *g);

__END_DECLS

#endif /* __NEUZ_NERVE_INTERNAL_H__ */
