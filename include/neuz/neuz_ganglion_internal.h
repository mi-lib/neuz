/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_ganglion_internal.h
 * \brief internal functions of ganglia.
 * \author Zhidao
 *
 * The functions and the macros declared in neuz_*_internal.h are used inside neuZ, and are open to users
 * who extend neuZ (e.g. a new type of nerves by nzNerveCom). They are not included by neuz.h, and their
 * specifications can be changed without keeping compatibility.
 * The internal headers form layers of synapses, ganglia, nerves and networks in this order, and each of
 * them includes that of the lower layer. A source file includes the internal header of its own layer,
 * and does not use functions of the upper layers.
 */

#ifndef __NEUZ_GANGLION_INTERNAL_H__
#define __NEUZ_GANGLION_INTERNAL_H__

#include <neuz/neuz_ganglion.h>
#include <neuz/neuz_synapse_internal.h>

__BEGIN_DECLS

/* pointer to the slot of a ring buffer k steps before the head. */
#define _nzRingSlot(ring,k) ( (ring)->data->buf + ( ( (ring)->head - (k) + zTensorRingLen(ring) ) % zTensorRingLen(ring) ) * (ring)->data->stride[0] )

/* stride of the axis of neurons of a ganglion. */
/* contract: the tensors of a ganglion have a capacity only on the axis of neurons (the axis next to the
 * time axis for a history), so that the spatial positions of a neuron are contiguous, namely, the
 * p-th spatial position of the i-th neuron is at i*_nzGanglionNS(g)+p, and _nzGanglionNS(g) = g->_sp_num. */
#define _nzGanglionNS(g) zTensorStride( (g)->z, 0 )

/* check if a ganglion is evaluated without delay from its inputs. */
#define _nzGanglionIsStatic(g) ( (g)->type == NZ_GANGLION_NORMAL && nzDynIsNone( &(g)->dyn ) )

/* allocate and free a ganglion. */
nzGanglion *_nzGanglionAlloc(const char *name, int type, int n, int spatial_num, const int spatial[]);
void _nzGanglionFree(nzGanglion *g);

/* reset the IDs of neurons of a ganglion. */
void _nzGanglionResetID(nzGanglion *g);

/* set properties of a ganglion without preparing the network. */
bool _nzGanglionSetFunc(nzGanglion *g, const char *name, const double *prm);
bool _nzGanglionSetDyn(nzGanglion *g, const char *name, const double *prm);
bool _nzGanglionSetLoss(nzGanglion *g, const char *name, const double *prm);
bool _nzGanglionSetCombine(nzGanglion *g, const char *name);
bool _nzGanglionSetRLS(nzGanglion *g, double lambda, double delta);
void _nzRLSReset(nzGanglion *g);

/* size of an axis of the result of a convolution (0 if the kernel is larger than the padded axis). */
int _nzConvLen(int len, int ksize, int stride, int pad);

/* units of dropout */
int _nzDropoutUnitQuery(const char *name);
const char *_nzDropoutUnitStr(int unit);

/* forward computation of a ganglion: the output function, disabled neurons, dropout and a step of the
 * dynamics. */
void _nzGanglionOutput(nzGanglion *g, const double *z, double *y);
void _nzGanglionMaskDisabled(nzGanglion *g, double *y);
void _nzGanglionDrawMask(nzGanglion *g);
void _nzGanglionApplyMask(nzGanglion *g, double *y);
void _nzGanglionStep(nzGanglion *g, double dt);

/* loss of a ganglion at the current time; the gradient is added to gy if it is not the null pointer. */
double _nzGanglionLoss(const nzGanglion *g, double *gy);

/* backward computation of a ganglion at k steps before: vector-Jacobian products of the output function
 * and of a step of the dynamics, and the adjoint of disabled neurons. */
void _nzGanglionMaskDisabledAdjoint(nzGanglion *g, double *gz);
void _nzGanglionOutputVJP(nzGanglion *g, int k, const double *z, const double *y, const double *gy, double *gz);
void _nzGanglionStepVJP(nzGanglion *g, int k, double dt, double *work);

/* accumulate the derivatives of the output function of a ganglion. */
void _nzGanglionAccumFuncGrad(nzGanglion *g);

__END_DECLS

#endif /* __NEUZ_GANGLION_INTERNAL_H__ */
