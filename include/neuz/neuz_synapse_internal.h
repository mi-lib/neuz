/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_synapse_internal.h
 * \brief internal functions of synapses.
 * \author Zhidao
 *
 * The functions and the macros declared in neuz_*_internal.h are used inside neuZ, and are open to users
 * who extend neuZ (e.g. a new type of nerves by nzNerveCom). They are not included by neuz.h, and their
 * specifications can be changed without keeping compatibility.
 * The internal headers form layers of synapses, ganglia, nerves and networks in this order, and each of
 * them includes that of the lower layer. A source file includes the internal header of its own layer,
 * and does not use functions of the upper layers.
 */

#ifndef __NEUZ_SYNAPSE_INTERNAL_H__
#define __NEUZ_SYNAPSE_INTERNAL_H__

#include <neuz/neuz_synapse.h>

__BEGIN_DECLS

/* check if a synapse is updated by the optimizer. */
#define _nzSynapseIsTrainable(s) ( (s)->rate_scale != 0 )

/* allocate and free a synapse. */
nzSynapse *_nzSynapseAlloc(const char *name, int rank, const int shape[], const int capacity[]);
void _nzSynapseFree(nzSynapse *syn);
bool _nzSynapsePrepareTrain(nzSynapse *syn, int nstate);

__END_DECLS

#endif /* __NEUZ_SYNAPSE_INTERNAL_H__ */
