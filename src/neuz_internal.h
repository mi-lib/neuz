/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_internal - internal functions shared among source files.
 */

#ifndef __NEUZ_INTERNAL_H__
#define __NEUZ_INTERNAL_H__

#include <neuz/neuz.h>

__BEGIN_DECLS

/* pointer to the slot of a ring buffer k steps before the head. */
#define _nzRingSlot(ring,k) ( (ring)->data->buf + ( ( (ring)->head - (k) + zTensorRingLen(ring) ) % zTensorRingLen(ring) ) * (ring)->data->stride[0] )

/* stride of the axis of neurons of a ganglion. */
#define _nzGanglionNS(g) zTensorStride( (g)->z, 0 )

/* check if a ganglion is evaluated without delay from its inputs. */
#define _nzGanglionIsStatic(g) ( (g)->type == NZ_GANGLION_NORMAL && nzDynIsNone( &(g)->dyn ) )

/* check if a nerve is a dense nerve from a ganglion without spatial axes to a ganglion with spatial axes,
 * which adds the same values at all spatial positions (broadcast). */
#define _nzNerveIsBroadcast(nerve) ( (nerve)->type == NZ_NERVE_DENSE && (nerve)->src->z->rank == 1 && (nerve)->dst->z->rank > 1 )

/* check if a nerve is the bias of its destination ganglion. */
#define _nzNerveIsBias(nerve) ( (nerve)->src->type == NZ_GANGLION_CONST )

/* the constant ganglion for biases. */
#define _nzNetBias(net) (net)->ganglion[0]

/* check if a synapse is updated by the optimizer. */
#define _nzSynapseIsTrainable(s) ( (s)->rate_scale != 0 )

/* prepare workspace of a network after a change of the structure or the setting. */
bool _nzNetPrepare(nzNet *net);

/* allocate and free a synapse. */
nzSynapse *_nzSynapseAlloc(const char *name, int rank, const int shape[], const int capacity[]);
void _nzSynapseFree(nzSynapse *syn);
bool _nzSynapsePrepareTrain(nzSynapse *syn, int nstate);

/* the shape and the capacity of the weights of a nerve. */
bool _nzNerveWeightShape(const nzNerve *nerve, int *rank, int shape[], int capacity[]);

/* bias of a ganglion */
nzNerve *_nzGanglionBiasNerve(const nzGanglion *g);
nzNerve *_nzNetAddBias(nzNet *net, nzGanglion *g, const char *synname);

/* kernels of nerves */
void _nzNerveForward(const nzNerve *nerve, const double *ysrc, double *zdst);
void _nzNerveBackward(const nzNerve *nerve, const double *gz, const double *ysrc, double *gw, double *gysrc);

/* add a ganglion or a nerve without preparing the network. */
nzGanglion *_nzNetAddGanglion(nzNet *net, const char *name, int type, int n, int spatial_num, const int spatial[], const char *func);
nzNerve *_nzNetConnectGanglia(nzNet *net, int type, nzGanglion *src, nzGanglion *dst, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, bool transpose, const char *name, const char *synname);
bool _nzNetAddSynapse(nzNet *net, nzSynapse *syn);
bool _nzNameIsValid(const char *name);

/* set properties without preparing the network. */
bool _nzGanglionSetFunc(nzGanglion *g, const char *name, const double *prm);
bool _nzGanglionSetDyn(nzGanglion *g, const char *name, const double *prm);
bool _nzGanglionSetLoss(nzGanglion *g, const char *name, const double *prm);
bool _nzGanglionSetRLS(nzGanglion *g, double lambda, double delta);
bool _nzGanglionCheckRLS(const nzGanglion *g);

/* units of dropout */
int _nzDropoutUnitQuery(const char *name);
const char *_nzDropoutUnitStr(int unit);
int _nzRLSDim(const nzGanglion *g, int *capacity);
void _nzRLSReset(nzGanglion *g);

/* initialize weights of a synapse of a nerve. */
void _nzNerveInitWeight(nzNerve *nerve);
int _nzNerveFanIn(const nzNerve *nerve);

/* the name of a synapse in a file */
const char *_nzSynapseFileNameSel(const nzNet *net, const bool *nsel, const bool *ssel, const nzSynapse *syn, char *buf, size_t size);
#define _nzSynapseFileName(net,syn,buf,size) _nzSynapseFileNameSel( net, NULL, NULL, syn, buf, size )
void _nzNetUnnameFileSynapses(nzNet *net);

/* run the backward pass and accumulate the gradient of the current loss. */
double _nzNetBackward(nzNet *net, bool accumulate);

/* reset the IDs of neurons of a ganglion. */
void _nzGanglionResetID(nzGanglion *g);

/* strings in a binary file */
bool _nzZBDWriteStr(zBinFile *bf, const char *str);
char *_nzZBDReadStr(zBinFile *bf, char *buf, size_t size);
nzNet *_nzNetFReadZBD(zBinFile *bf, nzNet *net);

__END_DECLS

#endif /* __NEUZ_INTERNAL_H__ */
