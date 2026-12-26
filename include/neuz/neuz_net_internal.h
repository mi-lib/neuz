/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_net_internal.h
 * \brief internal functions of networks.
 * \author Zhidao
 *
 * The functions and the macros declared in neuz_*_internal.h are used inside neuZ, and are open to users
 * who extend neuZ (e.g. a new type of nerves by nzNerveCom). They are not included by neuz.h, and their
 * specifications can be changed without keeping compatibility.
 * The internal headers form layers of synapses, ganglia, nerves and networks in this order, and each of
 * them includes that of the lower layer. A source file includes the internal header of its own layer,
 * and does not use functions of the upper layers.
 */

#ifndef __NEUZ_NET_INTERNAL_H__
#define __NEUZ_NET_INTERNAL_H__

#include <neuz/neuz_net.h>
#include <neuz/neuz_nerve_internal.h>

__BEGIN_DECLS

/* check if a name is valid ('/' is reserved for names of records in a binary file). */
bool _nzNameIsValid(const char *name);

/* the constant ganglion for biases. */
#define _nzNetBias(net) (net)->ganglion[0]

/* prepare workspace of a network after a change of the structure or the setting. */
bool _nzNetPrepare(nzNet *net);

/* add a ganglion, a nerve, a bias or a synapse without preparing the network. */
nzGanglion *_nzNetAddGanglion(nzNet *net, const char *name, int type, int n, int spatial_num, const int spatial[], const char *func);
/* check if a network can be written to a file (modulated nerves are not supported yet). */
bool _nzNetIsWritable(const nzNet *net);

nzNerve *_nzNetConnectGanglia(nzNet *net, const nzNerveCom *com, nzGanglion *src, nzGanglion *dest, nzGanglion *mod, int delay, const int ksize[], const int stride[], const int pad[], nzSynapse *syn, bool transpose, const char *name, const char *synname);
nzNerve *_nzNetAddBias(nzNet *net, nzGanglion *g, bool spatial, const char *synname);
bool _nzNetAddSynapse(nzNet *net, nzSynapse *syn);

/* RLS learner of a ganglion with incoming nerves */
bool _nzGanglionCheckRLS(const nzGanglion *g);
int _nzRLSDim(const nzGanglion *g, int *capacity);

/* computation of the inputs of a ganglion by its combination */
#define _nzGanglionContrib(g,j) ( (g)->_c->buf + (j)*(g)->_c->stride[0] ) /* j-th contribution (j = m: workspace) */
void _nzGanglionComputeContrib(nzGanglion *g, int k);
void _nzGanglionInputSum(nzGanglion *g);
void _nzGanglionInputCombine(nzGanglion *g);
void _nzGanglionBackwardInSum(nzGanglion *g, int k, int kmax, bool accumulate);
void _nzGanglionBackwardInCombine(nzGanglion *g, int k, int kmax, bool accumulate);
void _nzGanglionJVPInSum(nzGanglion *g);
void _nzGanglionJVPInCombine(nzGanglion *g);

/* run the backward pass and accumulate the gradient of the current loss. */
double _nzNetBackward(nzNet *net, bool accumulate);

/* the name of a synapse in a file */
const char *_nzSynapseFileNameSel(const nzNet *net, const bool *nsel, const bool *ssel, const nzSynapse *syn, char *buf, size_t size);
#define _nzSynapseFileName(net,syn,buf,size) _nzSynapseFileNameSel( net, NULL, NULL, syn, buf, size )
void _nzNetUnnameFileSynapses(nzNet *net);

/* strings in a binary file */
bool _nzZBDWriteStr(zBinFile *bf, const char *str);
char *_nzZBDReadStr(zBinFile *bf, char *buf, size_t size);
nzNet *_nzNetFReadZBD(zBinFile *bf, nzNet *net);

__END_DECLS

#endif /* __NEUZ_NET_INTERNAL_H__ */
