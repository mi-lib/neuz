/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net_zbd - I/O of networks in binary files.
 */

#include <neuz/neuz_net_internal.h>

/* A binary file of a network is a ZBD file of ZEDA, the version field of whose header is the version of
 * the format of neuZ (NZ_ZBD_VERSION). It consists of
 *  - magic string "neuZ" and flags of what is saved,
 *  - settings of the network (name, time step, BPTT and optimizer),
 *  - ganglia except the constant ganglion for biases (name, type, shape, functions, combination, RLS, IDs),
 *  - synapses (name in the file, rate scale and weights),
 *  - nerves (name, source, destination, delay, synapse, transpose, type and convolution settings),
 *  - named records of tensors "owner/item" (lossweight, m, v, P and x).
 * A string is the length followed by characters without the terminator.
 */

/* a selection of a part of a network to be written; the null pointer selects the whole network. */
typedef struct{
  char *ganglion; /* 0: not selected, 1: selected, 2: selected to be an input ganglion */
  bool *nerve;
  bool *synapse;
} _nzZBDSel;

#define _NZ_ZBD_SEL_NONE  0
#define _NZ_ZBD_SEL_YES   1
#define _NZ_ZBD_SEL_INPUT 2

#define _nzZBDSelGanglion(sel,i) ( (sel) ? (sel)->ganglion[i] : _NZ_ZBD_SEL_YES )
#define _nzZBDSelNerve(sel,i)    ( (sel) ? (sel)->nerve[i] : true )
#define _nzZBDSelSynapse(sel,i)  ( (sel) ? (sel)->synapse[i] : true )

/* the name of a synapse in a file of a selected part of a network. */
#define _nzZBDSynapseName(net,sel,syn,buf,size) \
  _nzSynapseFileNameSel( net, (sel) ? (sel)->nerve : NULL, (sel) ? (sel)->synapse : NULL, syn, buf, size )

#define NZ_ZBD_MAGIC "neuZ"

/* ********************************************************** */
/* primitives
 * ********************************************************** */

/* write a string. */
bool _nzZBDWriteStr(zBinFile *bf, const char *str)
{
  int i, len;

  len = str ? strlen( str ) : 0;
  if( zBinFileIntFWrite( bf, len ) < 1 ) return false;
  for( i=0; i<len; i++ )
    if( zBinFileByteFWrite( bf, (byte)str[i] ) < 1 ) return false;
  return true;
}

/* read a string. */
char *_nzZBDReadStr(zBinFile *bf, char *buf, size_t size)
{
  int i, len;
  byte c;

  if( zBinFileIntFRead( bf, &len ) < 1 || len < 0 || (size_t)len >= size ) return NULL;
  for( i=0; i<len; i++ ){
    if( zBinFileByteFRead( bf, &c ) < 1 ) return NULL;
    buf[i] = (char)c;
  }
  buf[len] = '\0';
  return buf;
}

/* write an array of real values with its size. */
static bool _nzZBDWriteDoubles(zBinFile *bf, const double *val, int n)
{
  return zBinFileIntFWrite( bf, n ) == 1 && zBinFileDoubleArrayFWrite( bf, val, n ) == (size_t)n;
}

/* read an array of real values with its size, up to max values. */
static bool _nzZBDReadDoubles(zBinFile *bf, double *val, int max)
{
  int n;

  return zBinFileIntFRead( bf, &n ) == 1 && n >= 0 && n <= max && zBinFileDoubleArrayFRead( bf, val, n ) == (size_t)n;
}

/* ********************************************************** */
/* output
 * ********************************************************** */

/* write settings of a network. */
static bool _nzNetFWriteZBDNet(zBinFile *bf, const nzNet *net, int flags)
{
  return _nzZBDWriteStr( bf, zNamePtr(net) ) &&
         zBinFileDoubleFWrite( bf, net->dt ) == 1 &&
         zBinFileIntFWrite( bf, net->trainer.bptt_k ) == 1 &&
         zBinFileIntFWrite( bf, net->trainer.bptt_h ) == 1 &&
         zBinFileIntFWrite( bf, net->trainer.type ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.rate ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.momentum ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.beta1 ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.beta2 ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.eps ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.decay ) == 1 &&
         zBinFileDoubleFWrite( bf, net->trainer.clip ) == 1 &&
         zBinFileIntFWrite( bf, net->trainer.sched ) == 1 &&
         zBinFileDoubleArrayFWrite( bf, net->trainer.sched_prm, 2 ) == 2 &&
         zBinFileIntFWrite( bf, net->trainer.dropout_period ) == 1 &&
         zBinFileIntFWrite( bf, flags & NZ_SAVE_LEARNING ? net->trainer.step : 0 ) == 1 &&
         zBinFileDoubleFWrite( bf, flags & NZ_SAVE_LEARNING ? net->trainer.ls_loss : 0 ) == 1 &&
         zBinFileDoubleFWrite( bf, flags & NZ_SAVE_LEARNING ? net->trainer.ls_rate : 0 ) == 1 &&
         zBinFileIntFWrite( bf, flags & NZ_SAVE_LEARNING ? net->trainer.ls_shrink : 0 ) == 1;
}

/* write a ganglion. */
/* A ganglion written as an input ganglion has the identity output function, the sum, and neither
 * dynamics, loss, dropout nor RLS learner. */
static bool _nzGanglionFWriteZBD(zBinFile *bf, const nzGanglion *g, bool as_input)
{
  bool dyn, loss, rls;
  int n;

  n = nzGanglionNeuronNum(g);
  dyn = !as_input && !nzDynIsNone( &g->dyn );
  loss = !as_input && !nzLossIsNone( &g->loss );
  rls = !as_input && g->rls;
  if( !_nzZBDWriteStr( bf, zNamePtr(g) ) ||
      zBinFileIntFWrite( bf, as_input ? NZ_GANGLION_INPUT : g->type ) < 1 ||
      zBinFileIntFWrite( bf, g->z->rank ) < 1 ||
      zBinFileIntArrayFWrite( bf, g->z->size, g->z->rank ) < (size_t)g->z->rank ||
      !_nzZBDWriteStr( bf, as_input ? "identity" : nzFuncTypeStr( &g->func ) ) ||
      !_nzZBDWriteDoubles( bf, g->func.prm, as_input ? 0 : nzFuncPrmNum( &g->func ) ) ||
      !_nzZBDWriteStr( bf, nzCombineTypeStr( as_input ? &nz_combine_sum : g->combine ) ) ||
      !_nzZBDWriteStr( bf, dyn ? nzDynTypeStr( &g->dyn ) : NULL ) ||
      !_nzZBDWriteDoubles( bf, g->dyn.prm, dyn ? nzDynPrmNum( &g->dyn ) : 0 ) ||
      !_nzZBDWriteStr( bf, loss ? nzLossTypeStr( &g->loss ) : NULL ) ||
      !_nzZBDWriteDoubles( bf, g->loss.prm, loss ? nzLossPrmNum( &g->loss ) : 0 ) ||
      zBinFileDoubleFWrite( bf, as_input ? 0 : g->dropout ) < 1 ||
      zBinFileIntFWrite( bf, g->dropout_unit ) < 1 ||
      zBinFileIntFWrite( bf, rls ? 1 : 0 ) < 1 ) return false;
  if( rls && ( zBinFileDoubleFWrite( bf, g->rls->lambda ) < 1 || zBinFileDoubleFWrite( bf, g->rls->delta ) < 1 ) )
    return false;
  return zBinFileIntArrayFWrite( bf, zIndexBufNC(g->id), n ) == (size_t)n &&
         zBinFileIntFWrite( bf, g->id_next ) == 1 &&
         zBinFileIntArrayFWrite( bf, zIndexBufNC(g->disabled), n ) == (size_t)n;
}

/* write a nerve. */
static bool _nzNerveFWriteZBD(zBinFile *bf, const nzNet *net, const _nzZBDSel *sel, const nzNerve *nerve)
{
  char buf[BUFSIZ];
  int nsp;

  if( !_nzZBDWriteStr( bf, zNamePtr(nerve) ) ||
      !_nzZBDWriteStr( bf, zNamePtr(nerve->src) ) ||
      !_nzZBDWriteStr( bf, zNamePtr(nerve->dest) ) ||
      zBinFileIntFWrite( bf, nerve->delay ) < 1 ||
      !_nzZBDWriteStr( bf, _nzZBDSynapseName( net, sel, nerve->syn, buf, BUFSIZ ) ) ||
      zBinFileIntFWrite( bf, nerve->transpose ? 1 : 0 ) < 1 ||
      !_nzZBDWriteStr( bf, nzNerveTypeStr( nerve ) ) ) return false;
  if( nerve->com != &nz_nerve_conv ) return true;
  nsp = nerve->src->z->rank - 1;
  return zBinFileIntFWrite( bf, nsp ) == 1 &&
         zBinFileIntArrayFWrite( bf, nerve->ksize, nsp ) == (size_t)nsp &&
         zBinFileIntArrayFWrite( bf, nerve->stride, nsp ) == (size_t)nsp &&
         zBinFileIntArrayFWrite( bf, nerve->pad, nsp ) == (size_t)nsp;
}

/* write a named record of a tensor. */
static bool _nzZBDWriteRecord(zBinFile *bf, const char *owner, const char *item, const zTensorStruct *t)
{
  char name[BUFSIZ];

  zStrCopy( name, owner, BUFSIZ );
  zStrCat( name, "/", BUFSIZ );
  zStrCat( name, item, BUFSIZ );
  return _nzZBDWriteStr( bf, name ) && zTensorFWriteZBD( bf, t );
}

/* records of tensors other than weights; count them if bf is the null pointer. */
static int _nzNetFWriteZBDRecord(zBinFile *bf, const nzNet *net, const _nzZBDSel *sel, int flags)
{
  char buf[BUFSIZ];
  nzGanglion *g;
  nzSynapse *syn;
  int i, n = 0;

#define _NZ_ZBD_RECORD(owner,item,t) do{\
  if( bf && !_nzZBDWriteRecord( bf, owner, item, t ) ) return -1;\
  n++;\
} while(0)
  for( i=1; i<net->ganglion_num; i++ ){
    if( _nzZBDSelGanglion( sel, i ) != _NZ_ZBD_SEL_YES ) continue; /* no record of an input */
    g = net->ganglion[i];
    if( g->loss_weight ) _NZ_ZBD_RECORD( zNamePtr(g), "lossweight", g->loss_weight );
    if( ( flags & NZ_SAVE_LEARNING ) && g->rls ) _NZ_ZBD_RECORD( zNamePtr(g), "P", g->rls->P );
    if( ( flags & NZ_SAVE_STATE ) && g->x ) _NZ_ZBD_RECORD( zNamePtr(g), "x", g->x );
  }
  if( flags & NZ_SAVE_LEARNING )
    for( i=0; i<net->synapse_num; i++ ){
      if( !_nzZBDSelSynapse( sel, i ) ) continue;
      syn = net->synapse[i];
      _nzZBDSynapseName( net, sel, syn, buf, BUFSIZ );
      if( syn->m ) _NZ_ZBD_RECORD( buf, "m", syn->m );
      if( syn->v ) _NZ_ZBD_RECORD( buf, "v", syn->v );
    }
#undef _NZ_ZBD_RECORD
  return n;
}

/* write a network or a selected part of it to an opened binary file. */
static bool _nzNetFWriteZBD(zBinFile *bf, const nzNet *net, const _nzZBDSel *sel, int flags)
{
  char buf[BUFSIZ];
  int i, n;

  if( !_nzNetIsWritable( net ) ) return false;
  zBinFileInfoSet( bf, NZ_ZBD_VERSION, endian_check(), sizeof(int), sizeof(long) );
  if( zBinFileHeaderFWrite( bf ) == 0 ||
      !_nzZBDWriteStr( bf, NZ_ZBD_MAGIC ) ||
      zBinFileIntFWrite( bf, flags ) < 1 ||
      !_nzNetFWriteZBDNet( bf, net, flags ) ) return false;
  /* ganglia except the constant ganglion for biases */
  for( n=0, i=1; i<net->ganglion_num; i++ )
    if( _nzZBDSelGanglion( sel, i ) ) n++;
  if( zBinFileIntFWrite( bf, n ) < 1 ) return false;
  for( i=1; i<net->ganglion_num; i++ )
    if( _nzZBDSelGanglion( sel, i ) &&
        !_nzGanglionFWriteZBD( bf, net->ganglion[i], _nzZBDSelGanglion( sel, i ) == _NZ_ZBD_SEL_INPUT ) ) return false;
  /* synapses */
  for( n=i=0; i<net->synapse_num; i++ )
    if( _nzZBDSelSynapse( sel, i ) ) n++;
  if( zBinFileIntFWrite( bf, n ) < 1 ) return false;
  for( i=0; i<net->synapse_num; i++ )
    if( _nzZBDSelSynapse( sel, i ) &&
        ( !_nzZBDWriteStr( bf, _nzZBDSynapseName( net, sel, net->synapse[i], buf, BUFSIZ ) ) ||
          zBinFileDoubleFWrite( bf, net->synapse[i]->rate_scale ) < 1 ||
          !zTensorFWriteZBD( bf, net->synapse[i]->w ) ) ) return false;
  /* nerves */
  for( n=i=0; i<net->nerve_num; i++ )
    if( _nzZBDSelNerve( sel, i ) ) n++;
  if( zBinFileIntFWrite( bf, n ) < 1 ) return false;
  for( i=0; i<net->nerve_num; i++ )
    if( _nzZBDSelNerve( sel, i ) && !_nzNerveFWriteZBD( bf, net, sel, net->nerve[i] ) ) return false;
  /* other records */
  return zBinFileIntFWrite( bf, _nzNetFWriteZBDRecord( NULL, net, sel, flags ) ) == 1 &&
         _nzNetFWriteZBDRecord( bf, net, sel, flags ) >= 0;
}

/* write a network to a binary file. */
bool nzNetWriteZBD(const nzNet *net, const char *filename, int flags)
{
  zBinFile bf;
  bool ret;

  if( !zBinFileOpen( &bf, filename, "wb" ) ) return false;
  ret = _nzNetFWriteZBD( &bf, net, NULL, flags );
  zBinFileClose( &bf );
  if( !ret ) ZRUNERROR( NZ_ERR_ZBD_FORMAT, filename );
  return ret;
}

/* ********************************************************** */
/* input
 * ********************************************************** */

/* read settings of a network. */
static bool _nzNetFReadZBDNet(zBinFile *bf, nzNet *net)
{
  char name[BUFSIZ];

  if( !_nzZBDReadStr( bf, name, BUFSIZ ) ) return false;
  if( name[0] && !zNameSet( net, name ) ){
    ZALLOCERROR();
    return false;
  }
  return zBinFileDoubleFRead( bf, &net->dt ) == 1 &&
      zBinFileIntFRead( bf, &net->trainer.bptt_k ) == 1 &&
      zBinFileIntFRead( bf, &net->trainer.bptt_h ) == 1 &&
      zBinFileIntFRead( bf, &net->trainer.type ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.rate ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.momentum ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.beta1 ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.beta2 ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.eps ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.decay ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.clip ) == 1 &&
      zBinFileIntFRead( bf, &net->trainer.sched ) == 1 &&
      zBinFileDoubleArrayFRead( bf, net->trainer.sched_prm, 2 ) == 2 &&
      zBinFileIntFRead( bf, &net->trainer.dropout_period ) == 1 &&
      zBinFileIntFRead( bf, &net->trainer.step ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.ls_loss ) == 1 &&
      zBinFileDoubleFRead( bf, &net->trainer.ls_rate ) == 1 &&
      zBinFileIntFRead( bf, &net->trainer.ls_shrink ) == 1 && net->trainer.dropout_period >= 1 &&
      net->trainer.ls_rate >= 0 && net->trainer.ls_shrink >= 0 && net->trainer.ls_shrink <= NZ_TRAIN_ARMIJO_SHRINK_MAX &&
      net->dt > 0 && net->trainer.bptt_k >= 1 && net->trainer.bptt_h >= 1 &&
      net->trainer.type >= NZ_TRAIN_SGD && net->trainer.type <= NZ_TRAIN_ARMIJO &&
      net->trainer.sched >= NZ_TRAIN_SCHED_CONST && net->trainer.sched <= NZ_TRAIN_SCHED_EXP;
}

/* read a ganglion. */
static bool _nzGanglionFReadZBD(zBinFile *bf, nzNet *net)
{
  char name[BUFSIZ], fname[BUFSIZ], cname[BUFSIZ], dname[BUFSIZ], lname[BUFSIZ];
  double fprm[NZ_FUNC_PRM_NUM], dprm[NZ_DYN_PRM_MAX], lprm[NZ_LOSS_PRM_NUM], lambda, delta, dropout;
  int type, rank, *shape = NULL, rls, unit, n, i;
  nzGanglion *g;
  bool ret = false;

  if( !_nzZBDReadStr( bf, name, BUFSIZ ) ||
      zBinFileIntFRead( bf, &type ) < 1 ||
      ( type != NZ_GANGLION_NORMAL && type != NZ_GANGLION_INPUT ) ||
      zBinFileIntFRead( bf, &rank ) < 1 || rank < 1 ) return false;
  if( !( shape = zAlloc( int, rank ) ) ){
    ZALLOCERROR();
    return false;
  }
  memset( fprm, 0, sizeof(fprm) );
  memset( dprm, 0, sizeof(dprm) );
  memset( lprm, 0, sizeof(lprm) );
  if( zBinFileIntArrayFRead( bf, shape, rank ) < (size_t)rank ||
      !_nzZBDReadStr( bf, fname, BUFSIZ ) || !_nzZBDReadDoubles( bf, fprm, NZ_FUNC_PRM_NUM ) ||
      !_nzZBDReadStr( bf, cname, BUFSIZ ) ||
      !_nzZBDReadStr( bf, dname, BUFSIZ ) || !_nzZBDReadDoubles( bf, dprm, NZ_DYN_PRM_MAX ) ||
      !_nzZBDReadStr( bf, lname, BUFSIZ ) || !_nzZBDReadDoubles( bf, lprm, NZ_LOSS_PRM_NUM ) ||
      zBinFileDoubleFRead( bf, &dropout ) < 1 || zBinFileIntFRead( bf, &unit ) < 1 ||
      !( dropout >= 0 && dropout < 1 ) || unit < NZ_DROPOUT_ELEM || unit > NZ_DROPOUT_GANGLION ||
      ( dropout > 0 && type != NZ_GANGLION_NORMAL ) ||
      zBinFileIntFRead( bf, &rls ) < 1 ) goto TERMINATE;
  if( rls && ( zBinFileDoubleFRead( bf, &lambda ) < 1 || zBinFileDoubleFRead( bf, &delta ) < 1 ) ) goto TERMINATE;
  if( !( g = _nzNetAddGanglion( net, name, type, shape[0], rank-1, shape+1, NULL ) ) ||
      !_nzGanglionSetFunc( g, fname, fprm ) ||
      !_nzGanglionSetCombine( g, cname ) ||
      ( dname[0] && !_nzGanglionSetDyn( g, dname, dprm ) ) ||
      ( lname[0] && !_nzGanglionSetLoss( g, lname, lprm ) ) ||
      ( rls && !_nzGanglionSetRLS( g, lambda, delta ) ) ) goto TERMINATE;
  g->dropout = dropout;
  g->dropout_unit = unit;
  n = nzGanglionNeuronNum(g);
  if( zBinFileIntArrayFRead( bf, zIndexBufNC(g->id), n ) < (size_t)n ||
      zBinFileIntFRead( bf, &g->id_next ) < 1 ||
      zBinFileIntArrayFRead( bf, zIndexBufNC(g->disabled), n ) < (size_t)n ) goto TERMINATE;
  for( i=0; i<n; i++ )
    if( zIndexElemNC(g->id,i) < 0 || zIndexElemNC(g->id,i) >= g->id_next ) goto TERMINATE;
  ret = true;
 TERMINATE:
  zFree( shape );
  return ret;
}

/* read a synapse. */
static bool _nzSynapseFReadZBD(zBinFile *bf, nzNet *net)
{
  char name[BUFSIZ];
  double rate_scale;
  nzSynapse *syn;
  zTensor w;

  if( !_nzZBDReadStr( bf, name, BUFSIZ ) ||
      zBinFileDoubleFRead( bf, &rate_scale ) < 1 ||
      !( w = zTensorFReadZBD( bf ) ) ) return false;
  if( !( syn = _nzSynapseAlloc( name, w->rank, w->size, NULL ) ) ){
    zTensorFree( w );
    return false;
  }
  zTensorCopy( w, syn->w );
  zTensorFree( w );
  syn->rate_scale = rate_scale;
  if( !_nzNetAddSynapse( net, syn ) ){
    _nzSynapseFree( syn );
    return false;
  }
  return true;
}

/* find a synapse by its name in a file. */
static nzSynapse *_nzNetFindSynapseZBD(const nzNet *net, const char *name)
{
  char buf[BUFSIZ];
  int i;

  for( i=0; i<net->synapse_num; i++ )
    if( strcmp( _nzSynapseFileName( net, net->synapse[i], buf, BUFSIZ ), name ) == 0 ) return net->synapse[i];
  return NULL;
}

/* read a nerve. */
static bool _nzNerveFReadZBD(zBinFile *bf, nzNet *net)
{
  char name[BUFSIZ], src[BUFSIZ], dest[BUFSIZ], synname[BUFSIZ], type[BUFSIZ];
  const nzNerveCom *com;
  int delay, transpose, nsp, *ksize = NULL;
  nzGanglion *gs, *gd;
  nzSynapse *syn;
  bool ret = false;

  if( !_nzZBDReadStr( bf, name, BUFSIZ ) ||
      !_nzZBDReadStr( bf, src, BUFSIZ ) ||
      !_nzZBDReadStr( bf, dest, BUFSIZ ) ||
      zBinFileIntFRead( bf, &delay ) < 1 ||
      !_nzZBDReadStr( bf, synname, BUFSIZ ) ||
      zBinFileIntFRead( bf, &transpose ) < 1 ||
      !_nzZBDReadStr( bf, type, BUFSIZ ) ||
      !( com = nzNerveQuery( type ) ) ) return false;
  if( !( gs = nzNetFindGanglion( net, src ) ) || !( gd = nzNetFindGanglion( net, dest ) ) ){
    ZRUNERROR( NZ_ERR_GANGLION_NOT_FOUND, gs ? dest : src );
    return false;
  }
  if( !( syn = _nzNetFindSynapseZBD( net, synname ) ) ){
    ZRUNERROR( NZ_ERR_SYNAPSE_NOT_FOUND, synname );
    return false;
  }
  if( com == &nz_nerve_conv ){
    if( zBinFileIntFRead( bf, &nsp ) < 1 || nsp != gs->z->rank - 1 || nsp < 1 ) return false;
    if( !( ksize = zAlloc( int, 3*nsp ) ) ){
      ZALLOCERROR();
      return false;
    }
    if( zBinFileIntArrayFRead( bf, ksize, 3*nsp ) < (size_t)(3*nsp) ) goto TERMINATE;
  }
  ret = _nzNetConnectGanglia( net, com, gs, gd, NULL, delay, ksize, ksize ? ksize+nsp : NULL, ksize ? ksize+2*nsp : NULL,
    syn, transpose ? true : false, name[0] ? name : NULL, NULL ) != NULL;
 TERMINATE:
  zFree( ksize );
  return ret;
}

/* read a named record of a tensor. */
static bool _nzNetFReadZBDRecord(zBinFile *bf, nzNet *net)
{
  char name[BUFSIZ], *item;
  nzGanglion *g;
  nzSynapse *syn;
  zTensor t = NULL, tmp;

  if( !_nzZBDReadStr( bf, name, BUFSIZ ) || !( item = strrchr( name, '/' ) ) ) return false;
  *item++ = '\0';
  if( ( g = nzNetFindGanglion( net, name ) ) ){
    if( strcmp( item, "lossweight" ) == 0 ){
      if( !nzGanglionHasLoss( g ) ) return false;
      if( !g->loss_weight && !( g->loss_weight = zTensorAllocCapacity( g->z->rank, g->z->size, g->z->capacity ) ) ) return false;
      t = g->loss_weight;
    } else
    if( strcmp( item, "P" ) == 0 ){
      t = g->rls ? g->rls->P : NULL;
    } else
    if( strcmp( item, "x" ) == 0 ){
      t = g->x;
    }
  } else
  if( ( syn = _nzNetFindSynapseZBD( net, name ) ) ){
    if( strcmp( item, "m" ) == 0 ) t = syn->m; else
    if( strcmp( item, "v" ) == 0 ) t = syn->v;
  }
  if( t ){
    if( !zTensorCopyFReadZBD( bf, t ) ){
      ZRUNERROR( NZ_ERR_ZBD_RECORD, name );
      return false;
    }
    return true;
  }
  /* a record that does not match the network (e.g. states of another optimizer) is skipped */
  if( !( tmp = zTensorFReadZBD( bf ) ) ) return false;
  zTensorFree( tmp );
  return true;
}

/* read a network from an opened binary file. */
nzNet *_nzNetFReadZBD(zBinFile *bf, nzNet *net)
{
  char magic[BUFSIZ];
  int flags, i, n;

  nzNetInit( net );
  if( !zBinFileHeaderFRead( bf ) ||
      !_nzZBDReadStr( bf, magic, BUFSIZ ) || strcmp( magic, NZ_ZBD_MAGIC ) != 0 ){
    ZRUNERROR( NZ_ERR_ZBD_FORMAT, "(unknown magic)" );
    return NULL;
  }
  if( bf->version != NZ_ZBD_VERSION ){
    ZRUNERROR( NZ_ERR_ZBD_VERSION, bf->version );
    return NULL;
  }
  if( zBinFileIntFRead( bf, &flags ) < 1 || !_nzNetFReadZBDNet( bf, net ) ) goto FAILURE;
  if( zBinFileIntFRead( bf, &n ) < 1 ) goto FAILURE;
  for( i=0; i<n; i++ )
    if( !_nzGanglionFReadZBD( bf, net ) ) goto FAILURE;
  if( zBinFileIntFRead( bf, &n ) < 1 ) goto FAILURE;
  for( i=0; i<n; i++ )
    if( !_nzSynapseFReadZBD( bf, net ) ) goto FAILURE;
  if( zBinFileIntFRead( bf, &n ) < 1 ) goto FAILURE;
  for( i=0; i<n; i++ )
    if( !_nzNerveFReadZBD( bf, net ) ) goto FAILURE;
  if( !_nzNetPrepare( net ) ) goto FAILURE;
  if( zBinFileIntFRead( bf, &n ) < 1 ) goto FAILURE;
  for( i=0; i<n; i++ )
    if( !_nzNetFReadZBDRecord( bf, net ) ) goto FAILURE;
  _nzNetUnnameFileSynapses( net );
  return net;
 FAILURE:
  nzNetDestroy( net );
  return NULL;
}

/* read a network from a binary file. */
nzNet *nzNetReadZBD(nzNet *net, const char *filename)
{
  zBinFile bf;

  nzNetInit( net );
  if( !zBinFileOpen( &bf, filename, "rb" ) ) return NULL;
  if( !( net = _nzNetFReadZBD( &bf, net ) ) ) ZRUNERROR( NZ_ERR_ZBD_FORMAT, filename );
  zBinFileClose( &bf );
  return net;
}

/* ********************************************************** */
/* clone and pick
 * ********************************************************** */

/* copy a network or a selected part of it through a ZBD data on memory. */
static nzNet *_nzNetCopyZBD(const nzNet *net, const _nzZBDSel *sel, nzNet *copy)
{
  zBinFile bf;

  nzNetInit( copy );
  if( !zBinFileOpenMem( &bf ) ) return NULL;
  if( _nzNetFWriteZBD( &bf, net, sel, NZ_SAVE_LEARNING | NZ_SAVE_STATE ) ){
    zBinFileRewind( &bf );
    copy = _nzNetFReadZBD( &bf, copy );
  } else
    copy = NULL;
  zBinFileClose( &bf );
  return copy;
}

/* clone a network. */
nzNet *nzNetClone(const nzNet *net, nzNet *clone)
{
  return _nzNetCopyZBD( net, NULL, clone );
}

/* the index of a ganglion that can be an end of a picked network. */
static int _nzNetPickGanglionIndex(const nzNet *net, const nzGanglion *g)
{
  int i;

  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i] == g ) break;
  if( i == net->ganglion_num ){
    ZRUNERROR( NZ_ERR_PICK_GANGLION, g ? zName(g) : "(null)" );
    return -1;
  }
  if( i == 0 ){
    ZRUNERROR( NZ_ERR_PICK_BIAS, zName(g) );
    return -1;
  }
  return i;
}

/* select the part of a network from inputs to outputs. */
static bool _nzNetPickSelect(const nzNet *net, nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, _nzZBDSel *sel, int *stack)
{
  nzGanglion *g;
  nzNerve *nerve;
  int i, j, k, top = 0;

  for( i=0; i<in_num; i++ ){
    if( ( k = _nzNetPickGanglionIndex( net, in[i] ) ) < 0 ) return false;
    sel->ganglion[k] = _NZ_ZBD_SEL_INPUT;
  }
  for( i=0; i<out_num; i++ ){
    if( ( k = _nzNetPickGanglionIndex( net, out[i] ) ) < 0 ) return false;
    if( sel->ganglion[k] ) continue;
    sel->ganglion[k] = _NZ_ZBD_SEL_YES;
    stack[top++] = k;
  }
  /* trace nerves backward from the outputs, and stop at the inputs */
  while( top > 0 ){
    g = net->ganglion[stack[--top]];
    for( i=0; i<g->_in_num; i++ ){
      nerve = g->_in[i];
      for( j=0; net->nerve[j]!=nerve; j++ );
      sel->nerve[j] = true;
      for( j=0; net->synapse[j]!=nerve->syn; j++ );
      sel->synapse[j] = true;
      for( k=1; k<net->ganglion_num; k++ )
        if( net->ganglion[k] == nerve->src ) break;
      if( k == net->ganglion_num || sel->ganglion[k] ) continue; /* the constant ganglion or visited */
      sel->ganglion[k] = _NZ_ZBD_SEL_YES;
      stack[top++] = k;
    }
  }
  return true;
}

/* pick a part of a network from inputs to outputs. */
nzNet *nzNetPick(const nzNet *net, nzGanglion *in[], int in_num, nzGanglion *out[], int out_num, nzNet *sub)
{
  _nzZBDSel sel;
  int *stack;

  nzNetInit( sub );
  if( out_num < 1 ){
    ZRUNERROR( NZ_ERR_PICK_NO_OUTPUT );
    return NULL;
  }
  sel.ganglion = zAllocZero( char, net->ganglion_num );
  sel.nerve = zAllocZero( bool, net->nerve_num );
  sel.synapse = zAllocZero( bool, net->synapse_num );
  stack = zAlloc( int, net->ganglion_num );
  if( ( net->ganglion_num > 0 && ( !sel.ganglion || !stack ) ) ||
      ( net->nerve_num > 0 && !sel.nerve ) || ( net->synapse_num > 0 && !sel.synapse ) ){
    ZALLOCERROR();
    sub = NULL;
  } else
  if( !_nzNetPickSelect( net, in, in_num, out, out_num, &sel, stack ) )
    sub = NULL;
  else
    sub = _nzNetCopyZBD( net, &sel, sub );
  zFree( sel.ganglion );
  zFree( sel.nerve );
  zFree( sel.synapse );
  zFree( stack );
  return sub;
}
