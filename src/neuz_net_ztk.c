/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net_ztk - I/O of networks in ZTK format.
 */

#include "neuz_internal.h"

#define NZ_ZTK_NET      "neuz::net"
#define NZ_ZTK_GANGLION "neuz::ganglion"
#define NZ_ZTK_SYNAPSE  "neuz::synapse"
#define NZ_ZTK_NERVE    "neuz::nerve"

/* ********************************************************** */
/* names of synapses in files
 * ********************************************************** */

/* the base of the name of an unnamed synapse in a file: "dst<-src" of the first nerve that refers it. */
static bool _nzSynapseFileBase(const nzNet *net, const nzSynapse *syn, char *buf, size_t size)
{
  int i;

  for( i=0; i<net->nerve_num; i++ )
    if( net->nerve[i]->syn == syn ){
      zStrCopy( buf, zName(net->nerve[i]->dst), size );
      zStrCat( buf, "<-", size );
      zStrCat( buf, zName(net->nerve[i]->src), size );
      return true;
    }
  zStrCopy( buf, "synapse", size );
  return false;
}

/* the name of a synapse in a file. */
/* A named synapse keeps its name. An unnamed synapse is named "dst<-src" after the first nerve that refers
 * it, followed by "#index" if the name is not unique. The name exists only in the file. */
const char *_nzSynapseFileName(const nzNet *net, const nzSynapse *syn, char *buf, size_t size)
{
  char other[BUFSIZ];
  int i, index = -1;

  if( zNamePtr(syn) ){
    zStrCopy( buf, zNamePtr(syn), size );
    return buf;
  }
  _nzSynapseFileBase( net, syn, buf, size );
  for( i=0; i<net->synapse_num; i++ ){
    if( net->synapse[i] == syn ){
      index = i;
      continue;
    }
    if( zNamePtr(net->synapse[i]) )
      zStrCopy( other, zNamePtr(net->synapse[i]), BUFSIZ );
    else
      _nzSynapseFileBase( net, net->synapse[i], other, BUFSIZ );
    if( strcmp( buf, other ) == 0 ) break;
  }
  if( i < net->synapse_num ){
    for( index=0; net->synapse[index]!=syn; index++ );
    sprintf( other, "#%d", index );
    zStrCat( buf, other, size );
  }
  return buf;
}

/* remove names of synapses that are the same with the names given to unnamed synapses in files. */
void _nzNetUnnameFileSynapses(nzNet *net)
{
  char buf[BUFSIZ], *name;
  int i;

  for( i=0; i<net->synapse_num; i++ ){
    if( !( name = zNamePtr(net->synapse[i]) ) || !strstr( name, "<-" ) ) continue;
    zNameSetPtr( net->synapse[i], NULL );
    if( strcmp( _nzSynapseFileName( net, net->synapse[i], buf, BUFSIZ ), name ) == 0 )
      zFree( name );
    else
      zNameSetPtr( net->synapse[i], name );
  }
}

/* find a synapse by its name in a file. */
static nzSynapse *_nzNetFindSynapseFile(const nzNet *net, const char *name)
{
  char buf[BUFSIZ];
  int i;

  for( i=0; i<net->synapse_num; i++ )
    if( strcmp( _nzSynapseFileName( net, net->synapse[i], buf, BUFSIZ ), name ) == 0 ) return net->synapse[i];
  return NULL;
}

/* ********************************************************** */
/* output
 * ********************************************************** */

/* print an array of integers of IDs of neurons. */
static bool _nzGanglionIDIsDefault(const nzGanglion *g)
{
  int i;

  if( g->id_next != nzGanglionNeuronNum(g) ) return false;
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( zIndexElemNC(g->id,i) != i ) return false;
  return true;
}

/* print a ganglion. */
static void _nzGanglionFPrintZTK(FILE *fp, const nzGanglion *g, int flags)
{
  int i;
  bool disabled = false;

  fprintf( fp, "[%s]\n", NZ_ZTK_GANGLION );
  fprintf( fp, "name: %s\n", zName(g) );
  fprintf( fp, "type: %s\n", g->type == NZ_GANGLION_INPUT ? "input" : "normal" );
  fprintf( fp, "size:" );
  for( i=0; i<g->z->rank; i++ ) fprintf( fp, " %d", g->z->shape[i] );
  fprintf( fp, "\n" );
  if( nzGanglionNeuronCapacity(g) != nzGanglionNeuronNum(g) )
    fprintf( fp, "capacity: %d\n", nzGanglionNeuronCapacity(g) );
  fprintf( fp, "func: %s", nzFuncTypeStr( &g->func ) );
  for( i=0; i<nzFuncPrmNum( &g->func ); i++ ) fprintf( fp, " %.17g", g->func.prm[i] );
  fprintf( fp, "\n" );
  if( nzGanglionHasDyn( g ) ){
    fprintf( fp, "dyn: %s", nzDynTypeStr( &g->dyn ) );
    for( i=0; i<nzDynPrmNum( &g->dyn ); i++ ) fprintf( fp, " %.17g", g->dyn.prm[i] );
    fprintf( fp, "\n" );
  }
  if( nzGanglionHasLoss( g ) ){
    fprintf( fp, "loss: %s", nzLossTypeStr( &g->loss ) );
    for( i=0; i<nzLossPrmNum( &g->loss ); i++ ) fprintf( fp, " %.17g", g->loss.prm[i] );
    fprintf( fp, "\n" );
    if( g->loss_weight ){
      fprintf( fp, "lossweight: " );
      zTensorFPrint( fp, g->loss_weight );
    }
  }
  if( g->rls ) fprintf( fp, "rls: %.17g %.17g\n", g->rls->lambda, g->rls->delta );
  if( g->dropout > 0 ) fprintf( fp, "dropout: %.17g %s\n", g->dropout, _nzDropoutUnitStr( g->dropout_unit ) );
  if( !_nzGanglionIDIsDefault( g ) ){
    fprintf( fp, "id:" );
    for( i=0; i<nzGanglionNeuronNum(g); i++ ) fprintf( fp, " %d", zIndexElemNC(g->id,i) );
    fprintf( fp, "\nnextid: %d\n", g->id_next );
  }
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( nzGanglionNeuronIsDisabled( g, i ) ){
      if( !disabled ) fprintf( fp, "disabled:" );
      fprintf( fp, " %d", zIndexElemNC(g->id,i) );
      disabled = true;
    }
  if( disabled ) fprintf( fp, "\n" );
  if( ( flags & NZ_SAVE_STATE ) && g->x ){
    fprintf( fp, "x: " );
    zTensorFPrint( fp, g->x );
  }
  if( ( flags & NZ_SAVE_LEARNING ) && g->rls ){
    fprintf( fp, "P: " );
    zTensorFPrint( fp, g->rls->P );
  }
  fprintf( fp, "\n" );
}

/* print a network in ZTK format. */
void nzNetFPrintZTK(FILE *fp, const nzNet *net, int flags)
{
  char buf[BUFSIZ];
  nzNerve *nerve;
  nzSynapse *syn;
  int i, j, nsp;

  fprintf( fp, "[%s]\n", NZ_ZTK_NET );
  if( zNamePtr(net) ) fprintf( fp, "name: %s\n", zNamePtr(net) );
  fprintf( fp, "dt: %.17g\n", net->dt );
  fprintf( fp, "bptt: %d %d\n", net->trainer.bptt_k, net->trainer.bptt_h );
  fprintf( fp, "optimizer: %s\n", nzTrainerTypeStr( net->trainer.type ) );
  fprintf( fp, "rate: %.17g\n", net->trainer.rate );
  fprintf( fp, "momentum: %.17g\n", net->trainer.momentum );
  fprintf( fp, "beta: %.17g %.17g\n", net->trainer.beta1, net->trainer.beta2 );
  fprintf( fp, "eps: %.17g\n", net->trainer.eps );
  fprintf( fp, "decay: %.17g\n", net->trainer.decay );
  fprintf( fp, "clip: %.17g\n", net->trainer.clip );
  fprintf( fp, "schedule: %s %.17g %.17g\n", nzTrainerSchedStr( net->trainer.sched ), net->trainer.sched_prm[0], net->trainer.sched_prm[1] );
  fprintf( fp, "dropout_period: %d\n", net->trainer.dropout_period );
  if( flags & NZ_SAVE_LEARNING ) fprintf( fp, "step: %d\n", net->trainer.step );
  fprintf( fp, "\n" );
  for( i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->type != NZ_GANGLION_CONST ) _nzGanglionFPrintZTK( fp, net->ganglion[i], flags );
  for( i=0; i<net->synapse_num; i++ ){
    syn = net->synapse[i];
    fprintf( fp, "[%s]\n", NZ_ZTK_SYNAPSE );
    fprintf( fp, "name: %s\n", _nzSynapseFileName( net, syn, buf, BUFSIZ ) );
    if( syn->rate_scale != 1 ) fprintf( fp, "rate: %.17g\n", syn->rate_scale );
    fprintf( fp, "value: " );
    zTensorFPrint( fp, syn->w );
    if( flags & NZ_SAVE_LEARNING ){
      if( syn->m ){ fprintf( fp, "m: " ); zTensorFPrint( fp, syn->m ); }
      if( syn->v ){ fprintf( fp, "v: " ); zTensorFPrint( fp, syn->v ); }
    }
    fprintf( fp, "\n" );
  }
  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    fprintf( fp, "[%s]\n", NZ_ZTK_NERVE );
    if( zNamePtr(nerve) ) fprintf( fp, "name: %s\n", zNamePtr(nerve) );
    fprintf( fp, "from: %s\n", zName(nerve->src) );
    fprintf( fp, "to: %s\n", zName(nerve->dst) );
    fprintf( fp, "delay: %d\n", nerve->delay );
    fprintf( fp, "synapse: %s\n", _nzSynapseFileName( net, nerve->syn, buf, BUFSIZ ) );
    if( nerve->transpose ) fprintf( fp, "transpose: true\n" );
    if( nerve->type == NZ_NERVE_CONV ){
      nsp = nerve->src->z->rank - 1;
      fprintf( fp, "kernel:" );
      for( j=0; j<nsp; j++ ) fprintf( fp, " %d", nerve->ksize[j] );
      fprintf( fp, "\nstride:" );
      for( j=0; j<nsp; j++ ) fprintf( fp, " %d", nerve->stride[j] );
      fprintf( fp, "\npad:" );
      for( j=0; j<nsp; j++ ) fprintf( fp, " %d", nerve->pad[j] );
      fprintf( fp, "\n" );
    }
    fprintf( fp, "\n" );
  }
}

/* write a network to a ZTK file. */
bool nzNetWriteZTK(const nzNet *net, const char *filename, int flags)
{
  FILE *fp;

  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  nzNetFPrintZTK( fp, net, flags );
  fclose( fp );
  return true;
}

/* ********************************************************** */
/* input
 * ********************************************************** */

/* find a key in the current tag; the values of the key become current. */
static bool _nzZTKFindKey(ZTK *ztk, const char *key)
{
  if( !ZTKKeyRewind( ztk ) ) return false;
  do{
    if( ZTKKeyCmp( ztk, key ) ) return true;
  } while( ZTKKeyNext( ztk ) );
  return false;
}

/* the number of values of the current key. */
#define _nzZTKValNum(ztk) ZTKKeyFieldSize(ztk)

/* read up to n real values of the current key. */
static int _nzZTKDoubles(ZTK *ztk, double *val, int n)
{
  int i;

  for( i=0; i<n && ZTKValPtr(ztk); i++ ) val[i] = ZTKDouble( ztk );
  return i;
}

/* find a nerve by name, or by the source, the destination and the delay. */
static nzNerve *_nzNetFindNerveZTK(const nzNet *net, const char *name, const nzGanglion *src, const nzGanglion *dst, int delay)
{
  int i;

  if( name ) return nzNetFindNerve( net, name );
  for( i=0; i<net->nerve_num; i++ )
    if( !zNamePtr(net->nerve[i]) && net->nerve[i]->src == src && net->nerve[i]->dst == dst && net->nerve[i]->delay == delay )
      return net->nerve[i];
  return NULL;
}

/* apply keys of [neuz::net]. */
static bool _nzNetFromZTKNet(nzNet *net, ZTK *ztk)
{
  int type;

  if( _nzZTKFindKey( ztk, "name" ) ){
    zNameFree( net );
    if( !zNameSet( net, ZTKVal(ztk) ) ) return false;
  }
  if( _nzZTKFindKey( ztk, "dt" ) ) net->dt = ZTKDouble( ztk );
  if( _nzZTKFindKey( ztk, "bptt" ) ){
    net->trainer.bptt_k = ZTKInt( ztk );
    net->trainer.bptt_h = ZTKInt( ztk );
    if( net->trainer.bptt_k < 1 || net->trainer.bptt_h < 1 ){
      ZRUNERROR( NZ_ERR_ZTK_KEY, "bptt", NZ_ZTK_NET );
      return false;
    }
  }
  if( _nzZTKFindKey( ztk, "optimizer" ) ){
    if( ( type = nzTrainerTypeQuery( ZTKVal(ztk) ) ) < 0 ){
      ZRUNERROR( NZ_ERR_UNKNOWN_OPT, ZTKVal(ztk) );
      return false;
    }
    net->trainer.type = type;
  }
  if( _nzZTKFindKey( ztk, "rate" ) ) net->trainer.rate = ZTKDouble( ztk );
  if( _nzZTKFindKey( ztk, "momentum" ) ) net->trainer.momentum = ZTKDouble( ztk );
  if( _nzZTKFindKey( ztk, "beta" ) ){
    net->trainer.beta1 = ZTKDouble( ztk );
    if( ZTKValPtr(ztk) ) net->trainer.beta2 = ZTKDouble( ztk );
  }
  if( _nzZTKFindKey( ztk, "eps" ) ) net->trainer.eps = ZTKDouble( ztk );
  if( _nzZTKFindKey( ztk, "decay" ) ) net->trainer.decay = ZTKDouble( ztk );
  if( _nzZTKFindKey( ztk, "clip" ) ) net->trainer.clip = ZTKDouble( ztk );
  if( _nzZTKFindKey( ztk, "schedule" ) ){
    if( ( type = nzTrainerSchedQuery( ZTKVal(ztk) ) ) < 0 ){
      ZRUNERROR( NZ_ERR_UNKNOWN_SCHED, ZTKVal(ztk) );
      return false;
    }
    net->trainer.sched = type;
    ZTKValNext( ztk );
    _nzZTKDoubles( ztk, net->trainer.sched_prm, 2 );
  }
  if( _nzZTKFindKey( ztk, "dropout_period" ) ){
    if( ( net->trainer.dropout_period = ZTKInt( ztk ) ) < 1 ){
      ZRUNERROR( NZ_ERR_ZTK_KEY, "dropout_period", NZ_ZTK_NET );
      return false;
    }
  }
  if( _nzZTKFindKey( ztk, "step" ) ) net->trainer.step = ZTKInt( ztk );
  return true;
}

/* create a ganglion or check its consistency, and set the output function, the dynamics and the loss. */
static bool _nzNetFromZTKGanglion(nzNet *net, ZTK *ztk)
{
  nzGanglion *g;
  char name[BUFSIZ];
  int type = NZ_GANGLION_NORMAL, n, i, nsp = 0, *spatial = NULL;
  double prm[NZ_DYN_PRM_MAX];
  const nzFuncCom *func;
  const nzDynCom *dyn;
  const nzLossCom *loss;
  bool ret = false;

  if( !_nzZTKFindKey( ztk, "name" ) ){
    ZRUNERROR( NZ_ERR_NO_NAME );
    return false;
  }
  zStrCopy( name, ZTKVal(ztk), BUFSIZ );
  if( _nzZTKFindKey( ztk, "type" ) ){
    if( ZTKValCmp( ztk, "input" ) ) type = NZ_GANGLION_INPUT; else
    if( !ZTKValCmp( ztk, "normal" ) ){
      ZRUNERROR( NZ_ERR_ZTK_KEY, "type", name );
      return false;
    }
  }
  if( _nzZTKFindKey( ztk, "size" ) ){
    n = ZTKInt( ztk );
    if( ( nsp = _nzZTKValNum( ztk ) - 1 ) > 0 ){
      if( !( spatial = zAlloc( int, nsp ) ) ){
        ZALLOCERROR();
        return false;
      }
      for( i=0; i<nsp; i++ ) spatial[i] = ZTKInt( ztk );
    }
    if( ( g = nzNetFindGanglion( net, name ) ) ){ /* override */
      if( g->z->rank != nsp + 1 || nzGanglionNeuronNum(g) != n || g->type != type ) goto INCONSISTENT;
      for( i=0; i<nsp; i++ )
        if( g->z->shape[i+1] != spatial[i] ) goto INCONSISTENT;
    } else
    if( !( g = _nzNetAddGanglion( net, name, type, n, nsp, spatial, NULL ) ) ) goto TERMINATE;
  } else
  if( !( g = nzNetFindGanglion( net, name ) ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, "size", name );
    goto TERMINATE;
  }
  if( _nzZTKFindKey( ztk, "func" ) ){
    if( !( func = nzFuncQuery( ZTKVal(ztk) ) ) ) goto TERMINATE;
    ZTKValNext( ztk );
    memcpy( prm, func->prm_default, sizeof(double)*NZ_FUNC_PRM_NUM );
    _nzZTKDoubles( ztk, prm, func->prm_num );
    if( !_nzGanglionSetFunc( g, func->typestr, prm ) ) goto TERMINATE;
  }
  if( _nzZTKFindKey( ztk, "dyn" ) ){
    if( ZTKValCmp( ztk, "none" ) ){
      nzDynSet( &g->dyn, NULL, NULL );
    } else{
      if( !( dyn = nzDynQuery( ZTKVal(ztk) ) ) ) goto TERMINATE;
      ZTKValNext( ztk );
      memcpy( prm, dyn->prm_default, sizeof(double)*NZ_DYN_PRM_MAX );
      _nzZTKDoubles( ztk, prm, dyn->prm_num );
      if( !_nzGanglionSetDyn( g, dyn->typestr, prm ) ) goto TERMINATE;
    }
  }
  if( _nzZTKFindKey( ztk, "loss" ) ){
    if( ZTKValCmp( ztk, "none" ) ){
      _nzGanglionSetLoss( g, NULL, NULL );
    } else{
      if( !( loss = nzLossQuery( ZTKVal(ztk) ) ) ) goto TERMINATE;
      ZTKValNext( ztk );
      memcpy( prm, loss->prm_default, sizeof(double)*NZ_LOSS_PRM_NUM );
      _nzZTKDoubles( ztk, prm, loss->prm_num );
      if( !_nzGanglionSetLoss( g, loss->typestr, prm ) ) goto TERMINATE;
    }
  }
  if( _nzZTKFindKey( ztk, "lossweight" ) ){
    if( !nzGanglionHasLoss( g ) ||
        ( !g->loss_weight && !( g->loss_weight = zTensorAllocCapacity( g->z->rank, g->z->shape, g->z->capacity ) ) ) ||
        !zTensorCopyFromZTK( g->loss_weight, ztk ) ){
      ZRUNERROR( NZ_ERR_ZTK_KEY, "lossweight", zName(g) );
      goto TERMINATE;
    }
  }
  if( _nzZTKFindKey( ztk, "dropout" ) ){
    g->dropout = ZTKDouble( ztk );
    g->dropout_unit = NZ_DROPOUT_ELEM;
    if( ZTKValPtr(ztk) && ( g->dropout_unit = _nzDropoutUnitQuery( ZTKVal(ztk) ) ) < 0 ) goto TERMINATE;
    if( !( g->dropout >= 0 && g->dropout < 1 ) || ( g->dropout > 0 && g->type != NZ_GANGLION_NORMAL ) ){
      ZRUNERROR( NZ_ERR_ZTK_KEY, "dropout", zName(g) );
      goto TERMINATE;
    }
  }
  ret = true;
  goto TERMINATE;
 INCONSISTENT:
  ZRUNERROR( NZ_ERR_ZTK_OVERRIDE, name );
 TERMINATE:
  zFree( spatial );
  return ret;
}

/* create a synapse from its value or override the value. */
static bool _nzNetFromZTKSynapseValue(nzNet *net, ZTK *ztk)
{
  nzSynapse *syn;
  zTensor w;
  char name[BUFSIZ];

  if( !_nzZTKFindKey( ztk, "name" ) ){
    ZRUNERROR( NZ_ERR_NO_NAME );
    return false;
  }
  zStrCopy( name, ZTKVal(ztk), BUFSIZ );
  if( !_nzZTKFindKey( ztk, "value" ) ) return true;
  if( ( syn = _nzNetFindSynapseFile( net, name ) ) ){ /* override */
    if( !zTensorCopyFromZTK( syn->w, ztk ) ){
      ZRUNERROR( NZ_ERR_ZTK_OVERRIDE, name );
      return false;
    }
    return true;
  }
  if( !( w = zTensorFromZTK( ztk ) ) ) return false;
  if( !( syn = _nzSynapseAlloc( name, w->rank, w->shape, NULL ) ) ){
    zTensorFree( w );
    return false;
  }
  zTensorCopy( w, syn->w );
  zTensorFree( w );
  if( !_nzNetAddSynapse( net, syn ) ){
    _nzSynapseFree( syn );
    return false;
  }
  return true;
}

/* create a nerve or check its consistency. */
static bool _nzNetFromZTKNerve(nzNet *net, ZTK *ztk)
{
  char name[BUFSIZ], synname[BUFSIZ];
  nzGanglion *src, *dst;
  nzSynapse *syn = NULL;
  nzNerve *nerve;
  int delay = 0, nsp, i, *ksize = NULL, *stride = NULL, *pad = NULL;
  bool named, transpose = false, ret = false;

  if( ( named = _nzZTKFindKey( ztk, "name" ) ) ) zStrCopy( name, ZTKVal(ztk), BUFSIZ );
  if( !_nzZTKFindKey( ztk, "from" ) || !( src = nzNetFindGanglion( net, ZTKVal(ztk) ) ) ){
    ZRUNERROR( NZ_ERR_GANGLION_NOT_FOUND, ZTKVal(ztk) );
    return false;
  }
  if( !_nzZTKFindKey( ztk, "to" ) || !( dst = nzNetFindGanglion( net, ZTKVal(ztk) ) ) ){
    ZRUNERROR( NZ_ERR_GANGLION_NOT_FOUND, ZTKVal(ztk) );
    return false;
  }
  if( _nzZTKFindKey( ztk, "delay" ) ) delay = ZTKInt( ztk );
  if( _nzZTKFindKey( ztk, "transpose" ) ) transpose = ZTKValCmp( ztk, "true" );
  synname[0] = '\0';
  if( _nzZTKFindKey( ztk, "synapse" ) ){
    zStrCopy( synname, ZTKVal(ztk), BUFSIZ );
    syn = _nzNetFindSynapseFile( net, synname );
  }
  if( ( nerve = _nzNetFindNerveZTK( net, named ? name : NULL, src, dst, delay ) ) ){ /* override */
    if( nerve->src != src || nerve->dst != dst || nerve->delay != delay || ( synname[0] && nerve->syn != syn ) ){
      ZRUNERROR( NZ_ERR_ZTK_OVERRIDE, named ? name : zName(dst) );
      return false;
    }
    return true;
  }
  nsp = src->z->rank - 1;
  if( _nzZTKFindKey( ztk, "kernel" ) ){
    if( nsp == 0 ){
      ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(src) );
      return false;
    }
    if( !( ksize = zAlloc( int, 3*nsp ) ) ){
      ZALLOCERROR();
      return false;
    }
    stride = ksize + nsp;
    pad = stride + nsp;
    for( i=0; i<nsp; i++ ){
      ksize[i] = ZTKInt( ztk );
      stride[i] = 1;
      pad[i] = 0;
    }
    if( _nzZTKFindKey( ztk, "stride" ) )
      for( i=0; i<nsp; i++ ) stride[i] = ZTKInt( ztk );
    if( _nzZTKFindKey( ztk, "pad" ) )
      for( i=0; i<nsp; i++ ) pad[i] = ZTKInt( ztk );
  }
  ret = _nzNetConnectGanglia( net, ksize ? NZ_NERVE_CONV : NZ_NERVE_DENSE, src, dst, delay, ksize, stride, pad,
    syn, transpose, named ? name : NULL, !syn && synname[0] ? synname : NULL ) != NULL;
  zFree( ksize );
  return ret;
}

/* reserve synapses to fit the capacities of ganglia. */
static bool _nzNetFitSynapseCapacity(nzNet *net)
{
  nzNerve *nerve;
  zTensor t[4];
  int i, j, ad, as;

  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    t[0] = nerve->syn->w; t[1] = nerve->syn->g; t[2] = nerve->syn->m; t[3] = nerve->syn->v;
    ad = nerve->transpose ? 1 : 0;
    as = 1 - ad;
    for( j=0; j<4; j++ )
      if( t[j] && ( !zTensorReserve( t[j], ad, nzGanglionNeuronCapacity(nerve->dst) ) ||
                    !zTensorReserve( t[j], as, nzGanglionNeuronCapacity(nerve->src) ) ) ) return false;
  }
  return true;
}

/* set the rate scale of a synapse. */
static bool _nzNetFromZTKSynapseRate(nzNet *net, ZTK *ztk)
{
  nzSynapse *syn;

  if( !_nzZTKFindKey( ztk, "name" ) || !( syn = _nzNetFindSynapseFile( net, ZTKVal(ztk) ) ) ){
    ZRUNERROR( NZ_ERR_SYNAPSE_NOT_FOUND, ZTKVal(ztk) );
    return false;
  }
  if( _nzZTKFindKey( ztk, "rate" ) ) syn->rate_scale = ZTKDouble( ztk );
  return true;
}

/* set the states of the optimizer of a synapse. */
static bool _nzNetFromZTKSynapseState(nzNet *net, ZTK *ztk)
{
  nzSynapse *syn;

  _nzZTKFindKey( ztk, "name" );
  syn = _nzNetFindSynapseFile( net, ZTKVal(ztk) );
  if( _nzZTKFindKey( ztk, "m" ) && syn->m && !zTensorCopyFromZTK( syn->m, ztk ) ) return false;
  if( _nzZTKFindKey( ztk, "v" ) && syn->v && !zTensorCopyFromZTK( syn->v, ztk ) ) return false;
  return true;
}

/* set the capacity, IDs and the RLS learner of a ganglion. */
static bool _nzNetFromZTKGanglionLearning(nzNet *net, ZTK *ztk)
{
  nzGanglion *g;
  int i, id;
  double lambda, delta;

  _nzZTKFindKey( ztk, "name" );
  g = nzNetFindGanglion( net, ZTKVal(ztk) );
  if( _nzZTKFindKey( ztk, "capacity" ) && !nzGanglionReserve( net, g, ZTKInt( ztk ) ) ) return false;
  if( _nzZTKFindKey( ztk, "id" ) ){
    if( _nzZTKValNum( ztk ) != nzGanglionNeuronNum(g) ){
      ZRUNERROR( NZ_ERR_ZTK_KEY, "id", zName(g) );
      return false;
    }
    for( g->id_next=0, i=0; i<nzGanglionNeuronNum(g); i++ ){
      zIndexSetElemNC( g->id, i, ( id = ZTKInt( ztk ) ) );
      if( id >= g->id_next ) g->id_next = id + 1;
    }
  }
  if( _nzZTKFindKey( ztk, "nextid" ) && ( id = ZTKInt( ztk ) ) > g->id_next ) g->id_next = id;
  if( _nzZTKFindKey( ztk, "disabled" ) )
    while( ZTKValPtr(ztk) )
      if( !nzGanglionDisableNeuron( g, ZTKInt( ztk ) ) ) return false;
  if( _nzZTKFindKey( ztk, "rls" ) ){
    lambda = ZTKDouble( ztk );
    delta = ZTKDouble( ztk );
    if( !_nzGanglionCheckRLS( g ) || !_nzGanglionSetRLS( g, lambda, delta ) ) return false;
  }
  return true;
}

/* set the internal states and the inverse correlation matrix of a ganglion. */
static bool _nzNetFromZTKGanglionState(nzNet *net, ZTK *ztk)
{
  nzGanglion *g;

  _nzZTKFindKey( ztk, "name" );
  g = nzNetFindGanglion( net, ZTKVal(ztk) );
  if( _nzZTKFindKey( ztk, "x" ) && ( !g->x || !zTensorCopyFromZTK( g->x, ztk ) ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, "x", zName(g) );
    return false;
  }
  if( _nzZTKFindKey( ztk, "P" ) && ( !g->rls || !zTensorCopyFromZTK( g->rls->P, ztk ) ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, "P", zName(g) );
    return false;
  }
  return true;
}

/* apply a function to all tags of a type. */
static bool _nzNetFromZTKTags(nzNet *net, ZTK *ztk, const char *tag, bool (* f)(nzNet*,ZTK*))
{
  if( !ZTKTagRewind( ztk ) ) return true;
  do{
    if( ZTKTagCmp( ztk, tag ) && !f( net, ztk ) ) return false;
  } while( ZTKTagNext( ztk ) );
  return true;
}

/* create a network from a ZTK format processor. */
nzNet *nzNetFromZTK(ZTK *ztk, const char *dir)
{
  nzNet *net = NULL;
  char path[BUFSIZ];
  bool found = false;

  /* a binary file is read first */
  if( ZTKTagRewind( ztk ) ) do{
    if( !ZTKTagCmp( ztk, NZ_ZTK_NET ) ) continue;
    found = true;
    if( _nzZTKFindKey( ztk, "zbd" ) ){
      if( dir && *dir && ZTKVal(ztk)[0] != '/' ){
        zStrCopy( path, dir, BUFSIZ );
        zStrCat( path, "/", BUFSIZ );
        zStrCat( path, ZTKVal(ztk), BUFSIZ );
      } else
        zStrCopy( path, ZTKVal(ztk), BUFSIZ );
      if( !( net = nzNetReadZBD( path ) ) ) return NULL;
    }
    break;
  } while( ZTKTagNext( ztk ) );
  if( !net && !( net = nzNetAlloc( NULL ) ) ) return NULL;
  if( found && !_nzNetFromZTKTags( net, ztk, NZ_ZTK_NET, _nzNetFromZTKNet ) ) goto FAILURE;
  if( !_nzNetFromZTKTags( net, ztk, NZ_ZTK_GANGLION, _nzNetFromZTKGanglion ) ||
      !_nzNetFromZTKTags( net, ztk, NZ_ZTK_SYNAPSE, _nzNetFromZTKSynapseValue ) ||
      !_nzNetFromZTKTags( net, ztk, NZ_ZTK_NERVE, _nzNetFromZTKNerve ) ||
      !_nzNetFromZTKTags( net, ztk, NZ_ZTK_SYNAPSE, _nzNetFromZTKSynapseRate ) ||
      !_nzNetFitSynapseCapacity( net ) || !_nzNetPrepare( net ) ||
      !_nzNetFromZTKTags( net, ztk, NZ_ZTK_GANGLION, _nzNetFromZTKGanglionLearning ) ||
      !_nzNetPrepare( net ) ||
      !_nzNetFromZTKTags( net, ztk, NZ_ZTK_GANGLION, _nzNetFromZTKGanglionState ) ||
      !_nzNetFromZTKTags( net, ztk, NZ_ZTK_SYNAPSE, _nzNetFromZTKSynapseState ) ) goto FAILURE;
  _nzNetUnnameFileSynapses( net );
  return net;
 FAILURE:
  nzNetFree( net );
  return NULL;
}

/* read a network from a ZTK file. */
nzNet *nzNetReadZTK(const char *filename)
{
  ZTK ztk;
  nzNet *net;
  char path[BUFSIZ], dir[BUFSIZ], file[BUFSIZ];

  ZTKInit( &ztk );
  if( !ZTKParse( &ztk, filename ) ){
    ZTKDestroy( &ztk );
    return NULL;
  }
  zStrCopy( path, filename, BUFSIZ );
  zGetDirFilename( path, dir, file, BUFSIZ );
  net = nzNetFromZTK( &ztk, dir );
  ZTKDestroy( &ztk );
  return net;
}
