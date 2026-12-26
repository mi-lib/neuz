/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_net_ztk - I/O of networks in ZTK format.
 */

#include <neuz/neuz_net_internal.h>

/* ********************************************************** */
/* names of synapses in files
 * ********************************************************** */

/* the base of the name of an unnamed synapse in a file: "dest<-src" of the first nerve that refers it.
 * Only the nerves selected by nsel are referred, if nsel is not the null pointer. */
static bool _nzSynapseFileBase(const nzNet *net, const bool *nsel, const nzSynapse *syn, char *buf, size_t size)
{
  int i;

  for( i=0; i<net->nerve_num; i++ )
    if( ( !nsel || nsel[i] ) && net->nerve[i]->syn == syn ){
      zStrCopy( buf, zName(net->nerve[i]->dest), size );
      zStrCat( buf, "<-", size );
      zStrCat( buf, zName(net->nerve[i]->src), size );
      return true;
    }
  zStrCopy( buf, "synapse", size );
  return false;
}

/* the name of a synapse in a file. */
/* A named synapse keeps its name. An unnamed synapse is named "dest<-src" after the first nerve that refers
 * it, followed by "#index" if the name is not unique. The name exists only in the file. If nsel and ssel
 * are not the null pointers, only the nerves and the synapses selected by them are written in the file,
 * and the name is the one in the network that consists of them. */
const char *_nzSynapseFileNameSel(const nzNet *net, const bool *nsel, const bool *ssel, const nzSynapse *syn, char *buf, size_t size)
{
  char other[BUFSIZ];
  int i, index;

  if( zNamePtr(syn) ){
    zStrCopy( buf, zNamePtr(syn), size );
    return buf;
  }
  _nzSynapseFileBase( net, nsel, syn, buf, size );
  for( i=0; i<net->synapse_num; i++ ){
    if( net->synapse[i] == syn || ( ssel && !ssel[i] ) ) continue;
    if( zNamePtr(net->synapse[i]) )
      zStrCopy( other, zNamePtr(net->synapse[i]), BUFSIZ );
    else
      _nzSynapseFileBase( net, nsel, net->synapse[i], other, BUFSIZ );
    if( strcmp( buf, other ) == 0 ) break;
  }
  if( i < net->synapse_num ){
    for( index=i=0; net->synapse[i]!=syn; i++ )
      if( !ssel || ssel[i] ) index++;
    sprintf( other, "#%d", index );
    zStrCat( buf, other, size );
  }
  return buf;
}

/* remove names of synapses that are the same with the names given to unnamed synapses in files. */
/* The names of all candidates are removed at first, since the name given to an unnamed synapse depends
 * on whether the other synapses are named or not. */
void _nzNetUnnameFileSynapses(nzNet *net)
{
  char buf[BUFSIZ], **name;
  bool *match;
  int i;

  if( net->synapse_num == 0 ) return;
  name = zAlloc( char*, net->synapse_num );
  match = zAllocZero( bool, net->synapse_num );
  if( !name || !match ){
    ZALLOCERROR();
    goto TERMINATE;
  }
  for( i=0; i<net->synapse_num; i++ ){
    name[i] = zNamePtr(net->synapse[i]);
    if( name[i] && strstr( name[i], "<-" ) )
      zNameSetPtr( net->synapse[i], NULL );
    else
      name[i] = NULL;
  }
  for( i=0; i<net->synapse_num; i++ )
    if( name[i] && strcmp( _nzSynapseFileName( net, net->synapse[i], buf, BUFSIZ ), name[i] ) == 0 )
      match[i] = true;
  for( i=0; i<net->synapse_num; i++ ){
    if( !name[i] ) continue;
    if( match[i] )
      zFree( name[i] );
    else
      zNameSetPtr( net->synapse[i], name[i] );
  }
 TERMINATE:
  zFree( name );
  zFree( match );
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
/* data handed to the callbacks of ZTK properties
 * ********************************************************** */

/* The callbacks read the attributes of a tag that are needed before an object is created or found (the
 * name, the size of a ganglion, the source and the destination of a nerve, etc.) into this data, and
 * apply the other keys to the object (g, syn or nerve). For output, flags tells what to print. */
typedef struct{
  nzNet *net;
  int flags;
  const char *dir;
  /* attributes of the current tag */
  char name[BUFSIZ];
  bool named;
  int type, n, nsp, *spatial;
  bool sized, created;
  int bias; /* -1 if unspecified */
  nzGanglion *g;
  nzSynapse *syn;
  nzNerve *nerve;
  nzGanglion *src, *dest;
  const nzNerveCom *ncom; /* the null pointer if unspecified */
  int delay;
  bool transpose;
  char synname[BUFSIZ];
  int *ksize, *stride, *pad;
  int nksize, nstride, npad;
} _nzZTKData;

#define _nzZTKDataPtr(obj) ( (_nzZTKData *)(obj) )
#define _nzZTKNet(obj)     _nzZTKDataPtr(obj)->net
#define _nzZTKTrainer(obj) ( &_nzZTKNet(obj)->trainer )
#define _nzZTKGanglion(obj) _nzZTKDataPtr(obj)->g
#define _nzZTKSynapse(obj) _nzZTKDataPtr(obj)->syn
#define _nzZTKNerve(obj)   _nzZTKDataPtr(obj)->nerve

/* initialize data of ZTK properties. */
static void _nzZTKDataInit(_nzZTKData *data, nzNet *net, int flags, const char *dir)
{
  memset( data, 0, sizeof(_nzZTKData) );
  data->net = net;
  data->flags = flags;
  data->dir = dir;
}

/* reset the attributes of a tag. */
static void _nzZTKDataReset(_nzZTKData *data)
{
  zFree( data->spatial );
  zFree( data->ksize );
  zFree( data->stride );
  zFree( data->pad );
  data->name[0] = data->synname[0] = '\0';
  data->named = data->sized = data->created = data->transpose = false;
  data->bias = -1;
  data->type = NZ_GANGLION_NORMAL;
  data->n = data->nsp = data->delay = 0;
  data->nksize = data->nstride = data->npad = 0;
  data->g = NULL;
  data->syn = NULL;
  data->nerve = NULL;
  data->src = data->dest = NULL;
  data->ncom = NULL;
}

/* evaluate keys of the current tag; a tag without keys is accepted. */
static void *_nzZTKEvalKey(void *obj, ZTK *ztk, const ZTKPrp prp[], size_t prpnum)
{
  return ZTKKeyRewind( ztk ) ? ZTKEvalKey( obj, NULL, ztk, prp, prpnum ) : obj;
}
#define __nzZTKEvalKey(obj,ztk,prp) _nzZTKEvalKey( obj, ztk, prp, _ZTKPrpNum(prp) )

/* read up to n real values of the current key. */
static int _nzZTKDoubles(ZTK *ztk, double *val, int n)
{
  int i;

  for( i=0; i<n && ZTKValPtr(ztk); i++ ) val[i] = ZTKDouble( ztk );
  return i;
}

/* read all integer values of the current key into a newly allocated array. */
static int *_nzZTKInts(ZTK *ztk, int *n)
{
  int *val, i;

  if( ( *n = ZTKKeyFieldSize( ztk ) ) <= 0 ) return NULL;
  if( !( val = zAlloc( int, *n ) ) ){
    ZALLOCERROR();
    return NULL;
  }
  for( i=0; i<*n; i++ ) val[i] = ZTKInt( ztk );
  return val;
}

/* print a type and its parameters. */
static void _nzZTKFPrintType(FILE *fp, const char *typestr, const double *prm, int n)
{
  int i;

  fprintf( fp, "%s", typestr );
  for( i=0; i<n; i++ ) fprintf( fp, " %.17g", prm[i] );
  fprintf( fp, "\n" );
}

/* print integer values. */
static void _nzZTKFPrintInts(FILE *fp, const int *val, int n)
{
  int i;

  for( i=0; i<n; i++ ) fprintf( fp, i == 0 ? "%d" : " %d", val[i] );
  fprintf( fp, "\n" );
}

/* store the name of a tag. */
static void *_nzZTKNameFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  zStrCopy( _nzZTKDataPtr(obj)->name, ZTKVal(ztk), BUFSIZ );
  _nzZTKDataPtr(obj)->named = true;
  return obj;
}

/* ********************************************************** */
/* [neuz::net]
 * ********************************************************** */

static void *_nzNetNameFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  zNameFree( _nzZTKNet(obj) );
  return zNameSet( _nzZTKNet(obj), ZTKVal(ztk) ) ? obj : NULL;
}
static void *_nzNetDTFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKNet(obj)->dt = ZTKDouble( ztk );
  return obj;
}
static void *_nzNetBPTTFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKTrainer(obj)->bptt_k = ZTKInt( ztk );
  _nzZTKTrainer(obj)->bptt_h = ZTKInt( ztk );
  if( _nzZTKTrainer(obj)->bptt_k < 1 || _nzZTKTrainer(obj)->bptt_h < 1 ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_NET_BPTT, ZTK_TAG_NEUZ_NET );
    return NULL;
  }
  return obj;
}
static void *_nzNetTrainTypeFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  int type;

  if( ( type = nzTrainerTypeQuery( ZTKVal(ztk) ) ) < 0 ){
    ZRUNERROR( NZ_ERR_UNKNOWN_OPT, ZTKVal(ztk) );
    return NULL;
  }
  _nzZTKTrainer(obj)->type = type;
  return obj;
}
static void *_nzNetBetaFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKTrainer(obj)->beta1 = ZTKDouble( ztk );
  if( ZTKValPtr(ztk) ) _nzZTKTrainer(obj)->beta2 = ZTKDouble( ztk );
  return obj;
}
static void *_nzNetScheduleFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  int sched;

  if( ( sched = nzTrainerSchedQuery( ZTKVal(ztk) ) ) < 0 ){
    ZRUNERROR( NZ_ERR_UNKNOWN_SCHED, ZTKVal(ztk) );
    return NULL;
  }
  _nzZTKTrainer(obj)->sched = sched;
  ZTKValNext( ztk );
  _nzZTKDoubles( ztk, _nzZTKTrainer(obj)->sched_prm, 2 );
  return obj;
}
static void *_nzNetDropoutPeriodFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  if( ( _nzZTKTrainer(obj)->dropout_period = ZTKInt( ztk ) ) < 1 ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_NET_DROPOUT_PERIOD, ZTK_TAG_NEUZ_NET );
    return NULL;
  }
  return obj;
}
static void *_nzNetStepFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKTrainer(obj)->step = ZTKInt( ztk );
  return obj;
}

static void *_nzNetLineSearchFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKTrainer(obj)->ls_loss = ZTKDouble( ztk );
  _nzZTKTrainer(obj)->ls_rate = ZTKDouble( ztk );
  _nzZTKTrainer(obj)->ls_shrink = ZTKInt( ztk );
  if( _nzZTKTrainer(obj)->ls_rate < 0 || _nzZTKTrainer(obj)->ls_shrink < 0 || _nzZTKTrainer(obj)->ls_shrink > NZ_TRAIN_ARMIJO_SHRINK_MAX ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_NET_LINESEARCH, ZTK_TAG_NEUZ_NET );
    return NULL;
  }
  return obj;
}

static bool _nzNetNameFPrintZTK(FILE *fp, int i, const void *obj){
  if( !zNamePtr(_nzZTKNet(obj)) ) return false;
  fprintf( fp, "%s\n", zNamePtr(_nzZTKNet(obj)) );
  return true;
}
static bool _nzNetDTFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%.17g\n", _nzZTKNet(obj)->dt );
  return true;
}
static bool _nzNetBPTTFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%d %d\n", _nzZTKTrainer(obj)->bptt_k, _nzZTKTrainer(obj)->bptt_h );
  return true;
}
static bool _nzNetTrainTypeFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%s\n", nzTrainerTypeStr( _nzZTKTrainer(obj)->type ) );
  return true;
}
static bool _nzNetBetaFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%.17g %.17g\n", _nzZTKTrainer(obj)->beta1, _nzZTKTrainer(obj)->beta2 );
  return true;
}
static bool _nzNetScheduleFPrintZTK(FILE *fp, int i, const void *obj){
  _nzZTKFPrintType( fp, nzTrainerSchedStr( _nzZTKTrainer(obj)->sched ), _nzZTKTrainer(obj)->sched_prm, 2 );
  return true;
}
static bool _nzNetDropoutPeriodFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%d\n", _nzZTKTrainer(obj)->dropout_period );
  return true;
}
static bool _nzNetStepFPrintZTK(FILE *fp, int i, const void *obj){
  if( !( _nzZTKDataPtr(obj)->flags & NZ_SAVE_LEARNING ) ) return false;
  fprintf( fp, "%d\n", _nzZTKTrainer(obj)->step );
  return true;
}
static bool _nzNetLineSearchFPrintZTK(FILE *fp, int i, const void *obj){
  if( !( _nzZTKDataPtr(obj)->flags & NZ_SAVE_LEARNING ) || _nzZTKTrainer(obj)->ls_rate == 0 ) return false;
  fprintf( fp, "%.17g %.17g %d\n", _nzZTKTrainer(obj)->ls_loss, _nzZTKTrainer(obj)->ls_rate, _nzZTKTrainer(obj)->ls_shrink );
  return true;
}

/* keys of real values of the setting of training. */
#define _NZ_ZTK_TRAINER_DOUBLE(Name,member) \
static void *_nzNet##Name##FromZTK(void *obj, int i, void *arg, ZTK *ztk){ \
  _nzZTKTrainer(obj)->member = ZTKDouble( ztk ); \
  return obj; \
} \
static bool _nzNet##Name##FPrintZTK(FILE *fp, int i, const void *obj){ \
  fprintf( fp, "%.17g\n", _nzZTKTrainer(obj)->member ); \
  return true; \
}
_NZ_ZTK_TRAINER_DOUBLE( Rate, rate )
_NZ_ZTK_TRAINER_DOUBLE( Momentum, momentum )
_NZ_ZTK_TRAINER_DOUBLE( Eps, eps )
_NZ_ZTK_TRAINER_DOUBLE( Decay, decay )
_NZ_ZTK_TRAINER_DOUBLE( Clip, clip )

static const ZTKPrp __ztk_prp_neuz_net[] = {
  { ZTK_KEY_NEUZ_NET_NAME,           1, _nzNetNameFromZTK,          _nzNetNameFPrintZTK },
  { ZTK_KEY_NEUZ_NET_DT,             1, _nzNetDTFromZTK,            _nzNetDTFPrintZTK },
  { ZTK_KEY_NEUZ_NET_BPTT,           1, _nzNetBPTTFromZTK,          _nzNetBPTTFPrintZTK },
  { ZTK_KEY_NEUZ_NET_TRAINTYPE,      1, _nzNetTrainTypeFromZTK,     _nzNetTrainTypeFPrintZTK },
  { ZTK_KEY_NEUZ_NET_RATE,           1, _nzNetRateFromZTK,          _nzNetRateFPrintZTK },
  { ZTK_KEY_NEUZ_NET_MOMENTUM,       1, _nzNetMomentumFromZTK,      _nzNetMomentumFPrintZTK },
  { ZTK_KEY_NEUZ_NET_BETA,           1, _nzNetBetaFromZTK,          _nzNetBetaFPrintZTK },
  { ZTK_KEY_NEUZ_NET_EPS,            1, _nzNetEpsFromZTK,           _nzNetEpsFPrintZTK },
  { ZTK_KEY_NEUZ_NET_DECAY,          1, _nzNetDecayFromZTK,         _nzNetDecayFPrintZTK },
  { ZTK_KEY_NEUZ_NET_CLIP,           1, _nzNetClipFromZTK,          _nzNetClipFPrintZTK },
  { ZTK_KEY_NEUZ_NET_SCHEDULE,       1, _nzNetScheduleFromZTK,      _nzNetScheduleFPrintZTK },
  { ZTK_KEY_NEUZ_NET_DROPOUT_PERIOD, 1, _nzNetDropoutPeriodFromZTK, _nzNetDropoutPeriodFPrintZTK },
  { ZTK_KEY_NEUZ_NET_STEP,           1, _nzNetStepFromZTK,          _nzNetStepFPrintZTK },
  { ZTK_KEY_NEUZ_NET_LINESEARCH,     1, _nzNetLineSearchFromZTK,    _nzNetLineSearchFPrintZTK },
};

/* read a network from a binary file. */
static void *_nzNetZBDFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  char path[BUFSIZ];
  const char *dir;

  if( ( dir = _nzZTKDataPtr(obj)->dir ) && *dir && ZTKVal(ztk)[0] != '/' ){
    zStrCopy( path, dir, BUFSIZ );
    zStrCat( path, "/", BUFSIZ );
    zStrCat( path, ZTKVal(ztk), BUFSIZ );
  } else
    zStrCopy( path, ZTKVal(ztk), BUFSIZ );
  return nzNetReadZBD( _nzZTKNet(obj), path ) ? obj : NULL;
}

static const ZTKPrp __ztk_prp_neuz_net_zbd[] = {
  { ZTK_KEY_NEUZ_NET_ZBD, 1, _nzNetZBDFromZTK, NULL },
};

static void *_nzNetZBDTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_net_zbd );
}
static void *_nzNetTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_net );
}
static bool _nzNetTagFPrintZTK(FILE *fp, int i, const void *obj){
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_net );
  fprintf( fp, "\n" );
  return true;
}

/* ********************************************************** */
/* [neuz::ganglion]
 * ********************************************************** */

/* keys read before a ganglion is created or found. */
static void *_nzGanglionTypeFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  if( ZTKValCmp( ztk, "input" ) ) _nzZTKDataPtr(obj)->type = NZ_GANGLION_INPUT; else
  if( !ZTKValCmp( ztk, "normal" ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_TYPE, _nzZTKDataPtr(obj)->name );
    return NULL;
  }
  return obj;
}
static void *_nzGanglionSizeFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKData *data = (_nzZTKData *)obj;
  int j;

  data->n = ZTKInt( ztk );
  if( ( data->nsp = ZTKKeyFieldSize( ztk ) - 1 ) > 0 ){
    if( !( data->spatial = zAlloc( int, data->nsp ) ) ){
      ZALLOCERROR();
      return NULL;
    }
    for( j=0; j<data->nsp; j++ ) data->spatial[j] = ZTKInt( ztk );
  }
  data->sized = true;
  return obj;
}

static bool _nzGanglionNameFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%s\n", zName(_nzZTKGanglion(obj)) );
  return true;
}
static bool _nzGanglionTypeFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%s\n", _nzZTKGanglion(obj)->type == NZ_GANGLION_INPUT ? "input" : "normal" );
  return true;
}
static bool _nzGanglionSizeFPrintZTK(FILE *fp, int i, const void *obj){
  _nzZTKFPrintInts( fp, _nzZTKGanglion(obj)->z->size, _nzZTKGanglion(obj)->z->rank );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_ganglion_head[] = {
  { ZTK_KEY_NEUZ_GANGLION_NAME, 1, _nzZTKNameFromZTK,      _nzGanglionNameFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_TYPE, 1, _nzGanglionTypeFromZTK, _nzGanglionTypeFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_SIZE, 1, _nzGanglionSizeFromZTK, _nzGanglionSizeFPrintZTK },
};

static const ZTKPrp __ztk_prp_neuz_ganglion_name[] = {
  { ZTK_KEY_NEUZ_GANGLION_NAME, 1, _nzZTKNameFromZTK, NULL },
};

/* the output function, the dynamics, the loss and dropout. */
static void *_nzGanglionFuncFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  const nzFuncCom *com;
  double prm[NZ_FUNC_PRM_NUM];

  if( !( com = nzFuncQuery( ZTKVal(ztk) ) ) ) return NULL;
  ZTKValNext( ztk );
  memcpy( prm, com->prm_default, sizeof(double)*NZ_FUNC_PRM_NUM );
  _nzZTKDoubles( ztk, prm, com->prm_num );
  return _nzGanglionSetFunc( _nzZTKGanglion(obj), com->typestr, prm ) ? obj : NULL;
}
static void *_nzGanglionCombineFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return _nzGanglionSetCombine( _nzZTKGanglion(obj), ZTKVal(ztk) ) ? obj : NULL;
}
static void *_nzGanglionDynFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  const nzDynCom *com;
  double prm[NZ_DYN_PRM_MAX];

  if( ZTKValCmp( ztk, "none" ) ){
    nzDynSet( &_nzZTKGanglion(obj)->dyn, NULL, NULL );
    return obj;
  }
  if( !( com = nzDynQuery( ZTKVal(ztk) ) ) ) return NULL;
  ZTKValNext( ztk );
  memcpy( prm, com->prm_default, sizeof(double)*NZ_DYN_PRM_MAX );
  _nzZTKDoubles( ztk, prm, com->prm_num );
  return _nzGanglionSetDyn( _nzZTKGanglion(obj), com->typestr, prm ) ? obj : NULL;
}
static void *_nzGanglionLossFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  const nzLossCom *com;
  double prm[NZ_LOSS_PRM_NUM];

  if( ZTKValCmp( ztk, "none" ) )
    return _nzGanglionSetLoss( _nzZTKGanglion(obj), NULL, NULL ) ? obj : NULL;
  if( !( com = nzLossQuery( ZTKVal(ztk) ) ) ) return NULL;
  ZTKValNext( ztk );
  memcpy( prm, com->prm_default, sizeof(double)*NZ_LOSS_PRM_NUM );
  _nzZTKDoubles( ztk, prm, com->prm_num );
  return _nzGanglionSetLoss( _nzZTKGanglion(obj), com->typestr, prm ) ? obj : NULL;
}
static void *_nzGanglionBiasFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKData *data = (_nzZTKData *)obj;

  if( ZTKValCmp( ztk, "true" ) ) data->bias = 1; else
  if( ZTKValCmp( ztk, "spatial" ) ) data->bias = 2; else
  if( ZTKValCmp( ztk, "false" ) ) data->bias = 0; else{
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_BIAS, data->name );
    return NULL;
  }
  if( ZTKValNext( ztk ) ) zStrCopy( data->synname, ZTKVal(ztk), BUFSIZ );
  return obj;
}
static void *_nzGanglionDropoutFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  nzGanglion *g;

  g = _nzZTKGanglion(obj);
  g->dropout = ZTKDouble( ztk );
  g->dropout_unit = NZ_DROPOUT_ELEM;
  if( ZTKValPtr(ztk) && ( g->dropout_unit = _nzDropoutUnitQuery( ZTKVal(ztk) ) ) < 0 ) return NULL;
  if( !( g->dropout >= 0 && g->dropout < 1 ) || ( g->dropout > 0 && g->type != NZ_GANGLION_NORMAL ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_DROPOUT, zName(g) );
    return NULL;
  }
  return obj;
}

static bool _nzGanglionFuncFPrintZTK(FILE *fp, int i, const void *obj){
  const nzFunc *func = &_nzZTKGanglion(obj)->func;

  _nzZTKFPrintType( fp, nzFuncTypeStr( func ), func->prm, nzFuncPrmNum( func ) );
  return true;
}
static bool _nzGanglionDynFPrintZTK(FILE *fp, int i, const void *obj){
  const nzDyn *dyn = &_nzZTKGanglion(obj)->dyn;

  if( nzDynIsNone( dyn ) ) return false;
  _nzZTKFPrintType( fp, nzDynTypeStr( dyn ), dyn->prm, nzDynPrmNum( dyn ) );
  return true;
}
static bool _nzGanglionLossFPrintZTK(FILE *fp, int i, const void *obj){
  const nzLoss *loss = &_nzZTKGanglion(obj)->loss;

  if( nzLossIsNone( loss ) ) return false;
  _nzZTKFPrintType( fp, nzLossTypeStr( loss ), loss->prm, nzLossPrmNum( loss ) );
  return true;
}
/* a ganglion with the sum has a bias by default, and that with another combination does not. */
static bool _nzGanglionBiasFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);
  const nzSynapse *syn;

  if( g->type != NZ_GANGLION_NORMAL ) return false;
  if( !( syn = nzGanglionBias( g ) ) ){
    if( g->combine != &nz_combine_sum ) return false; /* default */
    fprintf( fp, "false\n" );
  } else
  if( nzGanglionBiasIsSpatial( g ) )
    fprintf( fp, "spatial%s%s\n", zNamePtr(syn) ? " " : "", zNamePtr(syn) ? zNamePtr(syn) : "" );
  else
  if( zNamePtr(syn) )
    fprintf( fp, "true %s\n", zNamePtr(syn) );
  else
  if( g->combine != &nz_combine_sum )
    fprintf( fp, "true\n" );
  else
    return false; /* default */
  return true;
}
static bool _nzGanglionCombineFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( g->combine == &nz_combine_sum ) return false;
  fprintf( fp, "%s\n", nzCombineTypeStr( g->combine ) );
  return true;
}
static bool _nzGanglionDropoutFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( g->dropout <= 0 ) return false;
  fprintf( fp, "%.17g %s\n", g->dropout, _nzDropoutUnitStr( g->dropout_unit ) );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_ganglion_func[] = {
  { ZTK_KEY_NEUZ_GANGLION_FUNC,    1, _nzGanglionFuncFromZTK,    _nzGanglionFuncFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_COMBINE, 1, _nzGanglionCombineFromZTK, _nzGanglionCombineFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_DYN,     1, _nzGanglionDynFromZTK,     _nzGanglionDynFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_LOSS,    1, _nzGanglionLossFromZTK,    _nzGanglionLossFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_BIAS,    1, _nzGanglionBiasFromZTK,    _nzGanglionBiasFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_DROPOUT, 1, _nzGanglionDropoutFromZTK, _nzGanglionDropoutFPrintZTK },
};

/* the capacity, IDs of neurons and the RLS learner, which are read after all nerves are connected. */
static bool _nzGanglionIDIsDefault(const nzGanglion *g)
{
  int i;

  if( g->id_next != nzGanglionNeuronNum(g) ) return false;
  for( i=0; i<nzGanglionNeuronNum(g); i++ )
    if( zIndexElemNC(g->id,i) != i ) return false;
  return true;
}

static void *_nzGanglionCapacityFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return nzNetGanglionReserve( _nzZTKNet(obj), _nzZTKGanglion(obj), ZTKInt( ztk ) ) ? obj : NULL;
}
static void *_nzGanglionIDFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  nzGanglion *g;
  int j, id;

  g = _nzZTKGanglion(obj);
  if( ZTKKeyFieldSize( ztk ) != nzGanglionNeuronNum(g) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_ID, zName(g) );
    return NULL;
  }
  for( g->id_next=0, j=0; j<nzGanglionNeuronNum(g); j++ ){
    zIndexSetElemNC( g->id, j, ( id = ZTKInt( ztk ) ) );
    if( id >= g->id_next ) g->id_next = id + 1;
  }
  return obj;
}
static void *_nzGanglionRLSFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  double lambda, delta;

  lambda = ZTKDouble( ztk );
  delta = ZTKDouble( ztk );
  return _nzGanglionCheckRLS( _nzZTKGanglion(obj) ) &&
         _nzGanglionSetRLS( _nzZTKGanglion(obj), lambda, delta ) ? obj : NULL;
}

static bool _nzGanglionCapacityFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( nzGanglionNeuronCapacity(g) == nzGanglionNeuronNum(g) ) return false;
  fprintf( fp, "%d\n", nzGanglionNeuronCapacity(g) );
  return true;
}
static bool _nzGanglionIDFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( _nzGanglionIDIsDefault( g ) ) return false;
  _nzZTKFPrintInts( fp, zIndexBufNC(g->id), nzGanglionNeuronNum(g) );
  return true;
}
static bool _nzGanglionRLSFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( !g->rls ) return false;
  fprintf( fp, "%.17g %.17g\n", g->rls->lambda, g->rls->delta );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_ganglion_learning[] = {
  { ZTK_KEY_NEUZ_GANGLION_CAPACITY, 1, _nzGanglionCapacityFromZTK, _nzGanglionCapacityFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_ID,       1, _nzGanglionIDFromZTK,       _nzGanglionIDFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_RLS,      1, _nzGanglionRLSFromZTK,      _nzGanglionRLSFPrintZTK },
};

/* the weights of the loss and IDs that depend on the keys above. */
static void *_nzGanglionLossWeightFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  nzGanglion *g;

  g = _nzZTKGanglion(obj);
  if( !nzGanglionHasLoss( g ) ||
      ( !g->loss_weight && !( g->loss_weight = zTensorAllocCapacity( g->z->rank, g->z->size, g->z->capacity ) ) ) ||
      !zTensorCopyFromZTK( g->loss_weight, ztk ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_LOSSWEIGHT, zName(g) );
    return NULL;
  }
  return obj;
}
static void *_nzGanglionNextIDFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  int id;

  if( ( id = ZTKInt( ztk ) ) > _nzZTKGanglion(obj)->id_next ) _nzZTKGanglion(obj)->id_next = id;
  return obj;
}
static void *_nzGanglionDisabledFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  while( ZTKValPtr(ztk) )
    if( !nzGanglionDisableNeuron( _nzZTKGanglion(obj), ZTKInt( ztk ) ) ) return NULL;
  return obj;
}

static bool _nzGanglionLossWeightFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( !nzGanglionHasLoss( g ) || !g->loss_weight ) return false;
  zTensorFPrint( fp, g->loss_weight );
  return true;
}
static bool _nzGanglionNextIDFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);

  if( _nzGanglionIDIsDefault( g ) ) return false;
  fprintf( fp, "%d\n", g->id_next );
  return true;
}
static bool _nzGanglionDisabledFPrintZTK(FILE *fp, int i, const void *obj){
  const nzGanglion *g = _nzZTKGanglion(obj);
  int j;
  bool disabled = false;

  for( j=0; j<nzGanglionNeuronNum(g); j++ )
    if( nzGanglionNeuronIsDisabled( g, j ) ){
      fprintf( fp, disabled ? " %d" : "%d", zIndexElemNC(g->id,j) );
      disabled = true;
    }
  if( disabled ) fprintf( fp, "\n" );
  return disabled;
}

static const ZTKPrp __ztk_prp_neuz_ganglion_learning_dep[] = {
  { ZTK_KEY_NEUZ_GANGLION_LOSSWEIGHT, 1, _nzGanglionLossWeightFromZTK, _nzGanglionLossWeightFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_NEXTID,     1, _nzGanglionNextIDFromZTK,     _nzGanglionNextIDFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_DISABLED,   1, _nzGanglionDisabledFromZTK,   _nzGanglionDisabledFPrintZTK },
};

/* the internal states and the inverse correlation matrix. */
static void *_nzGanglionXFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  nzGanglion *g;

  g = _nzZTKGanglion(obj);
  if( !g->x || !zTensorCopyFromZTK( g->x, ztk ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_X, zName(g) );
    return NULL;
  }
  return obj;
}
static void *_nzGanglionPFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  nzGanglion *g;

  g = _nzZTKGanglion(obj);
  if( !g->rls || !zTensorCopyFromZTK( g->rls->P, ztk ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_P, zName(g) );
    return NULL;
  }
  return obj;
}

static bool _nzGanglionXFPrintZTK(FILE *fp, int i, const void *obj){
  if( !( _nzZTKDataPtr(obj)->flags & NZ_SAVE_STATE ) || !_nzZTKGanglion(obj)->x ) return false;
  zTensorFPrint( fp, _nzZTKGanglion(obj)->x );
  return true;
}
static bool _nzGanglionPFPrintZTK(FILE *fp, int i, const void *obj){
  if( !( _nzZTKDataPtr(obj)->flags & NZ_SAVE_LEARNING ) || !_nzZTKGanglion(obj)->rls ) return false;
  zTensorFPrint( fp, _nzZTKGanglion(obj)->rls->P );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_ganglion_state[] = {
  { ZTK_KEY_NEUZ_GANGLION_X, 1, _nzGanglionXFromZTK, _nzGanglionXFPrintZTK },
  { ZTK_KEY_NEUZ_GANGLION_P, 1, _nzGanglionPFromZTK, _nzGanglionPFPrintZTK },
};

/* find a ganglion by the name of the current tag. */
static void *_nzGanglionFindZTK(void *obj, ZTK *ztk){
  _nzZTKData *data = (_nzZTKData *)obj;

  _nzZTKDataReset( data );
  if( !__nzZTKEvalKey( data, ztk, __ztk_prp_neuz_ganglion_name ) ) return NULL;
  if( !( data->g = nzNetFindGanglion( data->net, data->name ) ) ){
    ZRUNERROR( NZ_ERR_GANGLION_NOT_FOUND, data->name );
    return NULL;
  }
  return obj;
}

/* create a ganglion or check its consistency, and set the output function, the dynamics and the loss. */
static void *_nzGanglionTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKData *data = (_nzZTKData *)obj;
  nzGanglion *g;
  int j;

  _nzZTKDataReset( data );
  if( !__nzZTKEvalKey( data, ztk, __ztk_prp_neuz_ganglion_head ) ) return NULL;
  if( !data->named ){
    ZRUNERROR( NZ_ERR_NO_NAME );
    return NULL;
  }
  if( data->sized ){
    if( ( g = nzNetFindGanglion( data->net, data->name ) ) ){ /* override */
      if( g->z->rank != data->nsp + 1 || nzGanglionNeuronNum(g) != data->n || g->type != data->type ) goto INCONSISTENT;
      for( j=0; j<data->nsp; j++ )
        if( g->z->size[j+1] != data->spatial[j] ) goto INCONSISTENT;
    } else{
      if( !( g = _nzNetAddGanglion( data->net, data->name, data->type, data->n, data->nsp, data->spatial, NULL ) ) ) return NULL;
      data->created = true;
    }
  } else
  if( !( g = nzNetFindGanglion( data->net, data->name ) ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_GANGLION_SIZE, data->name );
    return NULL;
  }
  data->g = g;
  if( !__nzZTKEvalKey( data, ztk, __ztk_prp_neuz_ganglion_func ) ) return NULL;
  /* a new normal ganglion with the sum has a bias by default, and an existing one is unchanged */
  if( data->bias < 0 ? data->created && g->type == NZ_GANGLION_NORMAL && g->combine == &nz_combine_sum : data->bias >= 1 )
    return _nzNetAddBias( data->net, g, data->bias == 2, data->synname[0] ? data->synname : NULL ) ? obj : NULL;
  if( data->bias == 0 && _nzGanglionBiasNerve( g ) ) goto INCONSISTENT; /* nothing is deleted */
  return obj;
 INCONSISTENT:
  ZRUNERROR( NZ_ERR_ZTK_OVERRIDE, data->name );
  return NULL;
}
static void *_nzGanglionLearningTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return _nzGanglionFindZTK( obj, ztk ) &&
         __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_ganglion_learning ) &&
         __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_ganglion_learning_dep ) ? obj : NULL;
}
static void *_nzGanglionStateTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return _nzGanglionFindZTK( obj, ztk ) &&
         __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_ganglion_state ) ? obj : NULL;
}

/* the i-th ganglion to be printed (the bias is not printed). */
static nzGanglion *_nzNetPrintedGanglion(const nzNet *net, int i)
{
  int j;

  for( j=0; j<net->ganglion_num; j++ )
    if( net->ganglion[j]->type != NZ_GANGLION_CONST && i-- == 0 ) return net->ganglion[j];
  return NULL;
}

static bool _nzGanglionTagFPrintZTK(FILE *fp, int i, const void *obj){
  _nzZTKGanglion(obj) = _nzNetPrintedGanglion( _nzZTKNet(obj), i );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_ganglion_head );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_ganglion_func );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_ganglion_learning );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_ganglion_learning_dep );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_ganglion_state );
  fprintf( fp, "\n" );
  return true;
}

/* ********************************************************** */
/* [neuz::synapse]
 * ********************************************************** */

static bool _nzSynapseNameFPrintZTK(FILE *fp, int i, const void *obj){
  char buf[BUFSIZ];

  fprintf( fp, "%s\n", _nzSynapseFileName( _nzZTKNet(obj), _nzZTKSynapse(obj), buf, BUFSIZ ) );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_synapse_name[] = {
  { ZTK_KEY_NEUZ_SYNAPSE_NAME, 1, _nzZTKNameFromZTK, _nzSynapseNameFPrintZTK },
};

/* the value, which creates a synapse or overrides it. */
static void *_nzSynapseValueFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKData *data = (_nzZTKData *)obj;
  nzSynapse *syn;
  zTensor w;

  if( ( syn = _nzNetFindSynapseFile( data->net, data->name ) ) ){ /* override */
    if( !zTensorCopyFromZTK( syn->w, ztk ) ){
      ZRUNERROR( NZ_ERR_ZTK_OVERRIDE, data->name );
      return NULL;
    }
    return obj;
  }
  if( !( w = zTensorFromZTK( ztk ) ) ) return NULL;
  if( !( syn = _nzSynapseAlloc( data->name, w->rank, w->size, NULL ) ) ){
    zTensorFree( w );
    return NULL;
  }
  zTensorCopy( w, syn->w );
  zTensorFree( w );
  if( !_nzNetAddSynapse( data->net, syn ) ){
    _nzSynapseFree( syn );
    return NULL;
  }
  return obj;
}
static bool _nzSynapseValueFPrintZTK(FILE *fp, int i, const void *obj){
  zTensorFPrint( fp, _nzZTKSynapse(obj)->w );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_synapse_value[] = {
  { ZTK_KEY_NEUZ_SYNAPSE_VALUE, 1, _nzSynapseValueFromZTK, _nzSynapseValueFPrintZTK },
};

/* the rate scale, which is read after nerves create synapses without values. */
static void *_nzSynapseRateFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKSynapse(obj)->rate_scale = ZTKDouble( ztk );
  return obj;
}
static bool _nzSynapseRateFPrintZTK(FILE *fp, int i, const void *obj){
  if( _nzZTKSynapse(obj)->rate_scale == 1 ) return false;
  fprintf( fp, "%.17g\n", _nzZTKSynapse(obj)->rate_scale );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_synapse_rate[] = {
  { ZTK_KEY_NEUZ_SYNAPSE_RATE, 1, _nzSynapseRateFromZTK, _nzSynapseRateFPrintZTK },
};

/* the states of the optimizer. */
static void *_nzSynapseMFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return !_nzZTKSynapse(obj)->m || zTensorCopyFromZTK( _nzZTKSynapse(obj)->m, ztk ) ? obj : NULL;
}
static void *_nzSynapseVFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return !_nzZTKSynapse(obj)->v || zTensorCopyFromZTK( _nzZTKSynapse(obj)->v, ztk ) ? obj : NULL;
}
static bool _nzSynapseMFPrintZTK(FILE *fp, int i, const void *obj){
  if( !( _nzZTKDataPtr(obj)->flags & NZ_SAVE_LEARNING ) || !_nzZTKSynapse(obj)->m ) return false;
  zTensorFPrint( fp, _nzZTKSynapse(obj)->m );
  return true;
}
static bool _nzSynapseVFPrintZTK(FILE *fp, int i, const void *obj){
  if( !( _nzZTKDataPtr(obj)->flags & NZ_SAVE_LEARNING ) || !_nzZTKSynapse(obj)->v ) return false;
  zTensorFPrint( fp, _nzZTKSynapse(obj)->v );
  return true;
}

static const ZTKPrp __ztk_prp_neuz_synapse_state[] = {
  { ZTK_KEY_NEUZ_SYNAPSE_M, 1, _nzSynapseMFromZTK, _nzSynapseMFPrintZTK },
  { ZTK_KEY_NEUZ_SYNAPSE_V, 1, _nzSynapseVFromZTK, _nzSynapseVFPrintZTK },
};

/* read the name of the current tag, and find the synapse if required. */
static void *_nzSynapseNameZTK(void *obj, ZTK *ztk, bool find){
  _nzZTKData *data = (_nzZTKData *)obj;

  _nzZTKDataReset( data );
  if( !__nzZTKEvalKey( data, ztk, __ztk_prp_neuz_synapse_name ) ) return NULL;
  if( !data->named ){
    ZRUNERROR( NZ_ERR_NO_NAME );
    return NULL;
  }
  if( find && !( data->syn = _nzNetFindSynapseFile( data->net, data->name ) ) ){
    ZRUNERROR( NZ_ERR_SYNAPSE_NOT_FOUND, data->name );
    return NULL;
  }
  return obj;
}

static void *_nzSynapseTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return _nzSynapseNameZTK( obj, ztk, false ) &&
         __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_synapse_value ) ? obj : NULL;
}
static void *_nzSynapseRateTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return _nzSynapseNameZTK( obj, ztk, true ) &&
         __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_synapse_rate ) ? obj : NULL;
}
static void *_nzSynapseStateTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return _nzSynapseNameZTK( obj, ztk, true ) &&
         __nzZTKEvalKey( obj, ztk, __ztk_prp_neuz_synapse_state ) ? obj : NULL;
}

static bool _nzSynapseTagFPrintZTK(FILE *fp, int i, const void *obj){
  _nzZTKSynapse(obj) = _nzZTKNet(obj)->synapse[i];
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_synapse_name );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_synapse_rate );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_synapse_value );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_synapse_state );
  fprintf( fp, "\n" );
  return true;
}

/* ********************************************************** */
/* [neuz::nerve]
 * ********************************************************** */

static void *_nzNerveFromFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  if( !( _nzZTKDataPtr(obj)->src = nzNetFindGanglion( _nzZTKNet(obj), ZTKVal(ztk) ) ) ){
    ZRUNERROR( NZ_ERR_GANGLION_NOT_FOUND, ZTKVal(ztk) );
    return NULL;
  }
  return obj;
}
static void *_nzNerveToFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  if( !( _nzZTKDataPtr(obj)->dest = nzNetFindGanglion( _nzZTKNet(obj), ZTKVal(ztk) ) ) ){
    ZRUNERROR( NZ_ERR_GANGLION_NOT_FOUND, ZTKVal(ztk) );
    return NULL;
  }
  return obj;
}
static void *_nzNerveTypeFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return ( _nzZTKDataPtr(obj)->ncom = nzNerveQuery( ZTKVal(ztk) ) ) ? obj : NULL;
}
static void *_nzNerveDelayFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKDataPtr(obj)->delay = ZTKInt( ztk );
  return obj;
}
static void *_nzNerveSynapseFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  zStrCopy( _nzZTKDataPtr(obj)->synname, ZTKVal(ztk), BUFSIZ );
  return obj;
}
static void *_nzNerveTransposeFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKDataPtr(obj)->transpose = ZTKValCmp( ztk, "true" );
  return obj;
}
static void *_nzNerveKernelFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return ( _nzZTKDataPtr(obj)->ksize = _nzZTKInts( ztk, &_nzZTKDataPtr(obj)->nksize ) ) ? obj : NULL;
}
static void *_nzNerveStrideFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return ( _nzZTKDataPtr(obj)->stride = _nzZTKInts( ztk, &_nzZTKDataPtr(obj)->nstride ) ) ? obj : NULL;
}
static void *_nzNervePadFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  return ( _nzZTKDataPtr(obj)->pad = _nzZTKInts( ztk, &_nzZTKDataPtr(obj)->npad ) ) ? obj : NULL;
}

static bool _nzNerveNameFPrintZTK(FILE *fp, int i, const void *obj){
  if( !zNamePtr(_nzZTKNerve(obj)) ) return false;
  fprintf( fp, "%s\n", zNamePtr(_nzZTKNerve(obj)) );
  return true;
}
static bool _nzNerveFromFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%s\n", zName(_nzZTKNerve(obj)->src) );
  return true;
}
static bool _nzNerveToFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%s\n", zName(_nzZTKNerve(obj)->dest) );
  return true;
}
/* the type is printed except for a dense or a convolution nerve, which is told by the kernel sizes. */
static bool _nzNerveTypeFPrintZTK(FILE *fp, int i, const void *obj){
  const nzNerve *nerve = _nzZTKNerve(obj);

  if( nerve->com == &nz_nerve_dense || nerve->com == &nz_nerve_conv ) return false;
  fprintf( fp, "%s\n", nzNerveTypeStr( nerve ) );
  return true;
}
static bool _nzNerveDelayFPrintZTK(FILE *fp, int i, const void *obj){
  fprintf( fp, "%d\n", _nzZTKNerve(obj)->delay );
  return true;
}
static bool _nzNerveSynapseFPrintZTK(FILE *fp, int i, const void *obj){
  char buf[BUFSIZ];

  fprintf( fp, "%s\n", _nzSynapseFileName( _nzZTKNet(obj), _nzZTKNerve(obj)->syn, buf, BUFSIZ ) );
  return true;
}
static bool _nzNerveTransposeFPrintZTK(FILE *fp, int i, const void *obj){
  if( !_nzZTKNerve(obj)->transpose ) return false;
  fprintf( fp, "true\n" );
  return true;
}
/* parameters of a convolution nerve. */
#define _NZ_ZTK_NERVE_CONV(Name,member) \
static bool _nzNerve##Name##FPrintZTK(FILE *fp, int i, const void *obj){ \
  const nzNerve *nerve = _nzZTKNerve(obj); \
  if( nerve->com != &nz_nerve_conv ) return false; \
  _nzZTKFPrintInts( fp, nerve->member, nerve->src->z->rank - 1 ); \
  return true; \
}
_NZ_ZTK_NERVE_CONV( Kernel, ksize )
_NZ_ZTK_NERVE_CONV( Stride, stride )
_NZ_ZTK_NERVE_CONV( Pad, pad )

static const ZTKPrp __ztk_prp_neuz_nerve[] = {
  { ZTK_KEY_NEUZ_NERVE_NAME,      1, _nzZTKNameFromZTK,        _nzNerveNameFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_FROM,      1, _nzNerveFromFromZTK,      _nzNerveFromFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_TO,        1, _nzNerveToFromZTK,        _nzNerveToFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_TYPE,      1, _nzNerveTypeFromZTK,      _nzNerveTypeFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_DELAY,     1, _nzNerveDelayFromZTK,     _nzNerveDelayFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_SYNAPSE,   1, _nzNerveSynapseFromZTK,   _nzNerveSynapseFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_TRANSPOSE, 1, _nzNerveTransposeFromZTK, _nzNerveTransposeFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_KERNEL,    1, _nzNerveKernelFromZTK,    _nzNerveKernelFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_STRIDE,    1, _nzNerveStrideFromZTK,    _nzNerveStrideFPrintZTK },
  { ZTK_KEY_NEUZ_NERVE_PAD,       1, _nzNervePadFromZTK,       _nzNervePadFPrintZTK },
};

/* find a nerve by name, or by the source, the destination and the delay. */
static nzNerve *_nzNetFindNerveZTK(const nzNet *net, const char *name, const nzGanglion *src, const nzGanglion *dest, int delay)
{
  int i;

  if( name ) return nzNetFindNerve( net, name );
  for( i=0; i<net->nerve_num; i++ )
    if( !zNamePtr(net->nerve[i]) && net->nerve[i]->src == src && net->nerve[i]->dest == dest && net->nerve[i]->delay == delay )
      return net->nerve[i];
  return NULL;
}

/* fill the stride and the padding of a convolution nerve with the default values. */
static bool _nzNerveConvPrmZTK(_nzZTKData *data, int nsp)
{
  int j;

  if( nsp == 0 ){
    ZRUNERROR( NZ_ERR_CONV_SPATIAL, zName(data->src) );
    return false;
  }
  if( data->nksize != nsp ||
      ( data->stride && data->nstride != nsp ) || ( data->pad && data->npad != nsp ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_NERVE_KERNEL, zName(data->dest) );
    return false;
  }
  if( !data->stride ){
    if( !( data->stride = zAlloc( int, nsp ) ) ){
      ZALLOCERROR();
      return false;
    }
    for( j=0; j<nsp; j++ ) data->stride[j] = 1;
  }
  if( !data->pad && !( data->pad = zAlloc( int, nsp ) ) ){ /* zero-cleared */
    ZALLOCERROR();
    return false;
  }
  return true;
}

/* create a nerve or check its consistency. */
static void *_nzNerveTagFromZTK(void *obj, int i, void *arg, ZTK *ztk){
  _nzZTKData *data = (_nzZTKData *)obj;
  nzSynapse *syn = NULL;
  nzNerve *nerve;
  const char *name;

  _nzZTKDataReset( data );
  if( !__nzZTKEvalKey( data, ztk, __ztk_prp_neuz_nerve ) ) return NULL;
  name = data->named ? data->name : NULL;
  if( !data->src || !data->dest ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, data->src ? ZTK_KEY_NEUZ_NERVE_TO : ZTK_KEY_NEUZ_NERVE_FROM, ZTK_TAG_NEUZ_NERVE );
    return NULL;
  }
  if( data->src->type == NZ_GANGLION_CONST ){
    ZRUNERROR( NZ_ERR_NERVE_FROM_BIAS, zName(data->dest) );
    return NULL;
  }
  /* the type is a convolution if the kernel sizes are given, or dense otherwise, by default */
  if( !data->ncom ) data->ncom = data->ksize ? &nz_nerve_conv : &nz_nerve_dense;
  if( ( data->ncom == &nz_nerve_conv ) != ( data->ksize != NULL ) ){
    ZRUNERROR( NZ_ERR_ZTK_KEY, ZTK_KEY_NEUZ_NERVE_KERNEL, zName(data->dest) );
    return NULL;
  }
  if( data->synname[0] ) syn = _nzNetFindSynapseFile( data->net, data->synname );
  if( ( nerve = _nzNetFindNerveZTK( data->net, name, data->src, data->dest, data->delay ) ) ){ /* override */
    if( nerve->src != data->src || nerve->dest != data->dest || nerve->delay != data->delay ||
        nerve->com != data->ncom || ( data->synname[0] && nerve->syn != syn ) ){
      ZRUNERROR( NZ_ERR_ZTK_OVERRIDE, name ? name : zName(data->dest) );
      return NULL;
    }
    return obj;
  }
  if( data->ksize && !_nzNerveConvPrmZTK( data, data->src->z->rank - 1 ) ) return NULL;
  return _nzNetConnectGanglia( data->net, data->ncom,
    data->src, data->dest, NULL, data->delay, data->ksize, data->stride, data->pad,
    syn, data->transpose, name, !syn && data->synname[0] ? data->synname : NULL ) ? obj : NULL;
}

/* the i-th nerve to be printed (biases are printed as keys of ganglia). */
static nzNerve *_nzNetPrintedNerve(const nzNet *net, int i)
{
  int j;

  for( j=0; j<net->nerve_num; j++ )
    if( !_nzNerveIsBias( net->nerve[j] ) && i-- == 0 ) return net->nerve[j];
  return NULL;
}

static bool _nzNerveTagFPrintZTK(FILE *fp, int i, const void *obj){
  _nzZTKNerve(obj) = _nzNetPrintedNerve( _nzZTKNet(obj), i );
  _ZTKPrpKeyFPrint( fp, obj, __ztk_prp_neuz_nerve );
  fprintf( fp, "\n" );
  return true;
}

/* ********************************************************** */
/* network
 * ********************************************************** */

/* a binary file is read first. */
static const ZTKPrp __ztk_prp_tag_neuz_zbd[] = {
  { ZTK_TAG_NEUZ_NET, 1, _nzNetZBDTagFromZTK, NULL },
};

/* the structure; synapses with values are created before nerves, and the rate scales are set after
 * nerves create the other synapses. */
static const ZTKPrp __ztk_prp_tag_neuz_structure[] = {
  { ZTK_TAG_NEUZ_NET,      1, _nzNetTagFromZTK,         NULL },
  { ZTK_TAG_NEUZ_GANGLION, -1, _nzGanglionTagFromZTK,   NULL },
  { ZTK_TAG_NEUZ_SYNAPSE,  -1, _nzSynapseTagFromZTK,     NULL },
  { ZTK_TAG_NEUZ_NERVE,    -1, _nzNerveTagFromZTK,       NULL },
  { ZTK_TAG_NEUZ_SYNAPSE,  -1, _nzSynapseRateTagFromZTK, NULL },
};

/* the capacities, IDs and RLS learners of ganglia, which are set after the network is prepared. */
static const ZTKPrp __ztk_prp_tag_neuz_learning[] = {
  { ZTK_TAG_NEUZ_GANGLION, -1, _nzGanglionLearningTagFromZTK, NULL },
};

/* the internal states, which are set after the network is prepared again. */
static const ZTKPrp __ztk_prp_tag_neuz_state[] = {
  { ZTK_TAG_NEUZ_GANGLION, -1, _nzGanglionStateTagFromZTK, NULL },
  { ZTK_TAG_NEUZ_SYNAPSE,  -1, _nzSynapseStateTagFromZTK,  NULL },
};

/* output; the numbers of tags are set in nzNetFPrintZTK(). */
static const ZTKPrp __ztk_prp_tag_neuz_fprint[] = {
  { ZTK_TAG_NEUZ_NET,      1, NULL, _nzNetTagFPrintZTK },
  { ZTK_TAG_NEUZ_GANGLION, -1, NULL, _nzGanglionTagFPrintZTK },
  { ZTK_TAG_NEUZ_SYNAPSE,  -1, NULL, _nzSynapseTagFPrintZTK },
  { ZTK_TAG_NEUZ_NERVE,    -1, NULL, _nzNerveTagFPrintZTK },
};

/* reserve synapses to fit the capacities of ganglia. */
static bool _nzNetFitSynapseCapacity(nzNet *net)
{
  nzNerve *nerve;
  zTensor t[4];
  int i, j, ad, as;

  for( i=0; i<net->nerve_num; i++ ){
    nerve = net->nerve[i];
    if( nerve->mod ) continue; /* the scalar weight of a modulated nerve */
    t[0] = nerve->syn->w; t[1] = nerve->syn->g; t[2] = nerve->syn->m; t[3] = nerve->syn->v;
    ad = _nzNerveAxis( nerve, true );
    as = _nzNerveAxis( nerve, false );
    for( j=0; j<4; j++ )
      if( t[j] && ( !zTensorReserve( t[j], ad, nzGanglionNeuronCapacity(nerve->dest) ) ||
                    !zTensorReserve( t[j], as, nzGanglionNeuronCapacity(nerve->src) ) ) ) return false;
  }
  return true;
}

/* create a network from a ZTK format processor. */
nzNet *nzNetFromZTK(nzNet *net, ZTK *ztk, const char *dir)
{
  _nzZTKData data;
  bool tagged;

  nzNetInit( net );
  _nzZTKDataInit( &data, net, 0, dir );
  /* ZTKEvalTag() fails if there is no tag. */
  if( ( tagged = ZTKTagRewind( ztk ) != NULL ) && !_ZTKEvalTag( &data, NULL, ztk, __ztk_prp_tag_neuz_zbd ) )
    goto FAILURE;
  if( ( tagged && !_ZTKEvalTag( &data, NULL, ztk, __ztk_prp_tag_neuz_structure ) ) ||
      !_nzNetFitSynapseCapacity( data.net ) || !_nzNetPrepare( data.net ) ||
      ( tagged && !_ZTKEvalTag( &data, NULL, ztk, __ztk_prp_tag_neuz_learning ) ) ||
      !_nzNetPrepare( data.net ) ||
      ( tagged && !_ZTKEvalTag( &data, NULL, ztk, __ztk_prp_tag_neuz_state ) ) ) goto FAILURE;
  _nzZTKDataReset( &data );
  _nzNetUnnameFileSynapses( data.net );
  return data.net;
 FAILURE:
  _nzZTKDataReset( &data );
  nzNetDestroy( net );
  return NULL;
}

/* read a network from a ZTK file. */
nzNet *nzNetReadZTK(nzNet *net, const char *filename)
{
  ZTK ztk;
  char path[BUFSIZ], dir[BUFSIZ], file[BUFSIZ];

  nzNetInit( net );
  ZTKInit( &ztk );
  if( !ZTKParse( &ztk, filename ) ){
    ZTKDestroy( &ztk );
    return NULL;
  }
  zStrCopy( path, filename, BUFSIZ );
  zGetDirFilename( path, dir, file, BUFSIZ );
  net = nzNetFromZTK( net, &ztk, dir );
  ZTKDestroy( &ztk );
  return net;
}

/* print a network in ZTK format. */
void nzNetFPrintZTK(FILE *fp, const nzNet *net, int flags)
{
  _nzZTKData data;
  ZTKPrp *prp;
  size_t prpnum;
  int i, n;

  if( !_nzNetIsWritable( net ) ) return;
  prpnum = _ZTKPrpNum( __ztk_prp_tag_neuz_fprint );
  if( !( prp = ZTKPrpDup( __ztk_prp_tag_neuz_fprint, prpnum ) ) ){
    ZALLOCERROR();
    return;
  }
  for( n=0, i=0; i<net->ganglion_num; i++ )
    if( net->ganglion[i]->type != NZ_GANGLION_CONST ) n++;
  ZTKPrpSetNum( prp, prpnum, ZTK_TAG_NEUZ_GANGLION, n );
  ZTKPrpSetNum( prp, prpnum, ZTK_TAG_NEUZ_SYNAPSE, net->synapse_num );
  for( n=0, i=0; i<net->nerve_num; i++ )
    if( !_nzNerveIsBias( net->nerve[i] ) ) n++;
  ZTKPrpSetNum( prp, prpnum, ZTK_TAG_NEUZ_NERVE, n );
  _nzZTKDataInit( &data, (nzNet *)net, flags, NULL );
  ZTKPrpTagFPrint( fp, &data, prp, prpnum );
  free( prp );
}

/* write a network to a ZTK file. */
bool nzNetWriteZTK(const nzNet *net, const char *filename, int flags)
{
  FILE *fp;

  if( !_nzNetIsWritable( net ) ) return false;
  if( !( fp = fopen( filename, "w" ) ) ){
    ZOPENERROR( filename );
    return false;
  }
  nzNetFPrintZTK( fp, net, flags );
  fclose( fp );
  return true;
}
