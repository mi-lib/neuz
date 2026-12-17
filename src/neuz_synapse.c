/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_synapse - synapse.
 */

#include <neuz/neuz_synapse_internal.h>

/* allocate a synapse. */
nzSynapse *_nzSynapseAlloc(const char *name, int rank, const int shape[], const int capacity[])
{
  nzSynapse *syn;

  if( !( syn = zAlloc( nzSynapse, 1 ) ) ){
    ZALLOCERROR();
    return NULL;
  }
  if( name && !zNameSet( syn, name ) ){
    ZALLOCERROR();
    goto FAILURE;
  }
  if( !( syn->w = zTensorAllocCapacity( rank, shape, capacity ) ) ||
      !( syn->g = zTensorAllocCapacity( rank, shape, capacity ) ) ) goto FAILURE;
  syn->rate_scale = 1;
  return syn;
 FAILURE:
  _nzSynapseFree( syn );
  return NULL;
}

/* free a synapse. */
void _nzSynapseFree(nzSynapse *syn)
{
  if( !syn ) return;
  zNameFree( syn );
  zTensorFree( syn->w );
  zTensorFree( syn->g );
  zTensorFree( syn->m );
  zTensorFree( syn->v );
  zFree( syn );
}

/* allocate states of the optimizer of a synapse. */
bool _nzSynapsePrepareTrain(nzSynapse *syn, int nstate)
{
  if( nstate >= 1 ){
    if( !syn->m && !( syn->m = zTensorAllocCapacity( syn->w->rank, syn->w->shape, syn->w->capacity ) ) ) return false;
  } else{
    zTensorFree( syn->m ); syn->m = NULL;
  }
  if( nstate >= 2 ){
    if( !syn->v && !( syn->v = zTensorAllocCapacity( syn->w->rank, syn->w->shape, syn->w->capacity ) ) ) return false;
  } else{
    zTensorFree( syn->v ); syn->v = NULL;
  }
  return true;
}

/* initialize weights by Glorot's method. */
void nzSynapseInitGlorot(nzSynapse *syn, int fan_in, int fan_out)
{
  double a;

  a = fan_in + fan_out > 0 ? sqrt( 6.0 / ( fan_in + fan_out ) ) : 0;
  zTensorRandUniform( syn->w, -a, a );
}

/* initialize weights by He's method. */
void nzSynapseInitHe(nzSynapse *syn, int fan_in)
{
  double a;

  a = fan_in > 0 ? sqrt( 6.0 / fan_in ) : 0;
  zTensorRandUniform( syn->w, -a, a );
}
