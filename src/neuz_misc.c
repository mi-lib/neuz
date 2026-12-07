/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 *
 * neuz_misc - miscellanies.
 */

#include <neuz/neuz_misc.h>

#define NZ_RIDDERS_RATIO 1.4
#define NZ_RIDDERS_ORDER 10

/* numerical derivative by Ridders' method. */
/* The k-th row of the tableau a[k][*] starts from the central difference with a step h / c^k, and the
 * j-th column eliminates the error term of order h^(2j) by Richardson extrapolation. The error of each
 * extrapolated value is estimated from its differences from the two values it is made of. The iteration
 * stops when the diagonal value becomes worse than the best one by a factor, since then round-off errors
 * dominate. */
double nzDiffRidders(double (* f)(double, void*), void *data, double x, double h, double *err)
{
  double a[NZ_RIDDERS_ORDER][NZ_RIDDERS_ORDER];
  double c2 = NZ_RIDDERS_RATIO * NZ_RIDDERS_RATIO, fac, e, best = 0, best_err = HUGE_VAL;
  int i, j;

  for( i=0; i<NZ_RIDDERS_ORDER; i++, h/=NZ_RIDDERS_RATIO ){
    a[i][0] = ( f( x + h, data ) - f( x - h, data ) ) / ( 2 * h );
    for( fac=c2, j=1; j<=i; j++, fac*=c2 ){
      a[i][j] = ( fac * a[i][j-1] - a[i-1][j-1] ) / ( fac - 1 );
      e = zMax( fabs( a[i][j] - a[i][j-1] ), fabs( a[i][j] - a[i-1][j-1] ) );
      if( e <= best_err ){
        best_err = e;
        best = a[i][j];
      }
    }
    if( i == 0 ) best = a[0][0];
    else if( fabs( a[i][i] - a[i-1][i-1] ) >= 2 * best_err ) break;
  }
  if( err ) *err = best_err;
  return best;
}

/* difference between the forward and the backward differences. */
static double _nzDiffGap(double (* f)(double, void*), void *data, double x, double f0, double h, double *scale)
{
  double df, db;

  df = ( f( x + h, data ) - f0 ) / h;
  db = ( f0 - f( x - h, data ) ) / h;
  *scale = 1 + fabs( df ) + fabs( db );
  return fabs( df - db );
}

/* check if a scalar function has a kink at a point. */
/* The gap between the forward and the backward differences is proportional to the step for a smooth
 * function, while it remains even for a small step at a kink. */
bool nzDiffHasKink(double (* f)(double, void*), void *data, double x, double h, double tol)
{
  double f0, gap1, gap2, scale;

  f0 = f( x, data );
  gap1 = _nzDiffGap( f, data, x, f0, h, &scale );
  if( gap1 <= tol * scale ) return false;
  gap2 = _nzDiffGap( f, data, x, f0, 0.1*h, &scale );
  return gap2 > 0.5 * gap1;
}
