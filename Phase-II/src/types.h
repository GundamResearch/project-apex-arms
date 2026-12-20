/* Common numeric and execution primitives. Source is assembled by moments.py. */
#ifdef __CUDACC__
 #define INLINE __device__ __forceinline__
 #define ENTRY extern "C" __global__
 #define LOOP(size) int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=size) return;
 #define RESTRICT __restrict__
#else
 #include <math.h>
 #include <stdint.h>
 #include <stddef.h>
 #define INLINE static inline
 #define RESTRICT restrict
 #ifdef _WIN32
  #define ENTRY __declspec(dllexport)
 #else
  #define ENTRY
 #endif
 #define LOOP(size) for(int i=0;i<(size);++i)
#endif
typedef unsigned int U;
typedef unsigned short US;
typedef unsigned char UC;
#ifdef SINGLE
 typedef float R;
 #define SQ sqrtf
 #define EX expf
 #define LN logf
 #define FLOOR floorf
 #define ABS fabsf
 #define POW powf
 #define LN1 log1pf
#else
 typedef double R;
 #define SQ sqrt
 #define EX exp
 #define LN log
 #define FLOOR floor
 #define ABS fabs
 #define POW pow
 #define LN1 log1p
#endif
#define r(x) ((R)(x))
#define ONE r(1)
INLINE R sq(R v){return v*v;}
INLINE R cb(R v){return v*v*v;}
INLINE R low(R a,R b){return a<b?a:b;}
INLINE R high(R a,R b){return a>b?a:b;}
INLINE R bound(R x,R a,R b){return low(b,high(a,x));}
INLINE R clip(R x){return low(ONE,high(r(0),x));}
INLINE R pos(R x){return high(r(0),x);}
INLINE R sigmoid(R x){return ONE/(ONE+EX(-x));}
INLINE R lerp(R a,R b,R t){return a+(b-a)*t;}
INLINE int mini(int a,int b){return a<b?a:b;}
INLINE int maxi(int a,int b){return a>b?a:b;}