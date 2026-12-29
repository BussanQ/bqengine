#include <metal_stdlib>
using namespace metal;

// Projection inputs are stored in the selected activation format. Accumulators,
// residual streams, raw projections and recurrent state always stay in float.
#ifdef BQ_ACT_BF16
using Act = bfloat;
using Act2 = bfloat2;
using Act4 = bfloat4;
using ActTile = simdgroup_bfloat8x8;
#else
using Act = float;
using Act2 = float2;
using Act4 = float4;
using ActTile = simdgroup_float8x8;
#endif
