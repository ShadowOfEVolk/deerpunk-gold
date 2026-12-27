#@shader pass=mesh_transparent queue=1100 filter=linear blend=additive cull=none
#@vertex position float3, normal float3, uv float2, ext_float2_0 float2, ext_float4_0 float4
#@prop _BaseColor color [1,1,1,1]
#@prop _BaseMap texture2d white
#@prop _NormalMap texture2d white
#@prop _ORMMap texture2d white
#@prop _Metallic float 0.25
#@prop _Deluxe float 0.0
#include "inc/brush.wgsl"
