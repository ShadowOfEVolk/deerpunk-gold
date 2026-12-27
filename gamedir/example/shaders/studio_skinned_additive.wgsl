#@shader pass=mesh_transparent queue=1000 filter=linear skinned blend=additive cull=none
#@vertex position float3, normal float3, uv float2, joints uint4, weights float4
#@prop _BaseMap texture2d white
#include "inc/studio.wgsl"
