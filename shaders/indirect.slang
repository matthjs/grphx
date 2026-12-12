// Adds the sky light back onto the scene, after ambient occlusion: diffuse sky light times the
// occlusion, sky reflections times the specular occlusion derived from it (Lagarde 2014), and
// the light nearby surfaces bounce in where they block the sky (visibility bitmask AO). The
// scene pass wrote these to their own targets (see SceneOutput in lighting.slang).
import common;

struct IndirectPush
{
    uint target;   // bindless storage image: the HDR scene, read and written
    uint diffuse;  // bindless textures
    uint specular;
    uint reflectance; // rgb: diffuse reflectance, what the bounce light is multiplied by
    uint ao;
    uint depth;
    uint width;
    uint height;
    int aoEnabled;
    float bounce; // strength of the bounce light, 0: off
};
[[vk::push_constant]] ConstantBuffer<IndirectPush> push;

// Occlusion of a reflection lobe: smooth surfaces seen head-on are occluded less than their
// ambient occlusion says, rough ones and grazing views about as much.
float specularOcclusion(float nv, float ao, float roughness)
{
    return saturate(pow(nv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

static const uint kGroupSize = 8;
// An 8x8 output group uses a 4x4 half-resolution tile plus a one-texel filter border.
static const int kTileSize = int(kGroupSize / 2) + 2;
groupshared float4 aoTile[kTileSize * kTileSize];
groupshared float depthTile[kTileSize * kTileSize];

float4 upsampleAo(int2 pixel, int2 tileOrigin, int2 maxTap, float center)
{
    float4 open = float4(0.0, 0.0, 0.0, 1.0);

    int2 origin = min(pixel / 2, maxTap);
    float4 sum = float4(0.0);
    float weights = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 tap = origin + int2(x, y);
            if (any(tap < 0) || any(tap > maxTap))
                continue;
            int2 local = tap - tileOrigin;
            int index = local.y * kTileSize + local.x;
            float weight = aoTapWeight(center, depthTile[index], tap * 2 - pixel);
            sum += aoTile[index] * weight;
            weights += weight;
        }
    }
    return weights > 0.0 ? sum / weights : open;
}

[shader("compute")]
[numthreads(kGroupSize, kGroupSize, 1)]
void computeMain(
    uint3 id : SV_DispatchThreadID,
    uint3 group : SV_GroupID,
    uint index : SV_GroupIndex)
{
    int2 maxTap = max(int2(push.width, push.height) / 2, 1) - 1;
    int2 tileOrigin = min(int2(group.xy) * int(kGroupSize / 2), maxTap) - 1;
    if (push.aoEnabled != 0)
    {
        if (index < kTileSize * kTileSize)
        {
            int2 tap = tileOrigin + int2(index % kTileSize, index / kTileSize);
            if (all(tap >= 0) && all(tap <= maxTap))
            {
                depthTile[index] = gTextures[push.depth].Load(int3(tap * 2, 0)).r;
                aoTile[index] = gTextures[push.ao].Load(int3(tap, 0));
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (id.x >= push.width || id.y >= push.height)
        return;
    // The sky already holds its final colour and alpha. All lanes must reach the tile
    // barrier above before any can leave.
    float depth = gTextures[push.depth].Load(int3(id.xy, 0)).r;
    if (depth <= 0.0)
        return;
    float4 diffuse = gTextures[push.diffuse].Load(int3(id.xy, 0));
    float4 specular = gTextures[push.specular].Load(int3(id.xy, 0));
    float4 ao = float4(0.0, 0.0, 0.0, 1.0); // rgb: bounce light, a: visibility
    if (push.aoEnabled != 0)
        ao = upsampleAo(int2(id.xy), tileOrigin, maxTap, depth);
    float3 sky = diffuse.rgb * ao.a + specular.rgb * specularOcclusion(diffuse.a, ao.a, specular.a);
    if (push.bounce > 0.0)
        sky += gTextures[push.reflectance].Load(int3(id.xy, 0)).rgb * ao.rgb * push.bounce;
    float3 color = gStorageImages[push.target][id.xy].rgb;
    gStorageImages[push.target][id.xy] = float4(color + sky, 1.0);
}
