// Sun shadows from the cascaded shadow map (see Renderer::recordShadowPass).
module shadows;

import common;

// Distance along the camera's view direction (clip w with our projection).
public float viewDepth(SceneData scene, float3 worldPos)
{
    return mul(scene.viewProj, float4(worldPos, 1.0)).w;
}

public uint shadowCascade(SceneData scene, float depth)
{
    uint cascade = 0;
    for (uint idx = 0; idx < 3; ++idx)
    {
        if (depth > scene.cascadeSplits[idx])
            cascade = idx + 1;
    }
    return cascade;
}

// Sunlight let through by the clouds above this point (from the top-down cloud shadow map).
public float cloudShadow(SceneData scene, float3 worldPos)
{
    float strength = scene.cloudShadow.w;
    if (strength <= 0.0)
        return 1.0;
    float2 uv = (worldPos.xz - scene.cloudShadow.xy) / scene.cloudShadow.z + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0))
        return 1.0;
    float lit = gTextures[scene.cloudShadowMap].SampleLevel(gSamplers[scene.linearSampler], uv, 0.0).r;
    return lerp(1.0, lit, strength);
}

// 1 = fully lit, 0 = fully in shadow: objects (cascaded shadow maps) and clouds.
// `normal` offsets the lookup to avoid self-shadowing.
public float sunShadow(SceneData scene, float3 worldPos, float3 normal)
{
    return objectShadow(scene, worldPos, normal) * cloudShadow(scene, worldPos);
}

float objectShadow(SceneData scene, float3 worldPos, float3 normal)
{
    if (scene.shadowParams.x < 0.5)
        return 1.0;
    float depth = viewDepth(scene, worldPos);
    float range = scene.cascadeSplits[3];
    if (depth > range)
        return 1.0;

    uint cascade = shadowCascade(scene, depth);
    float texel = scene.cascadeTexels[cascade];
    float3 position = worldPos + normal * texel * 1.5;
    float4 clip = mul(scene.shadowViewProj[cascade], float4(position, 1.0));
    float3 coord = clip.xyz / clip.w;
    float2 uv = coord.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0))
        return 1.0;

    // 3x3 taps of hardware-filtered comparisons nearby (soft edges); far cascades cover so much
    // per texel that one filtered tap looks the same at a ninth of the cost.
    Texture2DArray map = gTextureArrays[scene.shadowMap];
    SamplerComparisonState comparison = gComparisonSamplers[scene.shadowSampler];
    float spread = scene.shadowParams.z * scene.shadowParams.y;
    int reach = cascade < 2 ? 1 : 0;
    float lit = 0.0;
    for (int y = -reach; y <= reach; ++y)
    {
        for (int x = -reach; x <= reach; ++x)
        {
            float3 sampleCoord = float3(uv + float2(x, y) * spread, float(cascade));
            lit += map.SampleCmpLevelZero(comparison, sampleCoord, coord.z);
        }
    }
    lit /= float((2 * reach + 1) * (2 * reach + 1));

    // Fade out towards the end of the shadow range instead of a hard edge.
    return lerp(lit, 1.0, saturate((depth - range * 0.85) / (range * 0.15)));
}
