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
    return objectShadow(scene, worldPos, normal) * characterShadow(scene, worldPos, normal) *
        cloudShadow(scene, worldPos);
}

static const uint kCharacterLayer = 4;

// 16 points spread evenly over the unit disk (Poisson-disk sampling).
static const float2 kPoissonDisk[16] = {
    float2(-0.9465, -0.1484), float2(-0.7431, 0.5353), float2(-0.5863, -0.5975),
    float2(-0.3935, 0.0743), float2(-0.2186, 0.8885), float2(-0.1338, -0.3612),
    float2(-0.0233, -0.9520), float2(0.0657, 0.4218), float2(0.1781, -0.0217),
    float2(0.3264, 0.8226), float2(0.3829, -0.5786), float2(0.5021, 0.2368),
    float2(0.6620, -0.1468), float2(0.7356, 0.5962), float2(0.7914, -0.5654),
    float2(0.9771, 0.1531)};

// Shadows cast by the animated characters, from their own tight map (the cascades leave them
// out). Its texels are about a millimetre, so the filter can be a wide, smooth disk: 16 taps,
// rotated per point so the remaining pattern turns into noise that TAA averages away.
float characterShadow(SceneData scene, float3 worldPos, float3 normal)
{
    if (scene.shadowParams.x < 0.5 || scene.characterShadow.x < 0.5)
        return 1.0;
    float texel = scene.characterShadow.y;
    float3 position = worldPos + normal * texel * 1.5;
    float4 clip = mul(scene.shadowViewProj[kCharacterLayer], float4(position, 1.0));
    float3 coord = clip.xyz / clip.w;
    float2 uv = coord.xy * 0.5 + 0.5;
    float radius = scene.characterShadow.z / (2.0 * texel) * scene.shadowParams.z; // in uv
    if (any(uv < -radius) || any(uv > 1.0 + radius) || coord.z < 0.0)
        return 1.0; // beside the map, or between the characters and the sun
    // Further from the sun than the map reaches: compare at its far end, where only what a
    // character covers is stored.
    float depth = min(coord.z, 0.99999);

    Texture2DArray map = gTextureArrays[scene.shadowMap];
    SamplerComparisonState comparison = gComparisonSamplers[scene.shadowSampler];
    float angle = 6.2831853 * frac(sin(dot(worldPos, float3(12.9898, 78.233, 37.719)) * 1000.0 +
        scene.time * 7.3) * 43758.5453);
    float2x2 rotation = float2x2(cos(angle), -sin(angle), sin(angle), cos(angle));
    float lit = 0.0;
    for (uint idx = 0; idx < 16; ++idx)
    {
        float2 offset = mul(rotation, kPoissonDisk[idx]) * radius;
        lit += map.SampleCmpLevelZero(comparison, float3(uv + offset, float(kCharacterLayer)), depth);
    }
    return lit / 16.0;
}

float objectShadow(SceneData scene, float3 worldPos, float3 normal)
{
    if (scene.shadowParams.x < 0.5)
        return 1.0;
    float depth = viewDepth(scene, worldPos);
    float range = scene.cascadeSplits[3];
    if (depth > range)
        return 1.0;

    // The far cascades are redrawn only every few frames (Renderer::shadowLayersDue), fitted to
    // where the camera was then: where one no longer reaches, the next, coarser one takes over.
    uint cascade = shadowCascade(scene, depth);
    float3 coord;
    float2 uv;
    for (;; ++cascade)
    {
        if (cascade == 4)
            return 1.0;
        float3 position = worldPos + normal * scene.cascadeTexels[cascade] * 1.5;
        float4 clip = mul(scene.shadowViewProj[cascade], float4(position, 1.0));
        coord = clip.xyz / clip.w;
        uv = coord.xy * 0.5 + 0.5;
        if (all(uv >= 0.0) && all(uv <= 1.0))
            break;
    }

    // 3x3 taps of hardware-filtered comparisons nearby (soft edges); far cascades cover so much
    // per texel that one filtered tap looks the same at a ninth of the cost.
    Texture2DArray map = gTextureArrays[scene.shadowMap];
    SamplerComparisonState comparison = gComparisonSamplers[scene.shadowSampler];
    float texel = scene.shadowParams.z;
    float radius = scene.shadowParams.y;
    float lit;
    if (cascade >= 2 || radius == 0.0)
        lit = map.SampleCmpLevelZero(comparison, float3(uv, float(cascade)), coord.z);
    else if (radius == 1.0)
    {
        // Three adjacent bilinear taps have weights [1-f, 1, 1, f] on each axis.
        // Pair adjacent texels and let the comparison sampler interpolate each pair.
        float2 pixel = uv / texel - 0.5;
        float2 f = frac(pixel);
        float2 base = floor(pixel) + 0.5;
        float2 left = 2.0 - f;
        float2 right = 1.0 + f;
        float2 lo = (base - 1.0 + 1.0 / left) * texel;
        float2 hi = (base + 1.0 + f / right) * texel;
        float layer = float(cascade);
        float a = map.SampleCmpLevelZero(comparison, float3(lo, layer), coord.z);
        float b = map.SampleCmpLevelZero(comparison, float3(hi.x, lo.y, layer), coord.z);
        float c = map.SampleCmpLevelZero(comparison, float3(lo.x, hi.y, layer), coord.z);
        float d = map.SampleCmpLevelZero(comparison, float3(hi, layer), coord.z);
        lit = ((a * left.x + b * right.x) * left.y +
            (c * left.x + d * right.x) * right.y) / 9.0;
    }
    else
    {
        // Arbitrary spacing no longer gives adjacent pairs.
        lit = 0.0;
        for (int y = -1; y <= 1; ++y)
        {
            for (int x = -1; x <= 1; ++x)
            {
                float3 sampleCoord = float3(uv + float2(x, y) * (texel * radius), float(cascade));
                lit += map.SampleCmpLevelZero(comparison, sampleCoord, coord.z);
            }
        }
        lit /= 9.0;
    }

    // Fade out towards the end of the shadow range instead of a hard edge.
    return lerp(lit, 1.0, saturate((depth - range * 0.85) / (range * 0.15)));
}
