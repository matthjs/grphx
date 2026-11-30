// Shared definitions for all shaders. Structs must match src/gfx/renderer.cpp exactly.
module common;

// --- Bindless resources (see src/gfx/bindless.hpp) ---
[[vk::binding(0, 0)]] public Texture2D gTextures[];
[[vk::binding(1, 0)]] public SamplerState gSamplers[];
[[vk::binding(2, 0)]] public RWTexture2D<float4> gStorageImages[];
[[vk::binding(3, 0)]] public Texture2DArray gTextureArrays[];
[[vk::binding(4, 0)]] public SamplerComparisonState gComparisonSamplers[];

// --- Per-frame constants, read through a GPU pointer ---
public struct SceneData
{
    public float4x4 viewProj;
    public float4x4 invViewProj;
    public float4 cameraPos;
    public float4 sunDir;    // xyz: direction towards the sun
    public float4 sunColor;  // rgb: color * intensity
    public float4 skyZenith;
    public float4 skyHorizon;
    public float4 groundColor;
    public float4 player;   // xyz: player position, w: grass interaction radius (0 = none)
    public float4 lighting; // x: sky light, y: fog height falloff, z: cloud coverage, w: cloud speed
    public float time;
    public float fogDensity;
    public int shadingStyle;
    public int debugView;

    public float4x4 shadowViewProj[4];
    public float4 cascadeSplits; // view depth where each cascade ends
    public float4 cascadeTexels; // world-space size of one shadow texel per cascade
    public float4 shadowParams;  // x: enabled, y: filter radius in texels, z: 1 / resolution
    public uint shadowMap;
    public uint shadowSampler;
    public uint padding0;
    public uint padding1;
};

public struct Vertex
{
    public float4 position;
    public float4 normal;
    public float4 color;
};

public struct SkinnedVertex
{
    public float4 position;
    public float4 normal;
    public float4 color;
    public uint4 joints;
    public float4 weights;
};

// Fullscreen triangle from the vertex index alone: covers the screen with 3 vertices and no buffers.
public float4 fullscreenTriangle(uint vertexId, out float2 uv)
{
    uv = float2((vertexId << 1) & 2, vertexId & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Stylized sky: gradient from horizon to zenith, plus a soft sun disk and glow.
public float3 skyColor(SceneData scene, float3 direction)
{
    float up = direction.y;
    float t = pow(saturate(up), 0.45);
    float3 sky = lerp(scene.skyHorizon.rgb, scene.skyZenith.rgb, t);

    // Below the horizon: fade into a hazy version of the ground color.
    float3 belowHorizon = lerp(scene.skyHorizon.rgb, scene.groundColor.rgb * 0.6, saturate(-up * 3.0));
    sky = up < 0.0 ? belowHorizon : sky;

    float sunAmount = max(dot(direction, normalize(scene.sunDir.xyz)), 0.0);
    float disk = smoothstep(0.9993, 0.9996, sunAmount);
    float glow = pow(sunAmount, 64.0) * 0.4 + pow(sunAmount, 8.0) * 0.15;
    return sky + scene.sunColor.rgb * (disk * 4.0 + glow);
}
