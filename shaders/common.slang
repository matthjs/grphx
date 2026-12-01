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
    public float4 sunColor;  // rgb: color * intensity, above the atmosphere
    public float4 groundColor; // light bounced up from the ground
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
    public uint transmittanceLut; // bindless textures, see atmosphere.slang
    public uint skyViewLut;
    public uint clouds;
    public uint linearSampler;
    public uint cloudShadowMap; // bindless texture: sunlight let through by the clouds, top-down
    public uint mirrorTexture;
    public float4 atmosphere; // x: stylization (0 realistic, 1 anime), y: sky brightness, z: sky saturation
    public float4 cloudShadow; // xy: center of the covered area (x, z), z: its size, w: strength
    public int characterShadingStyle; // ShadingStyle for characters (may equal shadingStyle)
    public uint environmentMap;       // bindless: octahedral sky + ground, a GGX-blurred mip per roughness
    public uint skyIrradiance;        // bindless: 9 x 1 spherical-harmonic coefficients
    public uint brdfLut;              // bindless: split-sum scale and bias per (n.v, roughness)
    public int skyLighting; // bits: 0 SH sky irradiance, 1 sky reflections, 2 split sky light, 3 EON
    public int padding0;    // mirrorUv starts on 16 bytes
    public int padding1;
    public int padding2;
    public float4 mirrorUv; // xy: share of the mirror texture rendered, zw: half a texel
    // Water (see water.slang and waves.slang)
    public float4x4 reflectionViewProj; // the water reflection's camera
    public float4x4 reflectionInvViewProj;
    public float4 water;           // x: level, y: choppiness, z: foam, w: 1 = there is water
    public float4 waveScales;      // xyz: 1 / tile size of each wave cascade, w: refraction
    public float4 waterAbsorption; // rgb: per metre
    public float4 waterScattering; // rgb: per metre
    public float4 ripples;         // xy: corner of the ripple area (x, z), z: its size, w: layer
    public uint waveDisplacement;  // bindless texture arrays, one layer per cascade
    public uint waveDerivatives;
    public uint waveMoments;
    public uint waterReflection;   // bindless texture (0xffffffff: none, use the environment map)
    public uint rippleTexture;     // bindless texture array
    public uint waveSampler;       // repeating, anisotropic
    public uint waterReflectionDepth; // bindless texture
    public uint padding3;
    public float4 lake;            // xy: centre (x, z), z: half the side of its square
};

// Is this point within the lake's square, where the ground below the water level is lake bed?
// (Elsewhere hollows may dip below the water level too, but hold no water.)
public bool inLake(SceneData scene, float3 worldPos)
{
    return scene.water.w > 0.5 && all(abs(worldPos.xz - scene.lake.xy) < scene.lake.z);
}

public struct Vertex
{
    public float4 position; // w: metallic
    public float4 normal;   // w: roughness
    public float4 color;    // a: 0 = meadow ground, 1 = surface, 2 = mirror glass
    public float4 surface;  // PBR layers: x clearcoat, y clearcoat roughness, z sheen, w sheen roughness
};

public struct SkinnedVertex
{
    public float4 position;
    public float4 normal;
    public float4 color;
    public uint4 joints;
    public float4 weights;
    public float4 texcoord; // xy: uv, z: 1 + bindless texture index (0 = untextured), w: alpha cutoff
};

// Fullscreen triangle from the vertex index alone: covers the screen with 3 vertices and no buffers.
public float4 fullscreenTriangle(uint vertexId, out float2 uv)
{
    uv = float2((vertexId << 1) & 2, vertexId & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Half-resolution ambient occlusion with a small blur: four bilinear taps cover a 4x4 pixel area.
public float blurredAo(Texture2D ao, SamplerState linear, float2 uv)
{
    float width;
    float height;
    ao.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);
    return 0.25 * (ao.SampleLevel(linear, uv + texel * float2(-1.0, -1.0), 0.0).r
                   + ao.SampleLevel(linear, uv + texel * float2(1.0, -1.0), 0.0).r
                   + ao.SampleLevel(linear, uv + texel * float2(-1.0, 1.0), 0.0).r
                   + ao.SampleLevel(linear, uv + texel * float2(1.0, 1.0), 0.0).r);
}
