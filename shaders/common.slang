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
    public float4 sunColor;  // rgb: color * illuminance (lux) * pre-exposure, above the atmosphere
    public float4 groundColor; // light bounced up from the ground
    public float4 player;   // xyz: player position, w: grass interaction radius (0 = none)
    public float4 lighting; // x: sky light, y: fog height falloff, z: cloud coverage, w: cloud speed
    public float time;
    public float fogDensity;
    public int shadingStyle;
    public int debugView;

    public float4x4 shadowViewProj[5]; // the cascades, then the characters' own map
    public float4 cascadeSplits; // view depth where each cascade ends
    public float4 cascadeTexels; // world-space size of one shadow texel per cascade
    public float4 shadowParams;  // x: enabled, y: filter radius in texels, z: 1 / resolution
    public float4 characterShadow; // x: 1 = in use, y: texel size, z: filter radius (metres)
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
    public float retroFogStart; // Retro shading (retro.slang): linear fog, metres from the camera
    public float retroFogEnd;
    public float retroAmbient;  // Retro shading: global ambient light; mirrorUv starts on 16 bytes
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
    // Motion vectors for TAA (taa.slang). viewProj above includes the frame's sub-pixel jitter;
    // these don't, so that motion is only what really moved.
    public float4 pixelToNdc; // xy scale and zw offset remove jitter from fragment positions
    public float4x4 previousViewProj; // last frame's camera, without jitter
    public float4 previousCamera;     // xyz: last frame's camera position, w: last frame's time
    public float4 previousPlayer;     // last frame's `player`
    public float4 jitter; // xy: jitter in NDC, z: texture LOD bias, w: velocity needed
};

// SV_Position already gives the current pixel. Removing jitter here saves a matrix
// multiply and an interpolated clip position per vertex. Reflections discard motion.
public float2 motionVector(SceneData scene, float2 pixel, float3 previous)
{
    if (previous.z <= 0.0) // previous clip w: behind last frame's camera
        return float2(0.0);
    float2 current = pixel * scene.pixelToNdc.xy + scene.pixelToNdc.zw;
    return (current - previous.xy / previous.z) * 0.5;
}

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
    public float4 emission; // rgb: light the surface gives off (cd/m^2), a: unused
};

// The second stream of a textured static vertex (matches gfx::TexturedVertex).
public struct TexturedVertex
{
    public float4 texcoord; // xy: uv, z: material index, w: unused
    public float4 tangent;  // xyz: tangent along +u, w: bitangent sign
};

// A glTF metallic-roughness material (matches gfx::TexturedMaterial).
public static const uint kNoTexture = 0xffffffffu;
public static const uint kNoMaterial = 0xffffffffu;
public struct TexturedMaterial
{
    public uint4 textures;        // base colour, normal, metallic-roughness (g, b), occlusion (r)
    public uint4 emissiveTexture; // x: emissive
    public float4 baseColor;
    public float4 factors;        // roughness, metallic, normal scale, occlusion strength
    public float4 emission;       // rgb: emissive factor in cd/m^2
    public float4 alpha;          // x: alpha cutoff (masked meshes)
};

// A draw's object-to-world transform, this frame and the last (matches DrawTransforms in
// renderer.cpp).
public struct DrawTransforms
{
    public float4x4 model;
    public float4x4 previous;
    public float4 expression; // xy: current/previous blink, zw: current/previous relaxed expression
    public float4 tissueOffset; // xy: current left/right, zw: previous left/right (metres)
    public float4 mouth;        // x: current, y: previous open mouth; zw unused
    public float4 tissueSize;   // xy: current upper/lower soft tissue size, zw: previous
};

// Fullscreen triangle from the vertex index alone: covers the screen with 3 vertices and no buffers.
public float4 fullscreenTriangle(uint vertexId, out float2 uv)
{
    uv = float2((vertexId << 1) & 2, vertexId & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Two quantized octahedral coordinates fit in 10 bits. Binary16 stores 1024..2047 exactly,
// reserving alpha values below 1024 for pixels without a diffuse bounce normal.
public static const uint kBounceNormalBits = 5;
public static const uint kBounceNormalBase = 1u << (2u * kBounceNormalBits);
public static const uint kBounceNormalMask = (1u << kBounceNormalBits) - 1u;

// Matches ExposureState in renderer.cpp. Exposure maps cd/m² to the camera's image values.
public struct ExposureState
{
    public float ev100;
    public float exposure;
    public float valid;
    public float metered;
};

// Reverse-Z depth differences reject taps on a different surface.
public float aoTapWeight(float center, float tapDepth, int2 offset)
{
    float difference = abs(tapDepth - center) / max(tapDepth, center);
    float2 spatial = 1.0 - abs(float2(offset)) * 0.25;
    return spatial.x * spatial.y * (1.0 - smoothstep(0.01, 0.04, difference));
}

// Upsample the half-resolution AO with a depth-aware tent filter. Depth is reverse-Z, so
// relative depth differences also reject surfaces at a different relative view distance.
public float4 filteredAo(Texture2D ao, Texture2D depth, int2 pixel)
{
    float4 open = float4(0.0, 0.0, 0.0, 1.0);
    float center = depth.Load(int3(pixel, 0)).r;
    if (center <= 0.0)
        return open;

    uint width;
    uint height;
    ao.GetDimensions(width, height);
    int2 maxTap = int2(width, height) - 1;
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
            float tapDepth = depth.Load(int3(tap * 2, 0)).r;
            float weight = aoTapWeight(center, tapDepth, tap * 2 - pixel);
            sum += ao.Load(int3(tap, 0)) * weight;
            weights += weight;
        }
    }
    return weights > 0.0 ? sum / weights : open;
}
