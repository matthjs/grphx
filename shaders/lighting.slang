// Surface lighting shared by all geometry.
module lighting;

import common;
import atmosphere;
import shading;
import shadows;
import environment_map;
import sampling;

static const float kPi = 3.14159265;
static const float kEnvironmentMaxLod = 5.0; // Renderer::kEnvironmentMips - 1
static const int kSkyIrradianceBit = 1;      // SceneData::skyLighting
static const int kSkyReflectionsBit = 2;
static const int kSplitIndirectBit = 4;
static const int kEonDiffuseBit = 8;
static const int kBounceNormalBit = 32;
public static const int kNoSunDiskBit = 16; // the water reflection: the water draws its own sun

// What the scene pass writes. Sky light goes to its own targets so a later pass can apply
// ambient occlusion to it alone: occlusion blocks light from the sky, not from the sun.
public struct SceneOutput
{
    public float4 color : SV_Target0; // rgb: sunlight and fog, a: packed bounce normal when used
    public float4 diffuse : SV_Target1;  // rgb: diffuse sky light, a: n.v
    public float4 specular : SV_Target2; // rgb: sky reflection, a: roughness
    public float4 reflectance : SV_Target3; // rgb: diffuse reflectance, for bounce light
    // xy: motion since last frame, in UV units (motionVector). zw: the smooth surface normal,
    // octahedral, for ambient occlusion (kNoNormal: none, it rebuilds one from depth).
    public float4 motion : SV_Target4;
};

// Only export targets the active lighting pass will read.
public struct DirectOutput
{
    public float4 color : SV_Target0;
    public float4 motion : SV_Target1;
};

public struct OccludedOutput
{
    public float4 color : SV_Target0;
    public float4 diffuse : SV_Target1;
    public float4 specular : SV_Target2;
    public float4 motion : SV_Target3;
};

public static const float kNoNormal = -1.0;

// The surface normal as SceneOutput.motion.zw stores it.
public float2 storedNormal(float3 normal)
{
    return octahedralEncode(normal);
}

// Light with no sky part (the sky itself, debug views, the mirror glass). Every scene shader
// sets the motion afterwards.
public SceneOutput unlitOutput(float3 color)
{
    SceneOutput output;
    output.color = float4(color, 1.0);
    output.diffuse = float4(0.0);
    output.specular = float4(0.0);
    output.reflectance = float4(0.0);
    output.motion = float4(0.0, 0.0, kNoNormal, kNoNormal);
    return output;
}

// A surface's light, split into the parts that ambient occlusion treats differently.
public struct LitSurface
{
    public float3 direct;   // sunlight plus fog
    public float3 diffuse;  // sky light, already dimmed by fog
    public float3 specular; // sky reflection, already dimmed by fog
    public float3 reflectance; // how much light arriving from all around it reflects diffusely
    public float nv;
    public float roughness;
};

public SceneOutput sceneOutput(SceneData scene, LitSurface lit, float3 normal)
{
    if ((scene.skyLighting & kSplitIndirectBit) == 0) // no occlusion pass follows (the mirror)
        return unlitOutput(lit.direct + lit.diffuse + lit.specular);
    SceneOutput output;
    output.color = float4(lit.direct, 1.0);
    if ((scene.skyLighting & kBounceNormalBit) != 0)
    {
        float2 oct = saturate(octahedralEncode(normal)) * float(kBounceNormalMask);
        uint2 coords = uint2(round(oct));
        output.color.a = float(kBounceNormalBase + (coords.x | (coords.y << kBounceNormalBits)));
    }
    output.diffuse = float4(lit.diffuse, lit.nv);
    output.specular = float4(lit.specular, lit.roughness);
    output.reflectance = float4(lit.reflectance, 1.0);
    output.motion = float4(0.0, 0.0, storedNormal(normal));
    return output;
}

// Irradiance from the sky and the ground for normal n, from 9 spherical-harmonic coefficients.
float3 skyIrradiance(SceneData scene, float3 n)
{
    float basis[9];
    shBasis(n, basis);
    float3 irradiance = float3(0.0);
    for (int c = 0; c < 9; ++c)
        irradiance += gTextures[scene.skyIrradiance].Load(int3(c, 0, 0)).rgb * basis[c];
    return max(irradiance, 0.0);
}

// Light from the sky dome: the sky's own color from above, bounce light from the ground below.
public float3 ambientLight(SceneData scene, float3 n)
{
    if ((scene.skyLighting & kSkyIrradianceBit) != 0)
        return skyIrradiance(scene, n) * scene.lighting.x;
    float3 sky = skyLuminance(scene, float3(0.0, 1.0, 0.0)) * 0.6
        + skyLuminance(scene, normalize(float3(1.0, 0.2, 0.0))) * 0.4;
    float3 bounce = scene.groundColor.rgb * sunLight(scene) * 0.15;
    return lerp(bounce, sky, n.y * 0.5 + 0.5) * scene.lighting.x;
}

// Exponential height fog: thick in the valleys, thinning with altitude. Returns how much of the
// view towards worldPos is fog (0..1).
public float fogAmount(SceneData scene, float3 worldPos)
{
    float3 toPoint = worldPos - scene.cameraPos.xyz;
    float distance = length(toPoint);
    float3 direction = toPoint / distance;
    float falloff = max(scene.lighting.y, 1e-4);

    // Integral of density * exp(-falloff * height) along the view ray.
    float heightChange = direction.y * distance * falloff;
    float rayFactor = abs(heightChange) > 1e-3 ? (1.0 - exp(-heightChange)) / heightChange : 1.0;
    float depth = scene.fogDensity * exp(-falloff * scene.cameraPos.y) * distance * rayFactor;
    return 1.0 - exp(-depth);
}

// The fog's own light: the sky's colour in the viewing direction.
public float3 fogColor(SceneData scene, float3 worldPos)
{
    return skyLuminance(scene, normalize(worldPos - scene.cameraPos.xyz));
}

// One point of an opaque surface, as the mesh shaders see it.
public struct Surface
{
    public float3 albedo;
    public float3 normal;
    public float3 worldPos;
    public float roughness; // PBR only, see shading.slang
    public float metallic;
    public float4 layers;   // PBR only: x clearcoat, y clearcoat roughness, z sheen, w sheen roughness
    public float3 emission; // light given off (cd/m^2), added to the reflected light
    public float occlusion; // baked ambient occlusion: 1 open, 0 closed; dims only ambient light
};

static const int kFurnaceView = 6; // DebugView::Furnace

// The prefiltered sky in direction r, blurred for the given roughness (one mip per roughness step).
public float3 prefilteredSky(SceneData scene, float3 r, float roughness)
{
    return gTextures[scene.environmentMap]
        .SampleLevel(gSamplers[scene.linearSampler], octahedralEncode(r), roughness * kEnvironmentMaxLod)
        .rgb;
}

// The BRDF table (environment.slang) for n.v and a roughness: x, y the specular scale and bias,
// z the sheen's directional albedo.
public float3 brdfTable(SceneData scene, float nv, float roughness)
{
    return gTextures[scene.brdfLut].SampleLevel(gSamplers[scene.linearSampler], float2(nv, roughness), 0.0).rgb;
}

// The sky mirrored in a surface, each layer blurred by its own roughness (split-sum approximation).
float3 skyReflection(SceneData scene, ShadingInput s)
{
    float3 r = reflect(-s.v, s.n);
    float3 base = prefilteredSky(scene, r, s.roughness);
    float3 sheen = any(s.sheenColor > 0.0) ? prefilteredSky(scene, r, s.sheenRoughness) : float3(0.0);
    float3 coat = s.clearcoat > 0.0 ? prefilteredSky(scene, r, s.clearcoatRoughness) : float3(0.0);
    return skySpecular(s, base, sheen, coat) * scene.lighting.x;
}

// White furnace test: the surface's total reflectance for light from every direction, integrated
// numerically through the same code as sunlight:
//   E(v) = integral f(l, v) n.l dl,   with reflectedSun = pi f n.l
// A white, energy-conserving surface gives exactly 1 and vanishes against the white sky; darker
// means it loses energy, brighter that it creates some. Multiple importance sampling (balance
// heuristic) over three strategies keeps it noise-free for narrow lobes too: uniform over the
// hemisphere (diffuse, sheen), the GGX lobe and the clearcoat lobe (visible normals, Heitz 2018).
float3 furnaceReflectance(ShadingInput input, int style)
{
    const uint kSamples = 64; // per strategy
    float3x3 frame = tangentFrame(input.n);
    float3 vLocal = float3(dot(input.v, frame[0]), dot(input.v, frame[1]), max(dot(input.v, input.n), 1e-4));
    float alphaBase = max(input.roughness * input.roughness, 2e-3);
    float alphaCoat = max(input.clearcoatRoughness * input.clearcoatRoughness, 2e-3);
    uint strategies = input.clearcoat > 0.0 ? 3 : 2;
    float3 total = float3(0.0);
    for (uint strategy = 0; strategy < strategies; ++strategy)
    {
        for (uint i = 0; i < kSamples; ++i)
        {
            float2 u = hammersley(i, kSamples);
            float3 lLocal;
            if (strategy == 0)
            {
                float sinTheta = sqrt(1.0 - u.y * u.y);
                lLocal = float3(sinTheta * cos(2.0 * kPi * u.x), sinTheta * sin(2.0 * kPi * u.x), u.y);
            }
            else
            {
                float3 h = sampleGgxVndf(u, vLocal, strategy == 1 ? alphaBase : alphaCoat);
                lLocal = reflect(-vLocal, h);
            }
            if (lLocal.z <= 0.0)
                continue;
            float3 h = normalize(lLocal + vLocal);
            float pdf = 1.0 / (2.0 * kPi) + ggxVndfPdf(alphaBase, h.z, vLocal.z);
            if (strategies == 3)
                pdf += ggxVndfPdf(alphaCoat, h.z, vLocal.z);
            input.l = toWorld(frame, lLocal);
            total += reflectedSun(style, input) / (kPi * pdf);
        }
    }
    return total / float(kSamples);
}

// Specular anti-aliasing (Tokuyoshi and Kaplanyan): where the normal changes within a pixel, the
// highlight would flicker; widen the lobe by the normal's screen-space variance instead.
public float antiAliasedRoughness(float3 n, float roughness)
{
    float3 du = ddx(n);
    float3 dv = ddy(n);
    float variance = 0.25 * (dot(du, du) + dot(dv, dv));
    float alpha2 = roughness * roughness * roughness * roughness;
    return sqrt(sqrt(saturate(alpha2 + min(2.0 * variance, 0.18))));
}

// Sunlight, sky light and fog on a surface, in the given ShadingStyle. Fragment shaders only.
public SceneOutput shadeSurface(SceneData scene, Surface surface, int style)
{
    float3 n = normalize(surface.normal);
    float3 l = normalize(scene.sunDir.xyz);
    float3 worldPos = surface.worldPos;
    float shadow = sunShadow(scene, worldPos, n);
    float roughness = antiAliasedRoughness(n, surface.roughness);

    if (scene.debugView == 1) // normals
        return unlitOutput(n * 0.5 + 0.5);
    if (scene.debugView == 2) // distance from camera
        return unlitOutput((1.0 - exp(-length(worldPos - scene.cameraPos.xyz) * 0.02)).xxx);
    if (scene.debugView == 3) // shadows, tinted per cascade
    {
        float3 tints[4] = {float3(1, 0.6, 0.6), float3(0.6, 1, 0.6), float3(0.6, 0.6, 1), float3(1, 1, 0.6)};
        return unlitOutput(tints[shadowCascade(scene, viewDepth(scene, worldPos))] * (0.2 + 0.8 * shadow));
    }
    if (scene.debugView == 5) // cloud shadows
        return unlitOutput(cloudShadow(scene, worldPos).xxx);

    bool furnace = scene.debugView == kFurnaceView; // white surfaces, see furnaceReflectance
    ShadingInput input;
    input.albedo = furnace ? float3(1.0) : surface.albedo;
    input.n = n;
    input.l = l;
    input.v = normalize(scene.cameraPos.xyz - worldPos);
    input.roughness = roughness;
    input.metallic = surface.metallic;
    input.eonDiffuse = (scene.skyLighting & kEonDiffuseBit) != 0;
    float nv = saturate(dot(n, input.v));
    float3 table = brdfTable(scene, nv, roughness);
    input.energyCompensation = multipleScattering(input, table.xy);
    input.specularAlbedo = (baseReflectance(input) * table.x + table.y) * input.energyCompensation;

    input.clearcoat = surface.layers.x;
    input.clearcoatRoughness = antiAliasedRoughness(n, surface.layers.y);
    input.clearcoatAlbedo = 0.0;
    if (input.clearcoat > 0.0)
    {
        float3 coatTable = brdfTable(scene, nv, input.clearcoatRoughness);
        input.clearcoatAlbedo = (0.04 * coatTable.x + coatTable.y) * input.clearcoat;
    }
    // Sheen takes the base colour, lightened: fibres scatter their own colour, but brighter.
    input.sheenColor = surface.layers.z * sqrt(input.albedo);
    input.sheenRoughness = max(surface.layers.w, 0.05);
    input.sheenAlbedo = 0.0;
    if (surface.layers.z > 0.0)
        input.sheenAlbedo = brdfTable(scene, nv, input.sheenRoughness).z;

    if (furnace)
        return unlitOutput(furnaceReflectance(input, style));

    float fog = fogAmount(scene, worldPos);
    LitSurface lit;
    lit.direct = lerp(sunLight(scene) * shadow * reflectedSun(style, input), fogColor(scene, worldPos), fog);
    lit.direct += surface.emission * (1.0 - fog); // not ambient light: occlusion leaves it alone
    lit.reflectance = reflectedSky(style, input) * (1.0 - fog);
    lit.diffuse = ambientLight(scene, n) * lit.reflectance * surface.occlusion;
    lit.specular = float3(0.0);
    if (style == 3 && (scene.skyLighting & kSkyReflectionsBit) != 0)
        lit.specular = skyReflection(scene, input) * (1.0 - fog) * surface.occlusion;
    lit.nv = nv;
    lit.roughness = roughness;
    return sceneOutput(scene, lit, n);
}
