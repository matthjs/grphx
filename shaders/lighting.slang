// Surface lighting shared by all geometry.
module lighting;

import common;
import atmosphere;
import shading;
import shadows;
import environment_map;

static const float kEnvironmentMaxLod = 5.0; // Renderer::kEnvironmentMips - 1
static const int kSkyIrradianceBit = 1;      // SceneData::skyLighting
static const int kSkyReflectionsBit = 2;
static const int kSplitIndirectBit = 4;
static const int kEonDiffuseBit = 8;

// What the scene pass writes. Sky light goes to its own targets so a later pass can apply
// ambient occlusion to it alone: occlusion blocks light from the sky, not from the sun.
public struct SceneOutput
{
    public float4 color : SV_Target0;    // sunlight, fog and everything that isn't occluded
    public float4 diffuse : SV_Target1;  // rgb: diffuse sky light, a: n.v
    public float4 specular : SV_Target2; // rgb: sky reflection, a: roughness
};

// Light with no sky part (the sky itself, debug views, the mirror glass).
public SceneOutput unlitOutput(float3 color)
{
    SceneOutput output;
    output.color = float4(color, 1.0);
    output.diffuse = float4(0.0);
    output.specular = float4(0.0);
    return output;
}

// A surface's light, split into the parts that ambient occlusion treats differently.
public struct LitSurface
{
    public float3 direct;   // sunlight plus fog
    public float3 diffuse;  // sky light, already dimmed by fog
    public float3 specular; // sky reflection, already dimmed by fog
    public float nv;
    public float roughness;
};

public SceneOutput sceneOutput(SceneData scene, LitSurface lit)
{
    if ((scene.skyLighting & kSplitIndirectBit) == 0) // no occlusion pass follows (the mirror)
        return unlitOutput(lit.direct + lit.diffuse + lit.specular);
    SceneOutput output;
    output.color = float4(lit.direct, 1.0);
    output.diffuse = float4(lit.diffuse, lit.nv);
    output.specular = float4(lit.specular, lit.roughness);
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
};

// The sky mirrored in a surface, blurred by its roughness (split-sum approximation): the
// prefiltered environment times the BRDF's integral, F0 * A + B, plus the energy that multiple
// scattering adds back.
float3 skyReflection(SceneData scene, ShadingInput s, float2 scaleBias)
{
    float3 r = reflect(-s.v, s.n);
    float3 prefiltered = gTextures[scene.environmentMap]
        .SampleLevel(gSamplers[scene.linearSampler], octahedralEncode(r), s.roughness * kEnvironmentMaxLod)
        .rgb;
    float3 singleScattering = baseReflectance(s) * scaleBias.x + scaleBias.y;
    return prefiltered * singleScattering * s.energyCompensation * scene.lighting.x;
}

// Specular anti-aliasing (Tokuyoshi and Kaplanyan): where the normal changes within a pixel, the
// highlight would flicker; widen the lobe by the normal's screen-space variance instead.
float antiAliasedRoughness(float3 n, float roughness)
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

    ShadingInput input;
    input.albedo = surface.albedo;
    input.n = n;
    input.l = l;
    input.v = normalize(scene.cameraPos.xyz - worldPos);
    input.roughness = roughness;
    input.metallic = surface.metallic;
    input.eonDiffuse = (scene.skyLighting & kEonDiffuseBit) != 0;
    float nv = saturate(dot(n, input.v));
    float2 scaleBias = gTextures[scene.brdfLut]
        .SampleLevel(gSamplers[scene.linearSampler], float2(nv, roughness), 0.0)
        .rg;
    input.energyCompensation = multipleScattering(input, scaleBias);

    float fog = fogAmount(scene, worldPos);
    LitSurface lit;
    lit.direct = lerp(sunLight(scene) * reflectedSun(style, input) * shadow, fogColor(scene, worldPos), fog);
    lit.diffuse = ambientLight(scene, n) * reflectedSky(style, input) * (1.0 - fog);
    lit.specular = float3(0.0);
    if (style == 3 && (scene.skyLighting & kSkyReflectionsBit) != 0)
        lit.specular = skyReflection(scene, input, scaleBias) * (1.0 - fog);
    lit.nv = nv;
    lit.roughness = roughness;
    return sceneOutput(scene, lit);
}
