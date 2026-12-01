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

// Exponential height fog: thick in the valleys, thinning with altitude.
public float3 applyFog(SceneData scene, float3 color, float3 worldPos)
{
    float3 toPoint = worldPos - scene.cameraPos.xyz;
    float distance = length(toPoint);
    float3 direction = toPoint / distance;
    float falloff = max(scene.lighting.y, 1e-4);

    // Integral of density * exp(-falloff * height) along the view ray.
    float heightChange = direction.y * distance * falloff;
    float rayFactor = abs(heightChange) > 1e-3 ? (1.0 - exp(-heightChange)) / heightChange : 1.0;
    float depth = scene.fogDensity * exp(-falloff * scene.cameraPos.y) * distance * rayFactor;
    float fog = 1.0 - exp(-depth);
    return lerp(color, skyLuminance(scene, direction), fog);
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
// prefiltered environment times the BRDF's integral, F0 * A + B.
float3 skyReflection(SceneData scene, ShadingInput s)
{
    float3 r = reflect(-s.v, s.n);
    float3 prefiltered = gTextures[scene.environmentMap]
        .SampleLevel(gSamplers[scene.linearSampler], octahedralEncode(r), s.roughness * kEnvironmentMaxLod)
        .rgb;
    float2 scaleBias = gTextures[scene.brdfLut]
        .SampleLevel(gSamplers[scene.linearSampler], float2(saturate(dot(s.n, s.v)), s.roughness), 0.0)
        .rg;
    return prefiltered * (baseReflectance(s) * scaleBias.x + scaleBias.y) * scene.lighting.x;
}

// Sunlight, sky light and fog on a surface, in the given ShadingStyle.
public float3 shadeSurface(SceneData scene, Surface surface, int style)
{
    float3 n = normalize(surface.normal);
    float3 l = normalize(scene.sunDir.xyz);
    float3 worldPos = surface.worldPos;
    float shadow = sunShadow(scene, worldPos, n);

    if (scene.debugView == 1) // normals
        return n * 0.5 + 0.5;
    if (scene.debugView == 2) // distance from camera
        return (1.0 - exp(-length(worldPos - scene.cameraPos.xyz) * 0.02)).xxx;
    if (scene.debugView == 3) // shadows, tinted per cascade
    {
        float3 tints[4] = {float3(1, 0.6, 0.6), float3(0.6, 1, 0.6), float3(0.6, 0.6, 1), float3(1, 1, 0.6)};
        return tints[shadowCascade(scene, viewDepth(scene, worldPos))] * (0.2 + 0.8 * shadow);
    }
    if (scene.debugView == 5) // cloud shadows
        return cloudShadow(scene, worldPos).xxx;

    ShadingInput input;
    input.albedo = surface.albedo;
    input.n = n;
    input.l = l;
    input.v = normalize(scene.cameraPos.xyz - worldPos);
    input.roughness = surface.roughness;
    input.metallic = surface.metallic;

    float3 direct = sunLight(scene) * reflectedSun(style, input) * shadow;
    float3 sky = ambientLight(scene, n) * reflectedSky(style, input);
    if (style == 3 && (scene.skyLighting & kSkyReflectionsBit) != 0)
        sky += skyReflection(scene, input);
    return applyFog(scene, direct + sky, worldPos);
}
