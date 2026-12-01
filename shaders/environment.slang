// Image-based lighting from the sky, rebuilt every frame so it follows the sun and the sliders.
//   captureMain:    the sky and clouds above and the sunlit ground below, into an octahedral map
//                   (mip 0)
//   prefilterMain:  each further mip blurred with the GGX lobe of one roughness (split sum, part 1)
//   irradianceMain: the diffuse sky light as 9 spherical-harmonic coefficients
//   brdfLutMain:    the GGX BRDF's scale and bias per (n.v, roughness) (split sum, part 2), and
//                   the sheen's directional albedo
// Lambert's 1/pi is folded into the light, as everywhere else (see shading.slang).
import common;
import atmosphere;
import environment_map;
import meadow;
import shading;
import sampling;

struct EnvironmentPush
{
    SceneData *scene;
    uint source;  // bindless texture
    uint target;  // bindless storage image
    uint sampler;
    uint size;    // of the target, in texels (square)
    float roughness;
};
[[vk::push_constant]] ConstantBuffer<EnvironmentPush> push;

static const float kPi = 3.14159265;

// Light coming from `direction`: the sky above the horizon, the meadow below it, lit by the sun
// and by the sky overhead. The meadow's albedo is its colour around the camera, darkened the way
// the terrain shader darkens the ground between the grass blades.
float3 environmentRadiance(SceneData scene, float3 direction)
{
    float3 sky = skyLuminance(scene, float3(direction.x, max(direction.y, 0.0), direction.z));
    float3 groundLight = sunLight(scene) * max(scene.sunDir.y, 0.0)
        + skyLuminance(scene, float3(0.0, 1.0, 0.0));
    float3 ground = meadowColor(scene.cameraPos.xz) * 0.7 * groundLight;
    return lerp(ground, sky, smoothstep(-0.04, 0.0, direction.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void captureMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.size || id.y >= push.size)
        return;
    float2 uv = (float2(id.xy) + 0.5) / float(push.size);
    float3 radiance = environmentRadiance(push.scene[0], octahedralDecode(uv));
    // The clouds in the same direction (clouds.slang, environmentMain): rgb their light, a the
    // share of the sky that shows through.
    float4 clouds = gTextures[push.source].SampleLevel(gSamplers[push.sampler], uv, 0.0);
    gStorageImages[push.target][id.xy] = float4(radiance * clouds.a + clouds.rgb, 1.0);
}

// A GGX-distributed half vector around `n`.
float3 sampleGgx(float2 xi, float alpha, float3 n)
{
    float phi = 2.0 * kPi * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / (1.0 + (alpha * alpha - 1.0) * xi.y));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    float3 up = abs(n.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, n));
    float3 bitangent = cross(n, tangent);
    return normalize(
        tangent * (cos(phi) * sinTheta) + bitangent * (sin(phi) * sinTheta) + n * cosTheta);
}

// Each texel averages the environment over the GGX lobe around its direction, assuming the
// viewer looks straight along the normal (n = v = r), as the split-sum approximation does. With
// v = n the bounded VNDF density is D(h) on the valid cap, so the classic n.l-weighted average
// (Karis) still applies, now without samples lost below the horizon.
[shader("compute")]
[numthreads(8, 8, 1)]
void prefilterMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.size || id.y >= push.size)
        return;
    float3 n = octahedralDecode((float2(id.xy) + 0.5) / float(push.size));
    float alpha = max(push.roughness * push.roughness, 1e-3);
    const uint kSamples = 128;
    float3 sum = float3(0.0);
    float weight = 0.0;
    float3 up = abs(n.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, n));
    float3 bitangent = cross(n, tangent);
    for (uint i = 0; i < kSamples; ++i)
    {
        float3 m = sampleBoundedVndf(hammersley(i, kSamples), float3(0.0, 0.0, 1.0), alpha);
        float3 h = tangent * m.x + bitangent * m.y + n * m.z;
        float3 l = reflect(-n, h);
        float nl = dot(n, l);
        if (nl <= 0.0)
            continue;
        float2 uv = octahedralEncode(l);
        sum += gTextures[push.source].SampleLevel(gSamplers[push.sampler], uv, 0.0).rgb * nl;
        weight += nl;
    }
    gStorageImages[push.target][id.xy] = float4(sum / max(weight, 1e-4), 1.0);
}

static const uint kIrradianceThreads = 64;
static const uint kIrradianceRows = 32;    // samples in cos(theta), equal solid angle each
static const uint kIrradianceColumns = 64; // samples in phi
groupshared float3 gPartialSh[kIrradianceThreads * 9];

// E(n) = 1/pi * integral of L(w) max(n.w, 0) dw, as SH: project L, then convolve with the
// clamped cosine, whose band factors A_l are pi, 2pi/3 and pi/4 (divided by pi here).
[shader("compute")]
[numthreads(64, 1, 1)]
void irradianceMain(uint3 id : SV_DispatchThreadID)
{
    float3 sh[9];
    for (uint c = 0; c < 9; ++c)
        sh[c] = float3(0.0);
    const uint kSamples = kIrradianceRows * kIrradianceColumns;
    for (uint s = id.x; s < kSamples; s += kIrradianceThreads)
    {
        float cosTheta = 1.0 - 2.0 * (float(s / kIrradianceColumns) + 0.5) / kIrradianceRows;
        float phi = 2.0 * kPi * (float(s % kIrradianceColumns) + 0.5) / kIrradianceColumns;
        float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
        float3 d = float3(sinTheta * cos(phi), cosTheta, sinTheta * sin(phi));
        float3 radiance =
            gTextures[push.source].SampleLevel(gSamplers[push.sampler], octahedralEncode(d), 0.0).rgb;
        float basis[9];
        shBasis(d, basis);
        for (uint c = 0; c < 9; ++c)
            sh[c] += radiance * basis[c];
    }
    for (uint c = 0; c < 9; ++c)
        gPartialSh[id.x * 9 + c] = sh[c];
    GroupMemoryBarrierWithGroupSync();

    if (id.x >= 9)
        return;
    float3 total = float3(0.0);
    for (uint t = 0; t < kIrradianceThreads; ++t)
        total += gPartialSh[t * 9 + id.x];
    float bandFactor = id.x == 0 ? 1.0 : (id.x < 4 ? 2.0 / 3.0 : 0.25);
    float solidAngle = 4.0 * kPi / float(kSamples);
    gStorageImages[push.target][uint2(id.x, 0)] = float4(total * solidAngle * bandFactor, 1.0);
}

// Split sum, part 2: integral of the specular BRDF times n.l over the hemisphere with a white
// environment, written as F0 * A + B. x: n.v, y: roughness.
[shader("compute")]
[numthreads(8, 8, 1)]
void brdfLutMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.size || id.y >= push.size)
        return;
    float nv = (float(id.x) + 0.5) / float(push.size);
    float roughness = (float(id.y) + 0.5) / float(push.size);
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float3 n = float3(0.0, 0.0, 1.0);
    float3 v = float3(sqrt(1.0 - nv * nv), 0.0, nv);
    const uint kSamples = 256;
    float a = 0.0;
    float b = 0.0;
    for (uint i = 0; i < kSamples; ++i)
    {
        float3 h = sampleGgx(hammersley(i, kSamples), alpha, n);
        float3 l = reflect(-v, h);
        float nl = saturate(l.z);
        float nh = saturate(h.z);
        float vh = saturate(dot(v, h));
        if (nl <= 0.0)
            continue;
        // Height-correlated Smith, as in the direct light; V = G / (4 n.l n.v), and dividing by
        // the pdf of the sampled l leaves G v.h / (n.h n.v) = 4 V n.l v.h / n.h.
        float smithV = 0.5
            / (nl * sqrt(nv * nv * (1.0 - alpha2) + alpha2) + nv * sqrt(nl * nl * (1.0 - alpha2) + alpha2));
        float visibility = 4.0 * smithV * nl * vh / nh;
        float fresnel = pow(1.0 - vh, 5.0);
        a += (1.0 - fresnel) * visibility;
        b += fresnel * visibility;
    }

    // Sheen: directional albedo of the Charlie lobe, integrated over the hemisphere with uniform
    // samples (pdf 1 / 2pi). The shaders dim the layers below by it.
    float sheenAlpha = roughness * roughness;
    float sheen = 0.0;
    for (uint i = 0; i < kSamples; ++i)
    {
        float2 xi = hammersley(i, kSamples);
        float cosTheta = xi.y;
        float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
        float phi = 2.0 * kPi * xi.x;
        float3 l = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
        float3 h = normalize(l + v);
        sheen += sheenDistribution(sheenAlpha, h.z) * sheenVisibility(nv, cosTheta) * cosTheta;
    }
    sheen *= 2.0 * kPi / float(kSamples);
    gStorageImages[push.target][id.xy] = float4(a / kSamples, b / kSamples, sheen, 1.0);
}
