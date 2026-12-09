// Volumetric cumulus clouds, raymarched at half resolution. The density comes from a tileable 3D
// noise (cloud_noise.cpp); the lighting blends a physical model (light marched towards the sun,
// Beer's law, forward scattering) with an anime model (a soft two-tone ramp: bright white tops,
// lavender-blue shadows) by the stylization amount.
import common;
import atmosphere;
import environment_map;

struct CloudPush
{
    SceneData *scene;
    uint target;   // bindless storage image: rgb = cloud light, a = sky visibility
    uint noise;    // bindless texture array: the 3D noise, one layer per slice
    uint sampler;  // repeating, linear
    uint width;
    uint height;
    uint steps;    // raymarch steps; shape then starts at 32 bytes
    float4 shape;  // x: coverage, y: base altitude (m), z: thickness (m), w: density
    float4 motion; // x: wind speed
};
[[vk::push_constant]] ConstantBuffer<CloudPush> push;

static const uint kNoiseSize = 64;

// Trilinear lookup in the 3D noise stored as texture array slices; tiles every unit.
float4 noise3D(float3 position)
{
    float3 tiled = frac(position);
    float slice = tiled.z * float(kNoiseSize) - 0.5;
    float first = floor(slice);
    uint a = uint(int(first) + int(kNoiseSize)) % kNoiseSize;
    uint b = (a + 1) % kNoiseSize;
    Texture2DArray noise = gTextureArrays[push.noise];
    SamplerState sampler = gSamplers[push.sampler];
    float4 lower = noise.SampleLevel(sampler, float3(tiled.xy, float(a)), 0.0);
    float4 upper = noise.SampleLevel(sampler, float3(tiled.xy, float(b)), 0.0);
    return lerp(lower, upper, slice - first);
}

// 0 at `low`, 1 at `high`, clamped; `high` may be below `low` (a falling edge).
float remap(float value, float low, float high)
{
    float range = high - low;
    return saturate((value - low) / (abs(range) < 1e-4 ? 1e-4 : range));
}

// Cloud density at a world position; `detail` adds the small-scale erosion.
float density(float3 position, float time, bool detail)
{
    float bottom = push.shape.y;
    float thickness = push.shape.z;
    float heightFraction = (position.y - bottom) / thickness;
    if (heightFraction <= 0.0 || heightFraction >= 1.0)
        return 0.0;

    float3 wind = float3(1.0, 0.0, 0.35) * time * push.motion.x * 12.0;
    float3 p = position + wind;

    // Cumulus profile: a flat base, rounded and narrowing towards the top.
    float profile = remap(heightFraction, 0.0, 0.1) * remap(heightFraction, 1.0, 0.45);
    float4 large = noise3D(p / 15000.0);
    float shape = remap(large.r * profile, 1.0 - push.shape.x, 1.0);
    if (shape <= 0.0 || !detail)
        return shape * push.shape.w;

    float erosion = noise3D(p / 2600.0).g;
    shape = remap(shape, (1.0 - erosion) * 0.35, 1.0);
    return shape * push.shape.w;
}

float henyeyGreenstein(float cosTheta, float g)
{
    return (1.0 - g * g) / (4.0 * 3.14159265 * pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5));
}

// Marches the cloud layer along a ray from the camera: rgb = the clouds' light, a = how much of
// what lies behind shows through. `jitter` (0..1) offsets the steps to hide banding.
float4 marchClouds(SceneData scene, float3 direction, uint steps, float jitter)
{
    float4 result = float4(0.0, 0.0, 0.0, 1.0);
    float3 camera = scene.cameraPos.xyz;
    float bottom = push.shape.y;
    float top = bottom + push.shape.z;
    if (direction.y < 0.01 || camera.y > top)
        return result;
    float start = max(0.0, (bottom - camera.y) / direction.y);
    float end = min((top - camera.y) / direction.y, start + 8000.0);
    float fade = 1.0 - smoothstep(15000.0, 50000.0, start); // dissolve into the haze far away

    float step = (end - start) / float(steps);
    float3 sunDirection = normalize(scene.sunDir.xyz);
    float3 sun = sunLight(scene);
    float3 skyAbove = skyLuminance(scene, float3(0.0, 1.0, 0.0));
    float cosTheta = dot(direction, sunDirection);
    float stylization = scene.atmosphere.x;

    // Anime palette: warm white where lit, a cool lavender-blue in shadow.
    float3 litColor = sun * 1.15;
    float3 shadowColor = skyAbove * 1.6 + sun * float3(0.30, 0.28, 0.42);

    const float kExtinction = 0.012; // per metre at density 1
    float transmittance = 1.0;
    float3 light = 0.0;
    for (uint idx = 0; idx < steps && transmittance > 0.01; ++idx)
    {
        float3 position = camera + direction * (start + (float(idx) + jitter) * step);
        float d = density(position, scene.time, true);
        if (d <= 0.001)
            continue;
        // Anime: crisper silhouettes.
        d = lerp(d, smoothstep(0.0, 0.15, d) * push.shape.w, stylization * 0.7);

        // Light reaching this point: march a few steps towards the sun.
        float towardsSun = 0.0;
        for (uint lightStep = 0; lightStep < 4; ++lightStep)
            towardsSun += density(position + sunDirection * (float(lightStep) + 0.5) * 220.0, scene.time, false) * 220.0;
        float lightTransmittance = exp(-towardsSun * kExtinction);
        float powder = 1.0 - exp(-towardsSun * kExtinction * 2.0);
        float heightFraction = saturate((position.y - bottom) / push.shape.z);

        // Multiple scattering (Wrenninge's octaves): light that bounced around inside the cloud
        // is absorbed less and scattered more evenly, which is what makes real clouds white.
        float scattered = 0.0;
        float absorption = 1.0;
        float contribution = 1.0;
        float eccentricity = 1.0;
        for (uint octave = 0; octave < 3; ++octave)
        {
            // Forward scattering makes edges facing the sun glow ("silver lining").
            float phase = lerp(
                henyeyGreenstein(cosTheta, 0.6 * eccentricity),
                henyeyGreenstein(cosTheta, -0.25 * eccentricity),
                0.4) * 4.0 * 3.14159265;
            scattered += contribution * phase * exp(-towardsSun * kExtinction * absorption);
            absorption *= 0.25;
            contribution *= 0.5;
            eccentricity *= 0.5;
        }
        float3 physical = sun * scattered * lerp(0.6, 1.0, powder)
            + skyAbove * lerp(0.6, 1.4, heightFraction);
        float band = smoothstep(0.28, 0.42, lightTransmittance * lerp(0.7, 1.3, heightFraction));
        float3 anime = lerp(shadowColor, litColor, band) + sun * pow(saturate(cosTheta), 12.0) * 0.6;
        float3 color = lerp(physical, anime, stylization);

        float stepTransmittance = exp(-d * kExtinction * step);
        light += transmittance * color * (1.0 - stepTransmittance);
        transmittance *= stepTransmittance;
    }

    return float4(light * fade, lerp(1.0, transmittance, fade));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    float2 uv = (float2(id.xy) + 0.5) / float2(push.width, push.height);
    float4 world = mul(scene.invViewProj, float4(uv * 2.0 - 1.0, 0.5, 1.0));
    float3 direction = normalize((world.xyz / world.w - scene.cameraPos.xyz) * sign(world.w));
    float jitter = frac(52.9829189 * frac(dot(float2(id.xy), float2(0.06711056, 0.00583715))));
    gStorageImages[push.target][id.xy] = marchClouds(scene, direction, push.steps, jitter);
}

// The clouds in every direction, as an octahedral map for the environment lighting
// (environment.slang); coarser steps than on screen, as it only feeds blurry lighting.
[shader("compute")]
[numthreads(8, 8, 1)]
void environmentMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    float3 direction = octahedralDecode((float2(id.xy) + 0.5) / float2(push.width, push.height));
    gStorageImages[push.target][id.xy] = marchClouds(push.scene[0], direction, 32, 0.5);
}

// Top-down cloud shadow map: from the ground under each texel, march towards the sun through the
// cloud layer and store how much sunlight gets through.
[shader("compute")]
[numthreads(8, 8, 1)]
void shadowMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    float2 uv = (float2(id.xy) + 0.5) / float2(push.width, push.height);
    float2 ground = scene.cloudShadow.xy + (uv - 0.5) * scene.cloudShadow.z;

    float3 sunDirection = normalize(scene.sunDir.xyz);
    float lit = 1.0;
    if (sunDirection.y > 0.02)
    {
        float bottom = push.shape.y;
        float top = bottom + push.shape.z;
        float enter = bottom / sunDirection.y;
        float exit = top / sunDirection.y;
        const uint kSteps = 8;
        float step = (exit - enter) / float(kSteps);
        float depth = 0.0;
        for (uint idx = 0; idx < kSteps; ++idx)
        {
            float3 position = float3(ground.x, 0.0, ground.y) + sunDirection * (enter + (float(idx) + 0.5) * step);
            depth += density(position, scene.time, false) * step;
        }
        lit = exp(-depth * 0.012 * 0.35); // softened: light also scatters in from around the cloud
    }
    gStorageImages[push.target][id.xy] = float4(lit, lit, lit, 1.0);
}
