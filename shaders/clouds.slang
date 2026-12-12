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
    float4 motion; // x: wind speed, y: scale (1: the full-size sky; less: a miniature of it)
    uint depth;    // overlayMain: bindless scene depth
};
[[vk::push_constant]] ConstantBuffer<CloudPush> push;

static const uint kNoiseSize = 64;

// Trilinear lookup in the 3D noise stored as texture array slices; tiles every unit.
float2 noise3D(float3 position)
{
    float3 tiled = frac(position);
    float slice = tiled.z * float(kNoiseSize) - 0.5;
    float first = floor(slice);
    uint a = uint(int(first) + int(kNoiseSize)) % kNoiseSize;
    Texture2DArray noise = gTextureArrays[push.noise];
    SamplerState sampler = gSamplers[push.sampler];
    float4 pair = noise.SampleLevel(sampler, float3(tiled.xy, float(a)), 0.0);
    return lerp(pair.rg, pair.ba, slice - first);
}

// 0 at `low`, 1 at `high`, clamped; `high` may be below `low` (a falling edge).
float remap(float value, float low, float high)
{
    float range = high - low;
    return saturate((value - low) / (abs(range) < 1e-4 ? 1e-4 : range));
}

// Every length of the cloud field is scaled by push.motion.y: a low, thin layer (a sea of clouds
// to climb through) is a miniature of the full-size sky, with the same shapes and look.
float cloudScale()
{
    return push.motion.y;
}

// Cloud density at a world position; `detail` adds the small-scale erosion.
float density(float3 position, float time, bool detail)
{
    float bottom = push.shape.y;
    float thickness = push.shape.z;
    float heightFraction = (position.y - bottom) / thickness;
    if (heightFraction <= 0.0 || heightFraction >= 1.0)
        return 0.0;

    float scale = cloudScale();
    float3 wind = float3(1.0, 0.0, 0.35) * time * push.motion.x * 12.0 * scale;
    float3 p = position + wind;

    // Cumulus profile: a flat base, rounded and narrowing towards the top.
    float profile = remap(heightFraction, 0.0, 0.1) * remap(heightFraction, 1.0, 0.45);
    float2 large = noise3D(p / (15000.0 * scale));
    float shape = remap(large.r * profile, 1.0 - push.shape.x, 1.0);
    if (shape <= 0.0 || !detail)
        return shape * push.shape.w;

    float erosion = noise3D(p / (2600.0 * scale)).g;
    shape = remap(shape, (1.0 - erosion) * 0.35, 1.0);
    return shape * push.shape.w;
}

float henyeyGreenstein(float cosTheta, float g)
{
    return (1.0 - g * g) / (4.0 * 3.14159265 * pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5));
}

// The forward and backward scattering lobes depend only on the ray and sun directions.
float phaseWeight(float cosine, float eccentricity)
{
    return lerp(henyeyGreenstein(cosine, 0.6 * eccentricity),
                henyeyGreenstein(cosine, -0.25 * eccentricity), 0.4) * 4.0 * 3.14159265;
}

// Marches the cloud layer along a ray from the camera, up to `maxDistance` (something solid):
// rgb = the clouds' light, a = how much of what lies behind shows through. From below, inside or
// above the layer. `jitter` (0..1) offsets the steps to hide banding.
float4 marchClouds(SceneData scene, float3 direction, uint steps, float jitter, float maxDistance)
{
    float4 result = float4(0.0, 0.0, 0.0, 1.0);
    float3 camera = scene.cameraPos.xyz;
    float bottom = push.shape.y;
    float top = bottom + push.shape.z;
    float scale = cloudScale();
    // Where the ray is inside the layer.
    float start = 0.0;
    float end = 8000.0 * scale;
    if (abs(direction.y) > 1e-4)
    {
        float toBottom = (bottom - camera.y) / direction.y;
        float toTop = (top - camera.y) / direction.y;
        start = max(0.0, min(toBottom, toTop));
        end = max(toBottom, toTop);
    }
    else if (camera.y < bottom || camera.y > top)
        return result;
    // From below, rays at the horizon would cross the whole layer far away: leave them to the haze.
    if (camera.y < bottom && direction.y < 0.01)
        return result;
    end = min(min(end, start + 8000.0 * scale), maxDistance);
    if (end <= start)
        return result;
    float fade = 1.0 - smoothstep(15000.0 * scale, 50000.0 * scale, start); // into the haze

    // Short paths through the miniature layer need fewer samples than grazing rays.
    if (scale < 1.0)
    {
        float layers = (end - start) / push.shape.z;
        steps = min(steps, max(4u, uint(ceil(16.0 * layers))));
    }
    float step = (end - start) / float(steps);
    float3 sunDirection = normalize(scene.sunDir.xyz);
    float3 sun = sunLight(scene);
    float3 skyAbove = skyLuminance(scene, float3(0.0, 1.0, 0.0));
    float cosTheta = dot(direction, sunDirection);
    float stylization = scene.atmosphere.x;

    // Anime palette: warm white where lit, a cool lavender-blue in shadow.
    float3 litColor = sun * 1.15;
    float3 shadowColor = skyAbove * 1.6 + sun * float3(0.30, 0.28, 0.42);

    float3 phase = float3(phaseWeight(cosTheta, 1.0),
                          phaseWeight(cosTheta, 0.5) * 0.5,
                          phaseWeight(cosTheta, 0.25) * 0.25);
    float3 silver = sun * pow(saturate(cosTheta), 12.0) * 0.6;
    float extinction = 0.012 / scale; // per metre at density 1
    float sunStep = 220.0 * scale; // light marched towards the sun in steps this long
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
            towardsSun += density(position + sunDirection * (float(lightStep) + 0.5) * sunStep, scene.time, false) * sunStep;
        float lightTransmittance = exp(-towardsSun * extinction);
        float powder = 1.0 - lightTransmittance * lightTransmittance;
        float heightFraction = saturate((position.y - bottom) / push.shape.z);

        // Multiple scattering (Wrenninge's octaves): light that bounced around inside the cloud
        // is absorbed less and scattered more evenly, which is what makes real clouds white.
        float2 indirect = exp(-towardsSun * extinction * float2(0.25, 0.0625));
        float scattered = dot(phase, float3(lightTransmittance, indirect));
        float3 physical = sun * scattered * lerp(0.6, 1.0, powder)
            + skyAbove * lerp(0.6, 1.4, heightFraction);
        float band = smoothstep(0.28, 0.42, lightTransmittance * lerp(0.7, 1.3, heightFraction));
        float3 anime = lerp(shadowColor, litColor, band) + silver;
        float3 color = lerp(physical, anime, stylization);

        float stepTransmittance = exp(-d * extinction * step);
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
    gStorageImages[push.target][id.xy] = marchClouds(scene, direction, push.steps, jitter, 1e30);
}

// The clouds in front of solid geometry, blended over the lit scene: a layer low enough to stand
// in hides the ground below it, and fogs what stands inside it. The sky's own clouds come from
// computeMain, so pixels without geometry are left alone.
[shader("compute")]
[numthreads(8, 8, 1)]
void overlayMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    float depth = gTextures[push.depth].Load(int3(id.xy, 0)).r;
    if (depth <= 0.0) // reverse-Z: the sky
        return;
    float2 uv = (float2(id.xy) + 0.5) / float2(push.width, push.height);
    float4 world = mul(scene.invViewProj, float4(uv * 2.0 - 1.0, depth, 1.0));
    float3 surface = world.xyz / world.w;
    float bottom = push.shape.y;
    float top = bottom + push.shape.z;
    float cameraY = scene.cameraPos.y;
    if (max(cameraY, surface.y) <= bottom || min(cameraY, surface.y) >= top)
        return;

    // Beyond the far side of the layer the sky pass already integrated the entire ray.
    float4 clouds;
    if (surface.y <= bottom || surface.y >= top)
    {
        SamplerState linear = gSamplers[scene.linearSampler];
        clouds = gTextures[scene.clouds].SampleLevel(linear, uv, 0.0);
    }
    else
    {
        float3 offset = surface - scene.cameraPos.xyz;
        float distance = length(offset);
        float jitter = frac(52.9829189 * frac(dot(float2(id.xy), float2(0.06711056, 0.00583715)))
                            + scene.time * 7.13);
        clouds = marchClouds(scene, offset / distance, push.steps, jitter, distance);
    }
    if (clouds.a > 0.999)
        return;
    float4 color = gStorageImages[push.target][id.xy];
    gStorageImages[push.target][id.xy] = float4(color.rgb * clouds.a + clouds.rgb, color.a);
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
    gStorageImages[push.target][id.xy] = marchClouds(push.scene[0], direction, 32, 0.5, 1e30);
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
        lit = exp(-depth * 0.012 / cloudScale() * 0.35); // softened: light scatters in around it
    }
    gStorageImages[push.target][id.xy] = float4(lit, lit, lit, 1.0);
}
