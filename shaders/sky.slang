// Sky: a fullscreen triangle that computes the view ray per pixel.
import common;

struct SkyPush
{
    SceneData* scene;
};
[[vk::push_constant]] ConstantBuffer<SkyPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float2 ndc : TEXCOORD0;
};

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    float2 uv;
    VSOut output;
    output.position = fullscreenTriangle(vertexId, uv);
    output.ndc = output.position.xy;
    return output;
}

// --- Clouds: fair-weather cumulus on a plane high above, from layered value noise ---

// Integer hash of a grid cell: no visible patterns, unlike sine/fract tricks.
float hash(float2 cell)
{
    int2 c = int2(cell);
    uint h = uint(c.x) * 1597334677u ^ uint(c.y) * 3812015801u;
    h = (h ^ (h >> 16)) * 0x45d9f3bu;
    h = (h ^ (h >> 16)) * 0x45d9f3bu;
    h ^= h >> 16;
    return float(h) / 4294967295.0;
}

float valueNoise(float2 p)
{
    float2 cell = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(cell);
    float b = hash(cell + float2(1.0, 0.0));
    float c = hash(cell + float2(0.0, 1.0));
    float d = hash(cell + float2(1.0, 1.0));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float fbm(float2 p)
{
    float sum = 0.0;
    float amplitude = 0.5;
    for (uint octave = 0; octave < 5; ++octave)
    {
        sum += amplitude * valueNoise(p);
        p = p * 2.03 + 17.1;
        amplitude *= 0.5;
    }
    return sum;
}

float cloudDensity(float2 p, float coverage)
{
    float threshold = lerp(0.75, 0.25, coverage);
    float shape = saturate((fbm(p) - threshold) * 4.0);
    return shape * saturate(fbm(p * 3.7 + 5.3) * 1.6); // eroded, cauliflower edges
}

// rgb: cloud color, a: opacity.
float4 clouds(SceneData scene, float3 direction)
{
    if (direction.y < 0.01)
        return 0.0;
    // Project onto the cloud plane; the offset drifts with the wind.
    float2 p = direction.xz / direction.y * 0.9 + scene.time * 0.004 * scene.lighting.w * float2(1.0, 0.3);
    float coverage = scene.lighting.z;
    float density = cloudDensity(p, coverage);
    if (density <= 0.0)
        return 0.0;

    // Lit from the sun's side: compare with the density a step towards the sun.
    float2 towardsSun = normalize(scene.sunDir.xz + 1e-4) * 0.06;
    float shade = saturate(0.6 + (density - cloudDensity(p + towardsSun, coverage)) * 1.5);
    float3 shadowSide = lerp(scene.skyHorizon.rgb, scene.skyZenith.rgb, 0.3) * 1.6;
    float3 litSide = scene.sunColor.rgb * 0.55 + 0.25;
    float3 color = lerp(shadowSide, litSide, shade);

    float opacity = saturate(density * 1.8) * smoothstep(0.02, 0.18, direction.y);
    return float4(color, opacity);
}

[shader("fragment")]
float4 fragmentMain(VSOut input) : SV_Target
{
    SceneData scene = push.scene[0];
    // Un-project the pixel to a world-space point, then build a ray from the camera.
    float4 world = mul(scene.invViewProj, float4(input.ndc, 0.5, 1.0));
    float3 direction = normalize(world.xyz / world.w - scene.cameraPos.xyz);
    float3 color = skyColor(scene, direction);
    float4 cloud = clouds(scene, direction);
    return float4(lerp(color, cloud.rgb, cloud.a), 1.0);
}
