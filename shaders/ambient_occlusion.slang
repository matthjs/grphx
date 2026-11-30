// Screen-space ambient occlusion from the depth buffer: for each pixel, test points in the
// hemisphere above the surface; points hidden behind nearby geometry darken it.
import common;

struct AoPush
{
    SceneData *scene;
    uint depthTexture;
    uint aoImage;
    float radius;   // metres
    float strength;
    uint width;  // of the AO image (half the screen)
    uint height;
};
[[vk::push_constant]] ConstantBuffer<AoPush> push;

static const uint kSamples = 12;

// Pixels here are full-resolution depth pixels.
int2 depthSize()
{
    uint width;
    uint height;
    gTextures[push.depthTexture].GetDimensions(width, height);
    return int2(width, height);
}

float loadDepth(int2 pixel)
{
    pixel = clamp(pixel, int2(0, 0), depthSize() - 1);
    return gTextures[push.depthTexture].Load(int3(pixel, 0)).r;
}

float3 worldPosition(SceneData scene, int2 pixel, float depth)
{
    float2 uv = (float2(pixel) + 0.5) / float2(depthSize());
    float4 world = mul(scene.invViewProj, float4(uv * 2.0 - 1.0, depth, 1.0));
    return world.xyz / world.w;
}

// Surface normal from neighbouring depths; the shorter difference avoids smearing over edges.
float3 surfaceNormal(SceneData scene, int2 pixel, float3 center)
{
    float3 right = worldPosition(scene, pixel + int2(1, 0), loadDepth(pixel + int2(1, 0))) - center;
    float3 left = center - worldPosition(scene, pixel - int2(1, 0), loadDepth(pixel - int2(1, 0)));
    float3 down = worldPosition(scene, pixel + int2(0, 1), loadDepth(pixel + int2(0, 1))) - center;
    float3 up = center - worldPosition(scene, pixel - int2(0, 1), loadDepth(pixel - int2(0, 1)));
    float3 dx = dot(right, right) < dot(left, left) ? right : left;
    float3 dy = dot(down, down) < dot(up, up) ? down : up;
    float3 normal = normalize(cross(dy, dx));
    return dot(normal, scene.cameraPos.xyz - center) < 0.0 ? -normal : normal;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    int2 pixel = int2(id.xy) * 2; // the full-resolution depth pixel this AO pixel covers
    float depth = loadDepth(pixel);
    float visibility = 1.0;

    if (depth > 0.0) // 0 = sky (reverse-Z)
    {
        float3 center = worldPosition(scene, pixel, depth);
        float3 n = surfaceNormal(scene, pixel, center);
        float3 tangent = normalize(cross(abs(n.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), n));
        float3 bitangent = cross(n, tangent);
        // Interleaved gradient noise rotates the sample pattern per pixel.
        float noise = frac(52.9829189 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715))));

        float occlusion = 0.0;
        for (uint idx = 0; idx < kSamples; ++idx)
        {
            // Cosine-weighted hemisphere direction, samples denser close to the surface.
            float u = (float(idx) + 0.5) / float(kSamples);
            float angle = 6.2831853 * frac(float(idx) * 0.618034 + noise);
            float r = sqrt(u);
            float3 direction = tangent * r * cos(angle) + bitangent * r * sin(angle) + n * sqrt(1.0 - u);
            float scale = lerp(0.1, 1.0, u * u);
            float3 samplePoint = center + direction * push.radius * scale;

            float4 clip = mul(scene.viewProj, float4(samplePoint, 1.0));
            if (clip.w <= 0.0)
                continue;
            float2 uv = clip.xy / clip.w * 0.5 + 0.5;
            if (any(uv < 0.0) || any(uv > 1.0))
                continue;
            int2 samplePixel = int2(uv * float2(depthSize()));
            float sceneDepth = loadDepth(samplePixel);
            if (sceneDepth <= clip.z / clip.w) // reverse-Z: the scene is behind the sample point
                continue;
            // Only nearby geometry counts: no dark halos around objects far in front.
            float3 occluder = worldPosition(scene, samplePixel, sceneDepth);
            occlusion += smoothstep(push.radius * 2.0, push.radius, length(occluder - center));
        }
        visibility = saturate(1.0 - occlusion / float(kSamples) * push.strength);
    }
    gStorageImages[push.aoImage][id.xy] = float4(visibility, 0.0, 0.0, 1.0);
}
