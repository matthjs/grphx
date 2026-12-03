// Screen-space ambient occlusion from the depth buffer, at half resolution. Two methods:
// - ssaoMain: classic SSAO. Test points in the hemisphere above the surface; points hidden
//   behind nearby geometry darken it.
// - bitmaskMain: visibility bitmask (Therrien, Levesque and Gilet 2023). Like GTAO it walks
//   slices through the screen and finds the angles the depth buffer blocks, but it gives every
//   surface a thickness and marks blocked angles in a 32-bit mask instead of keeping one horizon,
//   so thin objects no longer shadow everything behind them. The light of each newly blocked
//   sector is gathered too: one bounce of light between nearby surfaces.
// Output: rgb: light bounced in (pre-exposed radiance), a: visibility of the sky.
import common;
import environment_map;

struct AoPush
{
    SceneData *scene;
    uint depthTexture;
    uint aoImage;
    float radius;   // metres
    float strength;
    uint width;  // of the AO image (half the screen)
    uint height;
    uint hdrTexture;     // bitmask only: the scene's direct light so far
    uint diffuseTexture; // and its diffuse sky light (SceneOutput in lighting.slang)
    float thickness;     // metres
    int bounce;          // gather bounce light
    uint normalTexture;  // zw: the surface's smooth normal (SceneOutput.motion in lighting.slang)
};
[[vk::push_constant]] ConstantBuffer<AoPush> push;

static const uint kSamples = 12;
static const float kPi = 3.14159265;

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
    return worldAt(scene, float2(pixel) + 0.5, depth);
}

// The world position under any point of the screen, in pixels.
float3 worldAt(SceneData scene, float2 pixel, float depth)
{
    float2 uv = pixel / float2(depthSize());
    float4 world = mul(scene.invViewProj, float4(uv * 2.0 - 1.0, depth, 1.0));
    return world.xyz / world.w;
}

// A sky pixel has no finite position in the reverse-Z projection.
float3 depthOffset(SceneData scene, int2 pixel, float3 center)
{
    if (any(pixel < 0) || any(pixel >= depthSize()))
        return float3(0.0);
    float depth = loadDepth(pixel);
    return depth > 0.0 ? worldPosition(scene, pixel, depth) - center : float3(0.0);
}

float3 shorterOffset(float3 forward, float3 backward)
{
    float f = dot(forward, forward);
    float b = dot(backward, backward);
    return b == 0.0 || (f > 0.0 && f < b) ? forward : backward;
}

// Prefer the shorter valid difference to avoid using a neighbour across a depth edge.
float3 surfaceNormal(SceneData scene, int2 pixel, float3 center)
{
    float3 dx = shorterOffset(depthOffset(scene, pixel + int2(1, 0), center),
                            -depthOffset(scene, pixel - int2(1, 0), center));
    float3 dy = shorterOffset(depthOffset(scene, pixel + int2(0, 1), center),
                            -depthOffset(scene, pixel - int2(0, 1), center));
    float3 normal = cross(dy, dx);
    float3 toCamera = scene.cameraPos.xyz - center;
    if (dot(normal, normal) == 0.0)
        return normalize(toCamera);
    return normalize(dot(normal, toCamera) < 0.0 ? -normal : normal);
}

// The surface's interpolated normal, as the scene pass shaded it. A normal rebuilt from depth is
// flat across each triangle, so on a low-poly mesh the occlusion would change in hard steps from
// one triangle to the next; that one stays as a fallback (grass, surfaces without a normal).
float3 sceneNormal(SceneData scene, int2 pixel, float3 center)
{
    float2 stored = gTextures[push.normalTexture].Load(int3(pixel, 0)).zw;
    if (stored.x < 0.0)
        return surfaceNormal(scene, pixel, center);
    float3 normal = octahedralDecode(stored);
    return dot(normal, scene.cameraPos.xyz - center) < 0.0 ? -normal : normal;
}

// Interleaved gradient noise (Jimenez 2014): a per-pixel offset that blurs away evenly.
float pixelNoise(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void ssaoMain(uint3 id : SV_DispatchThreadID)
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
        float3 n = sceneNormal(scene, pixel, center);
        float3 tangent = normalize(cross(abs(n.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), n));
        float3 bitangent = cross(n, tangent);
        // Interleaved gradient noise rotates the sample pattern per pixel.
        float noise = pixelNoise(float2(pixel));

        float occlusion = 0.0;
        for (uint idx = 0; idx < kSamples; ++idx)
        {
            // Cosine-weighted hemisphere direction, samples denser close to the surface.
            float u = (float(idx) + 0.5) / float(kSamples);
            float angle = 6.2831853 * frac(float(idx) * 0.618034 + noise);
            float r = sqrt(u);
            float3 direction =
                r * (tangent * cos(angle) + bitangent * sin(angle)) + n * sqrt(1.0 - u);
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
    gStorageImages[push.aoImage][id.xy] = float4(0.0, 0.0, 0.0, visibility);
}

static const uint kSlices = 3;
static const uint kSteps = 8;     // per side of a slice
static const uint kSectors = 32;  // bits in the mask

// The sectors between two angles, each given as a position 0..1 across the hemisphere.
uint sectorBits(float from, float to)
{
    uint first = uint(round(from * float(kSectors)));
    uint end = uint(round(to * float(kSectors)));
    if (end <= first)
        return 0u;
    return (0xffffffffu >> (kSectors - (end - first))) << first;
}

// The front/back vectors are on one side of the view axis. The projected normal faces the
// viewer, so a negative dot product puts the sample above the upper end of the hemisphere.
// Inside it, the 2D cross product of the unit vectors gives the same sine as angle subtraction.
float hemispherePosition(float2 direction, float2 normal)
{
    if (dot(direction, normal) <= 0.0)
        return 1.0;
    float sine = (normal.x * direction.y - normal.y * direction.x)
        * rsqrt(dot(direction, direction));
    return saturate(0.5 + 0.5 * sine);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void bitmaskMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    int2 pixel = int2(id.xy) * 2; // the full-resolution depth pixel this AO pixel covers
    Texture2D depthImage = gTextures[push.depthTexture];
    float depth = depthImage.Load(int3(pixel, 0)).r;
    if (depth <= 0.0) // the sky
    {
        gStorageImages[push.aoImage][id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    float2 size = float2(depthSize());
    float2 ndcPerPixel = 2.0 / size;
    float2 origin = float2(pixel) + 0.5;

    // With infinite reverse-Z, the inverse projection at depth zero gives a direction at
    // infinity. Its xyz divided by the homogeneous w at the sample depth gives a position
    // relative to the camera. The ray only varies linearly across screen pixels.
    float3 rayX = mul(scene.invViewProj, float4(ndcPerPixel.x, 0.0, 0.0, 0.0)).xyz;
    float3 rayY = mul(scene.invViewProj, float4(0.0, ndcPerPixel.y, 0.0, 0.0)).xyz;
    float3 centerRay = mul(scene.invViewProj, float4(origin * ndcPerPixel - 1.0, 0.0, 1.0)).xyz;
    float inverseNear = mul(scene.invViewProj, float4(0.0, 0.0, 1.0, 0.0)).w;
    float viewDepth = rcp(depth * inverseNear);
    float3 center = centerRay * viewDepth;
    float3 v = normalize(-center);

    // Project the search radius from the receiver toward a direction perpendicular to the view.
    float3 side = normalize(cross(v, abs(v.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0)));
    float4 clipSide = mul(scene.viewProj, float4(side * push.radius, 0.0));
    float2 ndc = origin * ndcPerPixel - 1.0;
    float2 screenRadius = (clipSide.xy - ndc * clipSide.w) / (viewDepth + clipSide.w);
    float radiusPixels = min(length(screenRadius * (0.5 * size)), 256.0);
    float radiusSquared = push.radius * push.radius;
    if (radiusPixels < 2.0)
    {
        gStorageImages[push.aoImage][id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float noise = pixelNoise(float2(pixel));
    float stepNoise = pixelNoise(float2(pixel) + float2(17.0, 29.0));
    float3 n = sceneNormal(scene, pixel, scene.cameraPos.xyz + center);
    float visibility = 0.0;
    float3 bounce = float3(0.0);
    float totalWeight = 0.0;
    for (uint slice = 0; slice < kSlices; ++slice)
    {
        float phi = (float(slice) + noise) * kPi / float(kSlices);
        float2 direction = float2(cos(phi), sin(phi));
        // The slice is the plane through the camera, this point and the screen direction. t is
        // its axis across the view, at right angles to v.
        float3 along = rayX * direction.x + rayY * direction.y;
        float3 t = normalize(along - v * dot(along, v));
        float2 projected = float2(max(dot(n, v), 0.0), dot(n, t));
        float weight = length(projected);
        if (weight < 1e-4)
            continue;
        float2 normal = projected / weight;

        uint mask = 0;
        float blocked = 0.0;
        float3 sliceLight = float3(0.0);
        for (uint stepIndex = 0; stepIndex < kSteps * 2; ++stepIndex)
        {
            float sign = stepIndex < kSteps ? 1.0 : -1.0;
            float s = (float(stepIndex % kSteps) + stepNoise) / float(kSteps);
            // Denser near the centre, where occluders matter most; at least one pixel out.
            float2 samplePos = origin + direction * sign * (1.0 + s * s * (radiusPixels - 1.0));
            if (any(samplePos < 0.0) || any(samplePos >= size))
                continue;
            int2 samplePixel = int2(samplePos);
            float sampleDepth = depthImage.Load(int3(samplePixel, 0)).r;
            if (sampleDepth <= 0.0)
                continue; // sky: nothing blocks this way
            float sampleViewDepth = rcp(sampleDepth * inverseNear);
            float2 offset = float2(samplePixel - pixel);
            float3 sampleRay = centerRay + rayX * offset.x + rayY * offset.y;
            float3 samplePosition = sampleRay * sampleViewDepth;
            float3 delta = samplePosition - center;
            float distanceSquared = dot(delta, delta);
            if (distanceSquared < 1e-6 || distanceSquared >= radiusSquared)
                continue;

            float across = dot(delta, t) * sign;
            if (across <= 0.0)
                continue;
            float alongView = dot(delta, v);
            float2 sideNormal = float2(normal.x, normal.y * sign);
            float front = hemispherePosition(float2(alongView, across), sideNormal);
            float back = hemispherePosition(float2(alongView - push.thickness, across), sideNormal);
            uint bits = sign > 0.0 ? sectorBits(front, back) : sectorBits(1.0 - back, 1.0 - front);
            uint fresh = bits & ~mask;
            if (fresh == 0)
                continue;
            mask |= bits;

            float falloff = 1.0 - smoothstep(0.25, 1.0, distanceSquared / radiusSquared);
            float covered = float(countbits(fresh)) * falloff;
            blocked += covered;
            if (push.bounce != 0)
            {
                float4 source = gTextures[push.hdrTexture].Load(int3(samplePixel, 0));
                // Sky, mirror glass and diagnostic colors have no diffuse surface normal.
                if (source.a < float(kBounceNormalBase))
                    continue;
                uint packed = uint(source.a) - kBounceNormalBase;
                float2 oct = float2(packed & kBounceNormalMask, packed >> kBounceNormalBits);
                float3 sourceNormal = octahedralDecode(oct / float(kBounceNormalMask));
                if (dot(sourceNormal, samplePosition) > 0.0)
                    sourceNormal = -sourceNormal;
                float facing = saturate(dot(sourceNormal, -delta * rsqrt(distanceSquared)));
                if (facing <= 0.0)
                    continue;
                float3 light = source.rgb
                    + gTextures[push.diffuseTexture].Load(int3(samplePixel, 0)).rgb;
                sliceLight += light * (covered * facing);
            }
        }
        visibility += weight * (1.0 - blocked / float(kSectors));
        bounce += weight * sliceLight / float(kSectors);
        totalWeight += weight;
    }
    visibility = totalWeight > 0.0 ? visibility / totalWeight : 1.0;
    bounce = totalWeight > 0.0 ? bounce / totalWeight : float3(0.0);
    visibility = saturate(1.0 - (1.0 - visibility) * push.strength);
    gStorageImages[push.aoImage][id.xy] = float4(bounce, visibility);
}
