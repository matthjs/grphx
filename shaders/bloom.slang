// Bloom: bright light bleeds softly into its surroundings. The scene is filtered down a chain of
// ever smaller mips, then added back up, so mip 0 holds blur at every scale at once.
import common;

struct BloomPush
{
    uint source;  // bindless texture
    uint target;  // bindless storage image
    uint sampler;
    uint mode;    // 0: first downsample (from the scene), 1: downsample, 2: upsample and add
    uint width;   // of the target
    uint height;
};
[[vk::push_constant]] ConstantBuffer<BloomPush> push;

float3 tap(float2 uv, float2 texel, float2 offset)
{
    return gTextures[push.source].SampleLevel(gSamplers[push.sampler], uv + offset * texel, 0.0).rgb;
}

// 13-tap downsample (Jimenez, "Next generation post processing in Call of Duty"): smooth, and
// doesn't flicker when small bright details move.
[shader("compute")]
[numthreads(8, 8, 1)]
void downsampleMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    float2 uv = (float2(id.xy) + 0.5) / float2(push.width, push.height);
    float sourceWidth;
    float sourceHeight;
    gTextures[push.source].GetDimensions(sourceWidth, sourceHeight);
    float2 texel = 1.0 / float2(sourceWidth, sourceHeight);

    float3 center = tap(uv, texel, float2(0, 0)) * 0.125;
    float3 inner = (tap(uv, texel, float2(-1, -1)) + tap(uv, texel, float2(1, -1))
                    + tap(uv, texel, float2(-1, 1)) + tap(uv, texel, float2(1, 1))) * 0.125;
    float3 corners = (tap(uv, texel, float2(-2, -2)) + tap(uv, texel, float2(2, -2))
                      + tap(uv, texel, float2(-2, 2)) + tap(uv, texel, float2(2, 2))) * 0.03125;
    float3 edges = (tap(uv, texel, float2(0, -2)) + tap(uv, texel, float2(-2, 0))
                    + tap(uv, texel, float2(2, 0)) + tap(uv, texel, float2(0, 2))) * 0.0625;
    float3 color = center + inner + corners + edges;

    // From the scene: tame single very bright pixels (the sun disk) so they don't sparkle.
    if (push.mode == 0)
        color /= 1.0 + max(0.0, dot(color, float3(0.2126, 0.7152, 0.0722)) - 8.0) * 0.1;
    gStorageImages[push.target][id.xy] = float4(color, 1.0);
}

// 3x3 tent filter from the smaller mip, added onto this one.
[shader("compute")]
[numthreads(8, 8, 1)]
void upsampleMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    float2 uv = (float2(id.xy) + 0.5) / float2(push.width, push.height);
    float sourceWidth;
    float sourceHeight;
    gTextures[push.source].GetDimensions(sourceWidth, sourceHeight);
    float2 texel = 1.0 / float2(sourceWidth, sourceHeight);

    float3 blur = tap(uv, texel, float2(0, 0)) * 4.0;
    blur += (tap(uv, texel, float2(-1, 0)) + tap(uv, texel, float2(1, 0))
             + tap(uv, texel, float2(0, -1)) + tap(uv, texel, float2(0, 1))) * 2.0;
    blur += tap(uv, texel, float2(-1, -1)) + tap(uv, texel, float2(1, -1))
        + tap(uv, texel, float2(-1, 1)) + tap(uv, texel, float2(1, 1));
    blur /= 16.0;

    float3 current = gStorageImages[push.target][id.xy].rgb;
    gStorageImages[push.target][id.xy] = float4(current + blur, 1.0);
}
