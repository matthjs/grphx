// Exposure, as a camera meters it: a luminance histogram of the HDR scene, averaged between two
// percentiles (ignoring the darkest half and the brightest highlights), turned into an EV100 and
// eased towards over time. Lighting is pre-exposed: the scene shaders multiply every light by
// a recent exposure, so the HDR image stays in half-float range even with a 128 000 lux sun.
import common;

struct ExposurePush
{
    ExposureState *state;
    uint hdrTexture;     // bindless textures
    uint depthTexture;
    uint width;          // of the HDR texture (the depth may be smaller: upscaling)
    uint height;
    float preExposure;   // what the scene's lights were multiplied by this frame
    float deltaTime;     // seconds
    float compensation;  // EV, positive brightens
    float minEv;
    float maxEv;
    float speed;         // per second
    float manualEv;
    int automatic;
};
[[vk::push_constant]] ConstantBuffer<ExposurePush> push;

static const uint kBins = 256;
static const float kMinLog = -6.0; // log2 of the luminance (cd/m^2) of the first and last bins
static const float kMaxLog = 22.0;
static const uint2 kGrid = uint2(128, 72); // pixels metered; spread evenly over the screen
static const float kLowPercentile = 0.5;
static const float kHighPercentile = 0.95;
static const uint kSurfaceWeight = 16; // a surface sample counts as much as this many of the sky

groupshared uint histogram[kBins];

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 thread : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    histogram[index] = 0;
    GroupMemoryBarrierWithGroupSync();

    Texture2D depth = gTextures[push.depthTexture];
    uint depthWidth;
    uint depthHeight;
    depth.GetDimensions(depthWidth, depthHeight);
    for (uint y = thread.y; y < kGrid.y; y += 16)
    {
        for (uint x = thread.x; x < kGrid.x; x += 16)
        {
            float2 uv = (float2(x, y) + 0.5) / float2(kGrid);
            int2 pixel = int2(uv * float2(push.width, push.height));
            float3 color = gTextures[push.hdrTexture].Load(int3(pixel, 0)).rgb;
            int2 depthPixel = int2(uv * float2(depthWidth, depthHeight));
            bool sky = depth.Load(int3(depthPixel, 0)).r <= 0.0; // reverse-Z
            float luminance = dot(color, float3(0.2126, 0.7152, 0.0722)) / push.preExposure;
            float position = saturate((log2(max(luminance, 1e-6)) - kMinLog) / (kMaxLog - kMinLog));
            // Centre-weighted: what the player looks at counts four times as much as the edges.
            // Weight the subject more heavily so a bright sky leaves foreground detail visible.
            float2 centered = (uv - 0.5) * 2.0;
            float centerWeight = 1.0 + 3.0 * saturate(1.0 - dot(centered, centered));
            uint weight = uint(round(centerWeight));
            weight *= sky ? 1 : kSurfaceWeight;
            InterlockedAdd(histogram[min(uint(position * float(kBins)), kBins - 1)], weight);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (index != 0)
        return;

    uint total = 0;
    for (uint bin = 0; bin < kBins; ++bin)
        total += histogram[bin];
    // Average log luminance of the samples between the two percentiles.
    float low = float(total) * kLowPercentile;
    float high = float(total) * kHighPercentile;
    float below = 0.0;
    float sum = 0.0;
    float count = 0.0;
    for (uint bin = 0; bin < kBins; ++bin)
    {
        float inBin = float(histogram[bin]);
        float used = max(min(below + inBin, high) - max(below, low), 0.0);
        float logLuminance = kMinLog + (float(bin) + 0.5) / float(kBins) * (kMaxLog - kMinLog);
        sum += used * logLuminance;
        count += used;
        below += inBin;
    }
    float averageLog = count > 0.0 ? sum / count : 0.0;
    // Reflected-light meter: EV100 = log2(L * S / K) with ISO S = 100 and K = 12.5.
    float metered = averageLog + log2(100.0 / 12.5);

    ExposureState state = push.state[0];
    float target = push.manualEv;
    if (push.automatic != 0)
        target = clamp(metered, min(push.minEv, push.maxEv), max(push.minEv, push.maxEv));
    target -= push.compensation;
    float ev = target;
    if (push.automatic != 0 && state.valid > 0.5 && isfinite(state.ev100))
    {
        // Eyes adapt to brightness faster than to darkness.
        float speed = target > state.ev100 ? push.speed * 2.0 : push.speed;
        ev = lerp(state.ev100, target, 1.0 - exp(-push.deltaTime * speed));
    }
    state.ev100 = ev;
    state.exposure = 1.0 / (1.2 * exp2(ev));
    state.valid = push.automatic != 0 ? 1.0 : 0.0;
    state.metered = metered;
    push.state[0] = state;
}
