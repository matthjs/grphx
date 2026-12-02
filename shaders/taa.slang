// Temporal anti-aliasing. Every frame renders with a different sub-pixel jitter (Halton 2, 3);
// this pass blends the new frame into the history of earlier ones, found along the motion
// vectors, so each pixel converges to the average over its whole area.
//   current:  the 3 x 3 neighbourhood, each sample weighted by its distance from the pixel's
//             centre (Blackman-Harris; Karis 2014), in tonemapped YCoCg (Karis; Salvi 2016)
//   motion:   taken from the nearest surface around the pixel, so edges move with the object in
//             front (velocity dilation)
//   history:  sampled with a 5-tap Catmull-Rom filter (Jimenez 2016): stays sharp under motion
//   rejected: where the history's depth shows another surface (disocclusion), and clipped
//             against the neighbourhood's colours: k-DOP variance clipping (Ikkala et al. 2024),
//             or with three axes the classic box (Salvi 2016)
// Survey of the whole family: Yang, Liu and Salvi, "A Survey of Temporal Antialiasing
// Techniques", 2020.
import common;

struct TaaPush
{
    SceneData *scene;
    uint color;   // bindless textures: this frame's light, depth and motion vectors
    uint depth;
    uint motion;
    uint history; // last frame's result: rgb light, a: device depth
    uint target;  // bindless storage image: this frame's result, laid out like the history
    uint sampler; // linear, clamped
    uint width;
    uint height;
    float2 jitter;      // this frame's jitter in pixels (y down)
    float historyScale; // pre-exposure now / when the history was made
    int flags;          // bit 0: the history is valid, bit 1: k-DOP (else box) clipping
};
[[vk::push_constant]] ConstantBuffer<TaaPush> push;

static const float kVarianceGamma = 1.0;   // clipping bounds: mean +- gamma standard deviations
static const float kDepthTolerance = 0.05; // relative: history on another surface beyond this
static const float kStillWeight = 0.08;    // share of the new frame where nothing moves...
static const float kMovingWeight = 0.2;    // ...and where it moves fast (resampling blurs)
static const float kFastMotion = 6.0;      // pixels per frame

// k-DOP axes: the general-purpose 22-DOP set of Ikkala et al. 2024 (supplementary material,
// CC0). The first three are the box's; the rest were optimised for the tightest fit around a
// sphere, so they suit any scene.
static const uint kBoxAxes = 3;
static const uint kKDopAxes = 11;
static const float3 kAxes[kKDopAxes] = {
    float3(1.0, 0.0, 0.0),
    float3(0.0, 1.0, 0.0),
    float3(0.0, 0.0, 1.0),
    float3(0.000000, 0.664104, -0.747640),
    float3(-0.656496, -0.656139, 0.372149),
    float3(-0.664251, 0.000000, -0.747509),
    float3(-0.664672, 0.000000, 0.747135),
    float3(0.000000, 0.664287, 0.747478),
    float3(0.657415, -0.657637, -0.367857),
    float3(-0.656571, -0.657954, -0.368796),
    float3(0.656800, -0.655635, 0.372501),
};

float3 rgbToYCoCg(float3 c)
{
    return float3(
        dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0.0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25)));
}

float3 yCoCgToRgb(float3 c)
{
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

float maxComponent(float3 c)
{
    return max(c.r, max(c.g, c.b));
}

// Reversible tonemap (Karis 2014): blending in this space weighs each sample by 1 / (1 + its
// brightness), so a single bright sample can't dominate a pixel and flicker.
float3 compress(float3 c)
{
    return c / (1.0 + maxComponent(c));
}

float3 uncompress(float3 c)
{
    return c / max(1.0 - maxComponent(c), 1e-4);
}

// Light as the scene wrote it, without NaNs or negatives that would spread through the history.
float3 sanitize(float3 c)
{
    return all(isfinite(c)) ? max(c, 0.0) : float3(0.0);
}

// Catmull-Rom filtering from 5 bilinear taps: the 4 x 4 kernel with its corners left out
// (Jimenez 2016). Sharper than bilinear, so repeated resampling doesn't blur the history.
float3 sampleCatmullRom(Texture2D image, SamplerState linear, float2 uv, float2 size)
{
    float2 position = uv * size;
    float2 center = floor(position - 0.5) + 0.5;
    float2 f = position - center;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 texel = 1.0 / size;
    float2 uv0 = (center - 1.0) * texel;
    float2 uv3 = (center + 2.0) * texel;
    float2 uv12 = (center + w2 / w12) * texel;
    float3 sum = image.SampleLevel(linear, float2(uv12.x, uv0.y), 0.0).rgb * (w12.x * w0.y)
        + image.SampleLevel(linear, float2(uv0.x, uv12.y), 0.0).rgb * (w0.x * w12.y)
        + image.SampleLevel(linear, uv12, 0.0).rgb * (w12.x * w12.y)
        + image.SampleLevel(linear, float2(uv3.x, uv12.y), 0.0).rgb * (w3.x * w12.y)
        + image.SampleLevel(linear, float2(uv12.x, uv3.y), 0.0).rgb * (w12.x * w3.y);
    float weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(sum / weight, 0.0); // the negative lobes can undershoot
}

// k-DOP variance clipping (Ikkala et al. 2024, supplementary material, CC0): moves the history
// along the line towards the current colour until it lies within mean +- gamma standard
// deviations of the neighbourhood on every axis. The bounds always include the current colour.
float3 clipHistory(float3 current, float3 history, float3 neighbours[9], uint axisCount)
{
    float3 direction = history - current;
    float near = -1e9;
    float far = 1e9;
    for (uint a = 0; a < axisCount; ++a)
    {
        float3 axis = kAxes[a];
        float2 moments = float2(0.0);
        for (uint n = 0; n < 9; ++n)
        {
            float t = dot(neighbours[n], axis);
            moments += float2(t, t * t);
        }
        moments /= 9.0;
        float sigma = sqrt(max(moments.y - moments.x * moments.x, 0.0));
        float position = dot(current, axis);
        float2 extent = float2(
            min(moments.x - kVarianceGamma * sigma, position),
            max(moments.x + kVarianceGamma * sigma, position));
        float inverse = 1.0 / dot(direction, axis);
        float t0 = (extent.x - position) * inverse;
        float t1 = (extent.y - position) * inverse;
        near = max(near, min(t0, t1));
        far = min(far, max(t0, t1));
    }
    if (near <= far && (near > 0.0 || far > 0.0))
        return current + clamp(near > 0.0 ? near : far, 0.0, 1.0) * direction;
    return current;
}

// Did last frame see a different surface here? The nearest point around this pixel, seen by last
// frame's camera, should have the depth the history stored near where it lands; any of the 2 x 2
// history texels around it may match (Lottes; FSR 2 does the same).
bool disoccluded(SceneData scene, int2 pixel, float depth, float2 historyUv, float2 size)
{
    float expected = 0.0; // the sky stays at depth 0
    if (depth > 0.0)
    {
        float2 ndc = (float2(pixel) + 0.5) / size * 2.0 - 1.0;
        float4 world = mul(scene.invViewProj, float4(ndc, depth, 1.0));
        float4 previous = mul(scene.previousViewProj, float4(world.xyz / world.w, 1.0));
        if (previous.w <= 0.0)
            return true;
        expected = previous.z / previous.w;
    }
    Texture2D history = gTextures[push.history];
    int2 origin = int2(floor(historyUv * size - 0.5));
    int2 maxPixel = int2(size) - 1;
    for (int y = 0; y <= 1; ++y)
    {
        for (int x = 0; x <= 1; ++x)
        {
            float stored = history.Load(int3(clamp(origin + int2(x, y), 0, maxPixel), 0)).a;
            if (abs(stored - expected) <= kDepthTolerance * expected)
                return false;
        }
    }
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    float2 size = float2(push.width, push.height);
    int2 pixel = int2(id.xy);
    int2 maxPixel = int2(push.width, push.height) - 1;
    Texture2D color = gTextures[push.color];
    Texture2D depthImage = gTextures[push.depth];

    // The neighbourhood, the current frame filtered at the pixel's centre, and the nearest depth.
    float3 neighbours[9];
    float3 filtered = float3(0.0);
    float weights = 0.0;
    float nearest = 0.0; // reverse-Z: larger is nearer, 0 is the sky
    int2 nearestPixel = pixel;
    float centerDepth = 0.0;
    uint idx = 0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 tap = clamp(pixel + int2(x, y), 0, maxPixel);
            float3 light = rgbToYCoCg(compress(sanitize(color.Load(int3(tap, 0)).rgb)));
            neighbours[idx++] = light;
            // The jitter moved the image by `jitter`: this sample shows the point at
            // (x, y) - jitter from the pixel's centre. Blackman-Harris, as a Gaussian fit.
            float2 offset = float2(x, y) - push.jitter;
            float weight = exp(-2.29 * dot(offset, offset));
            filtered += light * weight;
            weights += weight;
            float depth = depthImage.Load(int3(tap, 0)).r;
            if (x == 0 && y == 0)
                centerDepth = depth;
            if (depth > nearest)
            {
                nearest = depth;
                nearestPixel = tap;
            }
        }
    }
    filtered /= weights;

    float2 motion = gTextures[push.motion].Load(int3(nearestPixel, 0)).rg;
    float2 historyUv = (float2(pixel) + 0.5) / size - motion;
    float3 result = filtered;
    bool onScreen = all(historyUv > 0.0) && all(historyUv < 1.0);
    if ((push.flags & 1) != 0 && onScreen
        && !disoccluded(scene, nearestPixel, nearest, historyUv, size))
    {
        float3 history = sampleCatmullRom(
            gTextures[push.history], gSamplers[push.sampler], historyUv, size);
        history = rgbToYCoCg(compress(history * push.historyScale));
        history = (push.flags & 2) != 0 ? clipHistory(filtered, history, neighbours, kKDopAxes)
                                        : clipHistory(filtered, history, neighbours, kBoxAxes);
        float speed = length(motion * size);
        float weight = lerp(kStillWeight, kMovingWeight, saturate(speed / kFastMotion));
        result = lerp(history, filtered, weight);
    }
    gStorageImages[push.target][pixel] = float4(uncompress(yCoCgToRgb(result)), centerDepth);
}
