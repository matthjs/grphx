// Waves on the water, simulated every frame (see src/gfx/wave_simulation.hpp).
//
// Wind waves (Tessendorf 2001, "Simulating Ocean Water"): the surface is a sum of sine waves whose
// random amplitudes follow a measured spectrum of wind-driven seas. Each frame the waves advance
// in the frequency domain, where every wave just turns its phase, and an inverse FFT turns them
// into heights. Three cascades (tiles of 57, 16 and 4.7 m) cover wavelengths from metres down to
// centimetres; tiles of unrelated sizes overlap without visible repetition.
//   initialMain:  random amplitudes h0(k) from the JONSWAP spectrum (when the wind changes)
//   spectrumMain: the waves at this time, plus their slopes and sideways motion
//   fftMain:      one pass of the 2D inverse FFT (rows, then columns), in shared memory
//   assembleMain: unpacks the results into the textures water.slang samples, with foam
//
// Ripples: a wave equation on a height field that follows the player, for the wake it leaves.
//   rippleMain:   one time step
import common;

// Something in the water: an upright capsule (a sphere when height = 2 radius). Must match
// WaveSimulation::GpuBody.
struct Body
{
    float4 base;   // xyz: lowest point, w: radius
    float4 motion; // xyz: velocity (m/s), w: height from the lowest to the highest point
};

struct WavePush
{
    uint source;    // bindless texture array to read
    uint target;    // first of consecutive bindless storage images, one per layer
    uint size;      // texels per side
    uint aux;       // fftMain: 0 = rows, 1 = columns; assembleMain: last frame's moments (for
                    // their foam); rippleMain: the layer holding the current state
    float4 wind;    // x: speed (m/s), y: direction (radians), z: fetch (m), w: time (s)
    float4 tiles;   // xyz: tile size of each cascade (m), w: frame time (s)
    float4 shape;   // x: choppiness, y: foam amount, z: foam fade per second
    float4 ripples; // rippleMain: x: wave speed term (c dt / dx)^2, y: damping, z: dip (m) per m/s
    float4 shift;   // rippleMain: xy: shift of the current state, zw: of the previous (texels)
    Body *bodies;   // rippleMain: what disturbs the water
    uint bodyCount;
    float level;    // rippleMain: of the still water
    float4 area;    // rippleMain: xy: corner (x, z), z: size (m)
};
[[vk::push_constant]] ConstantBuffer<WavePush> push;

static const float kPi = 3.14159265;
static const float kGravity = 9.81;
static const uint kSize = 256;            // WaveSimulation::kSize
static const uint kCascades = 3;
static const float kRepeatPeriod = 200.0; // seconds: the waves loop seamlessly after this
static const float kPeriodsPerTile = 6.0; // a cascade's longest waves fit this often in its tile

uint hash(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Two independent standard normal random numbers (Box-Muller).
float2 gaussian(uint seed)
{
    float u1 = (float(hash(seed)) + 1.0) / 4294967296.0;
    float u2 = float(hash(seed ^ 0x9e3779b9u)) / 4294967296.0;
    float radius = sqrt(-2.0 * log(u1));
    return radius * float2(cos(2.0 * kPi * u2), sin(2.0 * kPi * u2));
}

float2 complexMul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// a + i b, for complex a and b: two fields whose transforms are real share one complex FFT.
float2 pack(float2 a, float2 b)
{
    return float2(a.x - b.y, a.y + b.x);
}

// Wave vector (radians per metre) of a texel; the spectrum is centred in the texture.
float2 waveVector(uint2 texel, uint cascade)
{
    return (float2(int2(texel)) - float(kSize / 2)) * (2.0 * kPi / push.tiles[cascade]);
}

// JONSWAP: the energy of fetch-limited wind seas per angular frequency (Hasselmann et al. 1973).
// A peak just below the frequency the wind drives most, sharpened by the factor gamma.
float jonswap(float omega, float peak, float windSpeed, float fetch)
{
    float alpha = 0.076 * pow(windSpeed * windSpeed / (fetch * kGravity), 0.22);
    float sigma = omega <= peak ? 0.07 : 0.09;
    float r = exp(-(omega - peak) * (omega - peak) / (2.0 * sigma * sigma * peak * peak));
    return alpha * kGravity * kGravity / pow(omega, 5.0) * exp(-1.25 * pow(peak / omega, 4.0))
        * pow(3.3, r);
}

// Donelan-Banner spreading: how the energy spreads around the wind direction. Waves near the
// peak frequency follow the wind closely; shorter and longer ones spread wider.
float directionalSpread(float theta, float omega, float peak)
{
    float ratio = omega / peak;
    float beta;
    if (ratio < 0.95)
        beta = 2.61 * pow(ratio, 1.3);
    else if (ratio < 1.6)
        beta = 2.28 * pow(ratio, -1.3);
    else
        beta = pow(10.0, -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio)));
    float sech = 1.0 / cosh(beta * theta);
    return beta / (2.0 * tanh(beta * kPi)) * sech * sech;
}

// The random complex amplitude of the wave at one texel, h0(k).
float2 initialAmplitude(uint2 texel, uint cascade)
{
    float2 k = waveVector(texel, cascade);
    float kLength = length(k);
    // Each cascade keeps its own band of wavelengths; shorter ones belong to the next tile.
    float low = cascade == 0 ? 1e-4 : 2.0 * kPi * kPeriodsPerTile / push.tiles[cascade];
    float high = cascade + 1 == kCascades
        ? 1e9
        : 2.0 * kPi * kPeriodsPerTile / push.tiles[cascade + 1];
    if (kLength < low || kLength >= high)
        return float2(0.0);

    float windSpeed = max(push.wind.x, 0.1);
    float fetch = max(push.wind.z, 1.0);
    float omega = sqrt(kGravity * kLength); // deep water: the lake is deeper than these waves
    float peak = 22.0 * pow(kGravity * kGravity / (windSpeed * fetch), 1.0 / 3.0);
    float theta = atan2(k.y, k.x) - push.wind.y;
    theta = atan2(sin(theta), cos(theta)); // to [-pi, pi]
    // From energy per (omega, theta) to energy per wave vector: d omega / d k = g / (2 omega).
    float spectrum = jonswap(omega, peak, windSpeed, fetch) * directionalSpread(theta, omega, peak)
        * kGravity / (2.0 * omega * kLength);
    spectrum *= exp(-kLength * kLength * 4e-4); // capillary waves, a few cm long, die out fast
    float dk = 2.0 * kPi / push.tiles[cascade];
    uint seed = (texel.y * kSize + texel.x) * kCascades + cascade;
    return gaussian(seed * 2654435761u + 12345u) * sqrt(spectrum * dk * dk * 0.5);
}

// rg: h0(k), ba: the complex conjugate of h0(-k); together they keep the heights real.
[shader("compute")]
[numthreads(8, 8, 1)]
void initialMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kSize || id.y >= kSize)
        return;
    uint cascade = id.z;
    float2 amplitude = initialAmplitude(id.xy, cascade);
    float2 opposite = initialAmplitude((kSize - id.xy) % kSize, cascade);
    gStorageImages[push.target + cascade][id.xy] = float4(amplitude, opposite.x, -opposite.y);
}

// The waves at this time, h(k, t) = h0(k) e^(i omega t) + conj(h0(-k)) e^(-i omega t), and seven
// fields derived from it in the frequency domain (each a multiplication by i k or k k / |k|):
// sideways displacement Dx, Dz, height slopes hx, hz and the displacement's derivatives Dxx, Dzz,
// Dxz, which say where the surface folds over (foam). Packed two real fields per complex number.
[shader("compute")]
[numthreads(8, 8, 1)]
void spectrumMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kSize || id.y >= kSize)
        return;
    uint cascade = id.z;
    float4 initial = gTextureArrays[push.source].Load(int4(id.xy, cascade, 0));
    float2 k = waveVector(id.xy, cascade);
    float kLength = length(k);
    // Whole multiples of the base frequency, so the motion repeats exactly after kRepeatPeriod and
    // the phase stays precise however long the game runs.
    float baseFrequency = 2.0 * kPi / kRepeatPeriod;
    float omega = floor(sqrt(kGravity * kLength) / baseFrequency) * baseFrequency;
    float phase = omega * push.wind.w;
    float2 turn = float2(cos(phase), sin(phase));
    float2 h = complexMul(initial.xy, turn) + complexMul(initial.zw, float2(turn.x, -turn.y));

    float2 ih = float2(-h.y, h.x);
    float2 direction = kLength > 1e-6 ? k / kLength : float2(0.0);
    float inverse = kLength > 1e-6 ? 1.0 / kLength : 0.0;
    float2 dx = -direction.x * ih;
    float2 dz = -direction.y * ih;
    float2 hx = k.x * ih;
    float2 hz = k.y * ih;
    float2 dxx = k.x * k.x * inverse * h;
    float2 dzz = k.y * k.y * inverse * h;
    float2 dxz = k.x * k.y * inverse * h;
    gStorageImages[push.target + 2 * cascade][id.xy] = float4(pack(dx, h), pack(dz, dxz));
    gStorageImages[push.target + 2 * cascade + 1][id.xy] = float4(pack(hx, hz), pack(dxx, dzz));
}

groupshared float4 gFirst[2][kSize];  // layer 2 cascade: two complex fields per texel
groupshared float4 gSecond[2][kSize]; // layer 2 cascade + 1

// A radix-2 butterfly of the Stockham FFT on both shared arrays: reads `from`, writes the other.
void butterfly(uint from, uint thread, uint span)
{
    uint k = thread & (span - 1);
    float angle = kPi * float(k) / float(span); // positive: the inverse transform
    float2 w = float2(cos(angle), sin(angle));
    uint out = (thread << 1) - k;
    uint to = 1 - from;

    float4 a = gFirst[from][thread];
    float4 b = gFirst[from][thread + kSize / 2];
    b = float4(complexMul(b.xy, w), complexMul(b.zw, w));
    gFirst[to][out] = a + b;
    gFirst[to][out + span] = a - b;

    a = gSecond[from][thread];
    b = gSecond[from][thread + kSize / 2];
    b = float4(complexMul(b.xy, w), complexMul(b.zw, w));
    gSecond[to][out] = a + b;
    gSecond[to][out + span] = a - b;
}

// One workgroup transforms one row (or column) of one cascade: 8 butterfly stages in shared
// memory (Stockham's formulation needs no bit reversal). Rows then columns make the 2D transform.
[shader("compute")]
[numthreads(128, 1, 1)]
void fftMain(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint line = group.x;
    uint cascade = group.y;
    uint thread = local.x;
    Texture2DArray source = gTextureArrays[push.source];
    for (uint element = thread; element < kSize; element += kSize / 2)
    {
        int2 texel = push.aux == 0 ? int2(element, line) : int2(line, element);
        gFirst[0][element] = source.Load(int4(texel, 2 * cascade, 0));
        gSecond[0][element] = source.Load(int4(texel, 2 * cascade + 1, 0));
    }
    GroupMemoryBarrierWithGroupSync();

    uint current = 0;
    for (uint span = 1; span < kSize; span <<= 1)
    {
        butterfly(current, thread, span);
        current = 1 - current;
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint element = thread; element < kSize; element += kSize / 2)
    {
        uint2 texel = push.aux == 0 ? uint2(element, line) : uint2(line, element);
        gStorageImages[push.target + 2 * cascade][texel] = gFirst[current][element];
        gStorageImages[push.target + 2 * cascade + 1][texel] = gSecond[current][element];
    }
}

// The transformed fields into three textures per cascade (consecutive storage images: the
// displacement layers, then the derivatives, then the moments):
//   displacement: xyz: sideways and vertical motion of the surface (m)
//   derivatives:  xy: height slopes, zw: Dxx, Dzz (the slopes' stretch by the sideways motion)
//   moments:      xyz: the squared slopes, whose mipmaps give the slopes' variance (LEAN
//                 mapping), w: foam (here, so the water shader reads one texture less)
[shader("compute")]
[numthreads(8, 8, 1)]
void assembleMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kSize || id.y >= kSize)
        return;
    uint cascade = id.z;
    // The spectrum was centred in the texture: undo the shift by (-1)^(x + y).
    float sign = ((id.x + id.y) & 1) != 0 ? -1.0 : 1.0;
    Texture2DArray spectrum = gTextureArrays[push.source];
    float4 first = spectrum.Load(int4(id.xy, 2 * cascade, 0)) * sign;       // Dx, h, Dz, Dxz
    float4 second = spectrum.Load(int4(id.xy, 2 * cascade + 1, 0)) * sign;  // hx, hz, Dxx, Dzz

    // Where the sideways motion squeezes the surface together (the Jacobian of the displaced grid
    // drops towards 0) the crest is about to break: foam. It lingers and fades like real foam.
    float choppiness = push.shape.x;
    float dxx = choppiness * second.z;
    float dzz = choppiness * second.w;
    float dxz = choppiness * first.w;
    float jacobian = (1.0 + dxx) * (1.0 + dzz) - dxz * dxz;
    float previous = gTextureArrays[push.aux].Load(int4(id.xy, cascade, 0)).w;
    float fresh = saturate((0.55 - jacobian) * 2.0) * push.shape.y;
    float foam = max(previous * exp(-push.shape.z * push.tiles.w), fresh);

    gStorageImages[push.target + cascade][id.xy] =
        float4(choppiness * first.x, first.y, choppiness * first.z, 0.0);
    gStorageImages[push.target + kCascades + cascade][id.xy] = float4(second.xy, dxx, dzz);
    gStorageImages[push.target + 2 * kCascades + cascade][id.xy] =
        float4(second.x * second.x, second.y * second.y, second.x * second.y, foam);
}

// Height of the ripple field at a texel of one layer; 0 outside the area.
float rippleHeight(uint layer, int2 texel)
{
    if (any(texel < 0) || any(texel >= int(push.size)))
        return 0.0;
    return gTextureArrays[push.source].Load(int4(texel, layer, 0)).r;
}

// One step of the wave equation, h'' = c^2 (h_xx + h_zz), as a leapfrog update from the last two
// states. The area moves with the player in whole texels; the shifts realign the old states.
[shader("compute")]
[numthreads(8, 8, 1)]
void rippleMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.size || id.y >= push.size)
        return;
    uint currentLayer = push.aux;
    uint previousLayer = (push.aux + 2) % 3;
    uint nextLayer = (push.aux + 1) % 3;
    int2 current = int2(id.xy) + int2(push.shift.xy);
    int2 previous = int2(id.xy) + int2(push.shift.zw);

    float h = rippleHeight(currentLayer, current);
    float neighbours = rippleHeight(currentLayer, current + int2(1, 0))
        + rippleHeight(currentLayer, current - int2(1, 0))
        + rippleHeight(currentLayer, current + int2(0, 1))
        + rippleHeight(currentLayer, current - int2(0, 1));
    float next = (2.0 * h - rippleHeight(previousLayer, previous)
                  + push.ripples.x * (neighbours - 4.0 * h)) * push.ripples.y;

    // Bodies cutting the surface hold it down over their cross-section, deeper the faster they
    // move (a bow wave); as a dip travels, the water it leaves behind springs back as ripples.
    float texelSize = push.area.z / float(push.size);
    float2 world = push.area.xy + (float2(id.xy) + 0.5) * texelSize;
    for (uint index = 0; index < push.bodyCount; ++index)
    {
        Body body = push.bodies[index];
        float radius = body.base.w;
        // Distance from the surface to the capsule's axis, then the width of the cut.
        float lowest = body.base.y + radius;
        float highest = body.base.y + max(body.motion.w - radius, radius);
        float above = push.level - clamp(push.level, lowest, highest);
        float cut = radius * radius - above * above;
        if (cut <= 0.0)
            continue;
        float2 offset = world - body.base.xz;
        float shape = exp(-dot(offset, offset) / (cut * 0.55));
        float dip = -(0.02 + push.ripples.z * min(length(body.motion.xyz), 12.0));
        next = lerp(next, min(next, dip), shape * 0.6);
    }

    // Absorb the waves before the edge, so nothing bounces back from it.
    float2 edge = min(float2(id.xy), float(push.size - 1) - float2(id.xy));
    next *= lerp(0.92, 1.0, saturate(min(edge.x, edge.y) / 24.0));
    gStorageImages[push.target + nextLayer][id.xy] = float4(next, 0.0, 0.0, 0.0);
}
