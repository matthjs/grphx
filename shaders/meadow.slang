// The meadow's colour field and wind, shared by the terrain and the grass so they match at any
// distance: broad regions of blue-green, lush and yellow-green grass with golden patches.
module meadow;

uint meadowHash(int2 cell)
{
    uint x = uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Smooth value noise in 0..1.
public float valueNoise(float2 p)
{
    int2 cell = int2(floor(p));
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = float(meadowHash(cell)) / 4294967295.0;
    float b = float(meadowHash(cell + int2(1, 0))) / 4294967295.0;
    float c = float(meadowHash(cell + int2(0, 1))) / 4294967295.0;
    float d = float(meadowHash(cell + int2(1, 1))) / 4294967295.0;
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float fbm(float2 p)
{
    return valueNoise(p) * 0.55 + valueNoise(p * 2.03 + 17.0) * 0.3
        + valueNoise(p * 4.01 + 41.0) * 0.15;
}

// Colour of the grass tips at a point of the meadow.
public float3 meadowColor(float2 xz)
{
    float3 deep = float3(0.07, 0.26, 0.07);   // cool, deep green
    float3 lush = float3(0.13, 0.37, 0.04);
    float3 fresh = float3(0.27, 0.47, 0.05);  // yellow-green
    float3 golden = float3(0.46, 0.48, 0.10);

    float broad = fbm(xz / 160.0);
    float patches = fbm(xz / 38.0 + 23.0);
    float3 color = lerp(deep, lush, smoothstep(0.25, 0.5, broad));
    color = lerp(color, fresh, smoothstep(0.5, 0.75, broad));
    return lerp(color, golden, smoothstep(0.6, 0.85, patches) * 0.55);
}

public float2 windDirection()
{
    return normalize(float2(1.0, 0.35));
}

// Gusts: patches of stronger wind travelling across the meadow (0..1).
public float windGust(float2 xz, float time)
{
    float2 direction = windDirection();
    float2 moving = xz - direction * time * 7.0;
    float patches = valueNoise(moving / float2(26.0, 16.0));
    float waves = sin(dot(moving, direction) * 0.09) * 0.5 + 0.5; // long, regular rollers
    return smoothstep(0.3, 0.85, patches * 0.65 + waves * 0.35);
}

