// Physically based sky (after Hillaire, "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique", 2020), with an optional anime-style grade on top.
// Distances in kilometres. Two lookup tables are rebuilt every frame by sky_luts.slang:
//   transmittance: how much sunlight survives from a point to space, per height and angle
//   sky view:      the sky's color in every direction, as seen from the camera
module atmosphere;

import common;

public static const float kGroundRadius = 6360.0;
public static const float kTopRadius = 6460.0;
public static const float kMeadowAltitude = 0.3; // the meadow lies 300 m above sea level

static const float3 kRayleighScattering = float3(5.802, 13.558, 33.1) * 1e-3;
static const float kRayleighHeight = 8.0;
static const float kMieScattering = 3.996e-3;
static const float kMieAbsorption = 4.40e-3;
static const float kMieHeight = 1.2;
static const float3 kOzoneAbsorption = float3(0.650, 1.881, 0.085) * 1e-3;

public struct Medium
{
    public float3 rayleigh;   // scattering
    public float mie;         // scattering
    public float3 extinction; // scattering + absorption
};

public Medium medium(float height)
{
    float rayleighDensity = exp(-height / kRayleighHeight);
    float mieDensity = exp(-height / kMieHeight);
    float ozoneDensity = max(0.0, 1.0 - abs(height - 25.0) / 15.0);
    Medium m;
    m.rayleigh = kRayleighScattering * rayleighDensity;
    m.mie = kMieScattering * mieDensity;
    m.extinction = m.rayleigh + (kMieScattering + kMieAbsorption) * mieDensity
        + kOzoneAbsorption * ozoneDensity;
    return m;
}

// Distance along the ray to a sphere around the planet's center, or -1 if it is missed.
public float raySphere(float3 origin, float3 direction, float radius)
{
    float b = dot(origin, direction);
    float c = dot(origin, origin) - radius * radius;
    float discriminant = b * b - c;
    if (discriminant < 0.0)
        return -1.0;
    float root = sqrt(discriminant);
    float near = -b - root;
    float far = -b + root;
    return near > 0.0 ? near : (far > 0.0 ? far : -1.0);
}

public float rayleighPhase(float cosTheta)
{
    return 3.0 / (16.0 * 3.14159265) * (1.0 + cosTheta * cosTheta);
}

public float miePhase(float cosTheta)
{
    float g = 0.8;
    float k = 3.0 / (8.0 * 3.14159265) * (1.0 - g * g) / (2.0 + g * g);
    return k * (1.0 + cosTheta * cosTheta) / pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5);
}

// Planet-space radius of a world position (the meadow is flat; only height matters).
public float planetRadius(float worldHeight)
{
    return kGroundRadius + kMeadowAltitude + worldHeight * 0.001;
}

// --- Lookup table parameterization ---

public float2 transmittanceUv(float radius, float cosZenith)
{
    float height = saturate((radius - kGroundRadius) / (kTopRadius - kGroundRadius));
    return float2(cosZenith * 0.5 + 0.5, sqrt(height)); // more resolution near the ground
}

public void transmittanceParameters(float2 uv, out float radius, out float cosZenith)
{
    cosZenith = uv.x * 2.0 - 1.0;
    radius = kGroundRadius + uv.y * uv.y * (kTopRadius - kGroundRadius);
}

// Azimuth relative to the sun (the sky is mirror-symmetric around it), elevation packed so the
// horizon, where the sky changes fastest, gets the most texels.
public float2 skyViewUv(float3 direction, float3 sunDirection)
{
    float elevation = asin(clamp(direction.y, -1.0, 1.0));
    float2 flat = direction.xz;
    float2 sunFlat = sunDirection.xz;
    float cosAzimuth = dot(normalize(flat + 1e-6), normalize(sunFlat + 1e-6));
    float u = acos(clamp(cosAzimuth, -1.0, 1.0)) / 3.14159265;
    float v = 0.5 + 0.5 * sign(elevation) * sqrt(abs(elevation) / 1.5707963);
    return float2(u, v);
}

// The view direction for a sky view texel, in a frame where the sun has azimuth 0 (+z).
public float3 skyViewDirection(float2 uv)
{
    float azimuth = uv.x * 3.14159265;
    float centered = uv.y * 2.0 - 1.0;
    float elevation = sign(centered) * centered * centered * 1.5707963;
    return float3(cos(elevation) * sin(azimuth), sin(elevation), cos(elevation) * cos(azimuth));
}

// --- Lookups used by the scene ---

public float3 transmittance(SceneData scene, float radius, float cosZenith)
{
    return gTextures[scene.transmittanceLut]
        .SampleLevel(gSamplers[scene.linearSampler], transmittanceUv(radius, cosZenith), 0.0)
        .rgb;
}

// Anime grade: deeper, cleaner color. Blends with the physical result by the stylization amount.
public float3 stylizeSky(SceneData scene, float3 color)
{
    float stylization = scene.atmosphere.x;
    float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    float saturation = scene.atmosphere.z * (1.0 + 0.5 * stylization);
    return max(lerp(luma.xxx, color, saturation), 0.0);
}

// Sky color seen in `direction` from the camera (no sun disk, no clouds).
public float3 skyLuminance(SceneData scene, float3 direction)
{
    float3 sky = gTextures[scene.skyViewLut]
        .SampleLevel(gSamplers[scene.linearSampler], skyViewUv(direction, scene.sunDir.xyz), 0.0)
        .rgb;
    return stylizeSky(scene, sky * scene.sunColor.rgb * scene.atmosphere.y);
}

// Sunlight after passing through the atmosphere: white at noon, orange at sunset.
public float3 sunLight(SceneData scene)
{
    float radius = planetRadius(scene.cameraPos.y);
    return scene.sunColor.rgb * transmittance(scene, radius, scene.sunDir.y);
}

// The sun disk itself, bright enough to bloom.
public float3 sunDisk(SceneData scene, float3 direction)
{
    float cosAngle = dot(direction, normalize(scene.sunDir.xyz));
    float radius = 0.012; // radians; larger than the real sun, reads better on screen
    float disk = smoothstep(cos(radius * 1.15), cos(radius * 0.85), cosAngle);
    return sunLight(scene) * disk * 30.0;
}
