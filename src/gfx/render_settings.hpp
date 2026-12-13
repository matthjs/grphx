#pragma once

#include <glm/glm.hpp>

#include <array>
#include <cmath>

namespace grphx::gfx
{

enum class ShadingStyle : int
{
    Soft = 0,
    Toon = 1,
    Lambert = 2,
    Pbr = 3,   // Lambert diffuse + GGX specular, sky reflections from the environment map
    Retro = 4, // 90s fixed-function: per-vertex lighting, linear fog, 16-bit colour (retro.slang)
    Count
};
// Display names, in ShadingStyle order.
inline constexpr std::array<char const *, 5> kShadingStyleNames{
    "Soft", "Toon", "Lambert", "PBR", "Retro"};
static_assert(kShadingStyleNames.size() == static_cast<size_t>(ShadingStyle::Count));
// Retro comes last: the character style list leaves it out (it applies to the whole frame).
static_assert(static_cast<int>(ShadingStyle::Retro) + 1 == static_cast<int>(ShadingStyle::Count));

// The style after `style`, wrapping around (F3 cycles through them).
inline ShadingStyle nextShadingStyle(ShadingStyle style)
{
    return static_cast<ShadingStyle>(
        (static_cast<int>(style) + 1) % static_cast<int>(ShadingStyle::Count));
}
enum class Tonemapper : int
{
    None = 0,
    Aces = 1,
    Reinhard = 2,
    AgX = 3
};
enum class DebugView : int
{
    Lit = 0,
    Normals = 1,
    Distance = 2,
    Shadows = 3, // shadow factor, tinted per cascade
    AmbientOcclusion = 4,
    CloudShadows = 5, // sunlight let through by the clouds
    Furnace = 6,      // white surfaces under a uniform white sky: energy errors stand out
    BounceLight = 7,  // light reflected onto surfaces by nearby ones (visibility bitmask AO)
    Motion = 8        // motion vectors: direction as hue, speed as brightness
};
enum class AntiAliasing : int
{
    Off = 0,
    Taa = 1,    // temporal: jittered frames accumulated along motion vectors (shaders/taa.slang)
    Dlss = 2,   // NVIDIA DLSS Super Resolution / DLAA (gfx/dlss.hpp), where the GPU has it
    MetalFx = 3 // Apple MetalFX temporal AA / upscaling (gfx/metal_fx.mm), on macOS
};
// MetalFX's temporal scaler reconstructs from motion vectors and jitter like DLSS; the spatial
// one only upscales the current frame.
enum class MetalFxMode : int
{
    Temporal = 0,
    Spatial = 1,
};
inline constexpr std::array<char const *, 2> kMetalFxModeNames{"Temporal", "Spatial"};
// MetalFX's render scales, as Apple names them: native (anti-aliasing only), quality, balanced,
// performance.
inline constexpr std::array<float, 4> kMetalFxScales{1.0f, 0.67f, 0.58f, 0.5f};
// How far below the window's resolution DLSS renders (DLAA: not at all).
enum class DlssMode : int
{
    Dlaa = 0,
    Quality = 1,
    Balanced = 2,
    Performance = 3,
    UltraPerformance = 4,
};
inline constexpr std::array<char const *, 5> kDlssModeNames{
    "DLAA", "Quality", "Balanced", "Performance", "Ultra Performance"};
// DLSS's network (all transformer models; the SDK removed or deprecated the older ones).
// Recommended lets NVIDIA pick per mode: K for DLAA to Balanced, M for Performance and L for Ultra
// Performance (SDK 310.9). J is like K with a little less ghosting and more flicker; L and M are
// DLSS 4.5's second generation, made for the lower render scales.
enum class DlssPreset : int
{
    Recommended = 0,
    J = 1,
    K = 2,
    L = 3,
    M = 4,
};
inline constexpr std::array<char const *, 5> kDlssPresetNames{"Recommended", "J", "K", "L", "M"};
// How TAA rejects history that no longer matches the current frame (Ikkala et al. 2024).
enum class TaaClipping : int
{
    Box = 0,  // variance clipping against an axis-aligned box in YCoCg (Salvi 2016)
    KDop = 1, // the same against a 22-sided polytope: tighter, so less ghosting
};
// The shadow map's depth: 16 bits halve its memory and the bandwidth of drawing it, 32-bit float
// keeps the most precision (least acne). 16 bits fall back to 32 where the GPU can't filter them.
enum class ShadowDepth : int
{
    Float32 = 0,
    Unorm16 = 1,
};
enum class AoMethod : int
{
    Ssao = 0,              // classic hemisphere samples against the depth buffer
    VisibilityBitmask = 1, // horizon slices with thickness, plus one bounce of light
};

// Everything the dev mode can tweak live. Defaults: a bright, clear, dreamlike meadow.
struct RenderSettings
{
    // Sky: a physically based atmosphere, graded towards anime by the stylization
    float     stylization = 0.75f;              // 0 = realistic, 1 = anime (sky and clouds)
    float     skyBrightness = 9.0f;             // artistic scale on the physical sky
    float     skySaturation = 1.1f;
    glm::vec3 groundColor{0.28f, 0.42f, 0.16f}; // light bounced up from the ground

    // Sun
    float     sunAzimuthDegrees = 35.0f;
    float     sunElevationDegrees = 48.0f;
    glm::vec3 sunColor{1.0f, 0.97f, 0.94f}; // above the atmosphere; it reddens on the way down
    float     sunIlluminance = 128000.0f; // lux above the atmosphere
    float     skyLightIntensity = 1.0f; // ambient light from the sky dome
    bool      skyIrradiance = true; // sky light integrated over the sky (SH), not two samples
    bool      skyReflections = true; // PBR shading: surfaces mirror the sky, blurred by roughness

    // Atmosphere: exponential height fog
    float fogDensity = 0.0012f;
    float fogHeightFalloff = 0.03f; // larger: fog hugs the valleys more

    // Volumetric clouds
    float cloudCoverage = 0.45f; // 0 = clear sky, 1 = overcast
    float cloudAltitude = 1400.0f; // metres, cloud base
    float cloudThickness = 1800.0f; // metres
    float cloudDensity = 1.0f;
    float cloudSpeed = 1.0f;
    float cloudScale = 1.0f; // < 1: a miniature of the sky (a low cloud sea to climb through)
    float cloudShadows = 0.6f; // how dark cloud shadows on the ground are (0 = off)

    // Shadows: cascaded shadow maps from the sun
    bool        shadows = true;
    float       shadowDistance = 160.0f;          // metres covered by the cascades
    float       shadowSoftness = 1.0f;            // filter radius in shadow map texels
    bool        characterShadows = true;          // a tight shadow map around animated characters
    ShadowDepth shadowDepth = ShadowDepth::Float32;
    bool        staggeredCascades = true;         // far cascades redrawn every 2nd or 4th frame
    float       characterShadowSoftness = 0.006f; // its filter radius, metres

    // Ambient occlusion (screen space)
    bool     ambientOcclusion = true;
    AoMethod aoMethod = AoMethod::Ssao; // the bitmask looks better but costs more
    float    aoRadius = 1.2f; // metres
    float    aoStrength = 0.85f;
    float    aoThickness = 0.5f; // metres: how deep the visibility bitmask assumes surfaces are
    float    bounceLight = 1.0f; // light reflected between nearby surfaces (visibility bitmask)

    // Exposure, as a camera would set it. EV100 15 is a sunny day ("sunny 16"). The stylized
    // sky (skyBrightness) lights the meadow about 2.7 EV brighter than a real one; the default
    // compensation brings that back to a bright look, about one stop above life (EV100 16), so
    // sunlit white surfaces keep their shading instead of clipping flat.
    bool  autoExposure = true;
    float exposureCompensation = 1.7f; // EV: positive brightens
    float manualEv100 = 17.7f;         // when auto exposure is off (before compensation)
    float minEv100 = 10.0f;            // the metered value stays within this range
    float maxEv100 = 20.0f;
    float adaptationSpeed = 1.5f;      // per second; brightening scenes adapt twice as fast

    // Grass
    bool  grass = true;
    float grassDensity = 1.0f;
    float grassHeight = 0.38f; // metres, average blade height // metres, average blade height
    float windStrength = 1.0f;

    // Flowers among the grass: share of blades that flower (more inside flower patches)
    float flowerDensity = 0.04f;

    // Water: FFT waves from a wind-driven spectrum, planar reflection, refraction and
    // absorption
    bool      water = true;
    bool      waterReflections = true; // planar reflection; off: the sky's environment map
    float     windSpeed = 2.5f; // m/s, 10 m above the water
    float     windDirectionDegrees = 19.3f; // the meadow's wind (meadow.slang), from the x axis
    float     waveFetch = 600.0f; // metres of water the wind has blown over: bigger waves
    float     waveChoppiness = 0.8f; // sideways motion: sharper crests, flatter troughs
    float     waterFoam = 1.0f;
    glm::vec3 waterAbsorption{0.40f, 0.11f, 0.075f}; // per metre: red fades first
    glm::vec3 waterScattering{0.006f, 0.016f, 0.016f}; // per metre: the water's own teal glow
    float     refraction = 0.04f; // how far waves bend the view into the water

    // Anti-aliasing
    AntiAliasing antiAliasing = AntiAliasing::Taa;
    TaaClipping  taaClipping = TaaClipping::KDop;
    DlssMode     dlssMode = DlssMode::Quality;
    DlssPreset   dlssPreset = DlssPreset::Recommended;
    MetalFxMode  metalFxMode = MetalFxMode::Temporal;
    // Without DLSS: the scene renders at this share of the window's size per axis, then is
    // stretched to it.
    float renderScale = 1.0f;

    // Post-processing
    bool  bloom = true;
    float bloomIntensity = 0.05f; // how much of the blurred image is mixed in
    float warmth = 0.12f;         // white balance towards warm
    float shadowLift = 0.02f;     // raises the darkest tones: softer, more painterly
    float vignette = 0.2f;

    // Retro shading: the whole frame drawn as a late-90s 3D card would (shaders/retro.slang)
    float retroFogStart = 40.0f; // metres: linear fog starts here...
    float retroFogEnd = 450.0f;  // ...and hides everything beyond this
    float retroAmbient = 0.4f;   // global ambient light, as with glLightModel
    bool  retroDithering = true; // 16-bit colour with an ordered dither; off: plain banding

    // Shading and output
    ShadingStyle shadingStyle = ShadingStyle::Pbr;
    bool         charactersMatchShading = true; // or use characterShadingStyle
    ShadingStyle characterShadingStyle = ShadingStyle::Soft;
    bool         eonDiffuse = true; // PBR: energy-preserving Oren-Nayar instead of Lambert diffuse
    DebugView    debugView = DebugView::Lit;
    Tonemapper   tonemapper = Tonemapper::AgX;
    float        saturation = 1.0f;
    bool         wireframe = false;
    bool         vsync = true;

    glm::vec3 sunDirection() const; // unit vector pointing towards the sun
};

inline glm::vec3 RenderSettings::sunDirection() const
{
    float const azimuth = glm::radians(sunAzimuthDegrees);
    float const elevation = glm::radians(sunElevationDegrees);
    return {
        std::cos(elevation) * std::sin(azimuth),
        std::sin(elevation),
        -std::cos(elevation) * std::cos(azimuth)};
}

} // namespace grphx::gfx
