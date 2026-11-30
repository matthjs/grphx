#pragma once

#include <glm/glm.hpp>

#include <cmath>

namespace grphx::gfx
{

enum class ShadingStyle : int
{
    Soft = 0,
    Toon = 1,
    Lambert = 2
};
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
    AmbientOcclusion = 4
};

// Everything the dev mode can tweak live. Defaults: a bright, clear, dreamlike meadow.
struct RenderSettings
{
    // Sky
    glm::vec3 skyZenith{0.08f, 0.27f, 0.80f};
    glm::vec3 skyHorizon{0.55f, 0.76f, 1.00f};
    glm::vec3 groundColor{0.28f, 0.42f, 0.16f}; // light bounced up from the ground

    // Sun
    float     sunAzimuthDegrees = 35.0f;
    float     sunElevationDegrees = 48.0f;
    glm::vec3 sunColor{1.0f, 0.96f, 0.90f};
    float     sunIntensity = 3.0f;
    float skyLightIntensity =
        0.6f; // ambient light from the sky dome // ambient light from the sky dome

    // Atmosphere: exponential height fog
    float fogDensity = 0.0012f;
    float fogHeightFalloff =
        0.03f; // larger: fog hugs the valleys more // larger: fog hugs the valleys more

    // Clouds
    float cloudCoverage = 0.5f; // 0 = clear sky, 1 = overcast
    float cloudSpeed = 1.0f;

    // Shadows: cascaded shadow maps from the sun
    bool  shadows = true;
    float shadowDistance = 160.0f; // metres covered by the cascades
    float shadowSoftness = 1.0f;   // filter radius in shadow map texels

    // Ambient occlusion (screen space)
    bool  ambientOcclusion = true;
    float aoRadius = 0.9f; // metres
    float aoStrength = 0.85f;

    // Grass
    bool  grass = true;
    float grassDensity = 1.0f;
    float grassHeight = 0.38f; // metres, average blade height // metres, average blade height
    float windStrength = 1.0f;

    // Flowers among the grass: share of blades that flower (more inside flower patches)
    float flowerDensity = 0.04f;

    // Post-processing
    bool  bloom = true;
    float bloomIntensity = 0.05f; // how much of the blurred image is mixed in
    float warmth = 0.12f;         // white balance towards warm
    float shadowLift = 0.02f;     // raises the darkest tones: softer, more painterly
    float vignette = 0.2f;

    // Shading and output
    ShadingStyle shadingStyle = ShadingStyle::Soft;
    DebugView    debugView = DebugView::Lit;
    Tonemapper   tonemapper = Tonemapper::AgX;
    float        exposure = 1.0f;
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
