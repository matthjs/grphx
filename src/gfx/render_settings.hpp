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

// Everything the dev mode can tweak live. Defaults: a clear, warm afternoon.
struct RenderSettings
{
    // Sky
    glm::vec3 skyZenith{0.18f, 0.38f, 0.82f};
    glm::vec3 skyHorizon{0.60f, 0.74f, 0.90f};
    glm::vec3 groundColor{0.28f, 0.42f, 0.16f}; // light bounced up from the ground

    // Sun
    float     sunAzimuthDegrees = 35.0f;
    float     sunElevationDegrees = 32.0f;
    glm::vec3 sunColor{1.0f, 0.92f, 0.80f};
    float     sunIntensity = 2.8f;
    float     skyLightIntensity = 0.55f; // ambient light from the sky dome

    // Atmosphere: exponential height fog
    float fogDensity = 0.0025f;
    float fogHeightFalloff = 0.045f; // larger: fog hugs the valleys more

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
    float grassHeight = 0.55f; // metres, average blade height
    float windStrength = 1.0f;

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
