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
    Reinhard = 2
};
enum class DebugView : int
{
    Lit = 0,
    Normals = 1,
    Distance = 2
};

// Everything the dev mode can tweak live. Defaults: bright, soft, slightly dreamy afternoon.
struct RenderSettings
{
    // Sky
    glm::vec3 skyZenith{0.16f, 0.40f, 0.90f};
    glm::vec3 skyHorizon{0.72f, 0.86f, 1.00f};
    glm::vec3 groundColor{0.32f, 0.58f, 0.24f};

    // Sun
    float     sunAzimuthDegrees = 35.0f;
    float     sunElevationDegrees = 40.0f;
    glm::vec3 sunColor{1.0f, 0.96f, 0.88f};
    float     sunIntensity = 1.7f;

    // Atmosphere
    float fogDensity = 0.004f;

    // Shading and output
    ShadingStyle shadingStyle = ShadingStyle::Soft;
    DebugView    debugView = DebugView::Lit;
    Tonemapper   tonemapper = Tonemapper::Aces;
    float        exposure = 1.0f;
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
