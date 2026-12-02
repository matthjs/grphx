#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace grphx
{

enum class WindowMode : int
{
    Windowed = 0,
    Borderless = 1, // a window covering the whole screen: instant alt-tab
    Fullscreen = 2  // exclusive: the display is handed to the game
};

struct AppOptions
{
    bool validation = true;
    bool devModeVisible = false;
    // Automation (used for testing and screenshots): quit after N frames, optionally saving the
    // last one.
    std::optional<uint64_t>              frameLimit;
    std::optional<std::filesystem::path> capturePath;
    // Profiling: one CSV line per frame with the frame time and where it went.
    std::optional<std::filesystem::path> frameLog;
    // Simulated input: the player runs, sprints and jumps on its own (for automated testing).
    bool autopilot = false;
    // Start next to the landmark (tea table) instead of the spawn point.
    bool       startAtLandmark = false;
    bool       startAtMirror = false;
    bool       startAtTestBed = false;
    bool       startAtLake = false;
    bool       startAtParkour = false;
    bool       vsync = true;
    WindowMode windowMode = WindowMode::Windowed;
    // Initial player camera distance (0 = first person).
    std::optional<float> cameraDistance;
    std::optional<float> cameraYaw;
    // Initial character: the first whose name starts with this (see the dev panel's list).
    std::optional<std::string> character;
    // Initial debug view (see gfx::DebugView).
    std::optional<int> debugView;
    // Initial shading style (see gfx::ShadingStyle).
    std::optional<int> shadingStyle;
    // Initial sun height above the horizon in degrees (e.g. a few degrees for a sunset).
    std::optional<float> sunElevation;
};

int run(AppOptions const &options);

} // namespace grphx
