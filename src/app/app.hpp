#pragma once

#include "anim/soft_tissue_shape.hpp"
#include "anim/vrm.hpp"

#include <glm/glm.hpp>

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
    bool syncValidation = false; // also check barriers (slow)
    bool devModeVisible = false;
    // Automation (used for testing and screenshots): quit after N frames, optionally saving the
    // last one.
    std::optional<uint64_t>              frameLimit;
    std::optional<std::filesystem::path> capturePath;
    // Saves every frame as a numbered PNG in this folder, for making a video (with
    // fixedTimestep, one frame is 1/60 s of game time).
    std::optional<std::filesystem::path> recordFolder;
    // Profiling: one CSV line per frame with the frame time and where it went.
    std::optional<std::filesystem::path> frameLog;
    // Simulated input: the player runs, sprints and jumps on its own (for automated testing).
    bool autopilot = false;
    // Plays the emote whose name starts with this once the player stands (testing animations).
    std::optional<std::string> emote;
    // With `emote`: renders it at evenly spaced moments from the front and the side into this
    // one image, then quits (checking an animation without watching it).
    std::optional<std::filesystem::path> contactSheet;
    size_t                               sheetMoments = 8;
    float                                sheetAngle = 90.0f; // the second row's view, degrees
    float                                sheetZoom = 1.0f;   // above 1: closer
    // degrees the sheet's camera looks down from
    float sheetElevation = 0.0f;
    // Renders the character (see `character`) standing from four sides and its face from
    // four sides into this one image, then quits (checking a model's look).
    std::optional<std::filesystem::path> modelSheet;
    // Characters show the body regions their garments bind to (paintGarmentBindings).
    bool showBindings = false;
    // Start next to the landmark (tea table) instead of the spawn point.
    bool        startAtLandmark = false;
    bool        startAtMirror = false;
    bool        startAtTestBed = false;
    bool        startAtLake = false;
    bool        startAtParkour = false;
    std::string level; // the level to start in (an id in assets/levels); empty: the first
    std::optional<uint64_t>
        checkpoint; // start at this checkpoint of the level's course (1 = first)
    bool       vsync = true;
    WindowMode windowMode = WindowMode::Windowed;
    // Initial player camera distance (0 = first person).
    std::optional<float> cameraDistance;
    std::optional<float> cameraYaw;
    std::optional<float> cameraPitch; // negative looks down
    // Initial camera pan in metres: x along the view's right, y up (as Alt + mouse).
    std::optional<glm::vec2> cameraPan;
    // Initial character: the first whose name starts with this (see the dev panel's list).
    std::optional<std::string> character;
    // Initial debug view (see gfx::DebugView).
    std::optional<int> debugView;
    // Initial shading style (see gfx::ShadingStyle).
    std::optional<int> shadingStyle;
    // Initial sun height above the horizon in degrees (e.g. a few degrees for a sunset).
    std::optional<float> sunElevation;
    // No grass, so it doesn't hide the character in recordings (also in dev mode).
    bool noGrass = false;
    // Renders into a hidden window, so a capture or sheet does not appear on screen.
    bool offscreen = false;
    bool hiddenWindow = false;
    // The simpler animation methods (see AnimationMethods): spring bones, crossfades, feet as
    // animated, limbs alone for emote contacts.
    bool               simpleAnimation = false;
    GarmentMotion      garments = GarmentMotion::Springs;
    SoftTissueSettings softTissue; // initial size sliders, also used in captures
    // Anti-aliasing (also in dev mode), for comparing.
    bool                 taa = true;
    bool                 taaBoxClipping = false; // the box instead of the k-DOP
    std::optional<float> renderScale;            // share of the window's size the scene renders at
    std::optional<int>   dlssMode;               // DLSS in this gfx::DlssMode
    std::optional<int>   dlssPreset;             // gfx::DlssPreset
    std::optional<int>   metalFxMode;            // MetalFX in this gfx::MetalFxMode
    std::optional<float> metalFxScale;           // and the render scale its name implies
    // Every frame advances the game by exactly 1/60 s, so captures are reproducible.
    bool fixedTimestep = false;
    // Render graph switches (also in dev mode), for comparing and debugging.
    std::optional<bool> asyncCompute; // default: on if the GPU has a compute-only queue
    bool                passCulling = true;
    bool                fullBarriers = false;
    bool                aliasing = true;
    // The display (1 = first) to open the window on; the primary display when not given (or not
    // connected).
    std::optional<int> display;
};

int run(AppOptions const &options);

} // namespace grphx
