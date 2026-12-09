#pragma once

#include "dev/hardware_monitor.hpp"
#include "gfx/context.hpp"
#include "gfx/render_graph.hpp"
#include "gfx/render_settings.hpp"

#include <array>
#include <functional>
#include <string>

union SDL_Event;
struct SDL_Window;

namespace grphx
{

struct FlyCamera;

// Everything the dev panels show or control.
struct DevModeState
{
    gfx::RenderSettings &settings;
    FlyCamera           &camera;
    std::string const   &gpuName;
    std::string const   &shaderError;
    float                frameMs = 0.0f; // measured: what the last frame took
    // The display's timings, when the driver reports them; the FPS reading uses these.
    bool                              presentedTiming = false;
    float                             presentedFrameMs = 0.0f;
    uint64_t                          presentedFrames = 0;
    float                             gameCpuMs = 0.0f;   // its update and render, no GPU wait
    float                             gpuFrameMs = 0.0f;  // the Vulkan passes; not MetalFX
    std::span<gfx::PassTiming const>  passTimings;
    gfx::RenderGraph                 *graph = nullptr;    // its switches and last frame's numbers
    float                             transientMb = 0.0f; // frame-local images, sharing memory
    // what they would take without sharing
    float transientUnsharedMb = 0.0f;
    float ev100 = 0.0f;        // exposure in use
    float meteredEv100 = 0.0f; // what the scene asks for
    bool  autoReloadShaders = true;
    bool  shadersCompiling = false;
    // Upscaling: the sizes rendered at and shown, and whether DLSS can run here (or why not).
    VkExtent2D  renderExtent{};
    VkExtent2D  windowExtent{};
    bool        dlssAvailable = false;
    char const *dlssStatus = "";
    bool        metalFxAvailable = false;
    char const *metalFxStatus = "";
    std::function<void()> reloadShaders;
    std::function<void()> takeScreenshot;
    std::function<void()> gamePanels;  // extra panels drawn by the game (player, world, ...)
    std::function<void()> gameOverlay; // drawn every frame, also outside dev mode
    char const *controlsHint = "";     // shown in a corner when dev mode is hidden
};

// Dev mode: toggled with F1. ImGui panels to tweak rendering live. F2 shows only the frame
// timings and hardware readings in a read-only overlay that leaves the game playable.
class DevUI
{
    SDL_Window             *d_window;
    float                   d_scale = 1.0f;       // the display's content scale (e.g. 2 at 200%)
    VkFormat                d_colorFormat;
    HardwareMonitor         d_hardware;
    std::array<float, 120>  d_frameTimes{};
    size_t                  d_frameTimeCount = 0; // filled entries, for the average
    size_t                  d_frameTimeCursor = 0;
    bool                    d_presentedTiming = false;
    uint64_t                d_presentedFrames = 0;
    bool                    d_hasFrame = false;
    bool                    d_visible = false;
    bool                    d_fpsVisible = false;
    bool                    d_crosshairVisible = false;
    std::string             d_notice;             // shown briefly at the top of the screen
    float                   d_noticeSeconds = 0.0f;

    public:
        DevUI(
            SDL_Window *window,
            gfx::Context &context,
            VkFormat colorFormat,
            uint32_t swapchainImageCount);
        ~DevUI();
        DevUI(DevUI const &) = delete;
        DevUI &operator=(DevUI const &) = delete;

        void processEvent(SDL_Event const &event);
        bool wantsMouse() const;
        bool wantsKeyboard() const;

        bool visible() const { return d_visible; }
        float scale() const { return d_scale; }
        void show(bool visible) { d_visible = visible; }
        void toggle() { d_visible = not d_visible; }
        void toggleFps() { d_fpsVisible = not d_fpsVisible; }
        void showCrosshair(bool visible) { d_crosshairVisible = visible; }
        // Shows a short message at the top of the screen for a moment, with or without dev mode.
        void notify(std::string text);

        // Builds this frame's UI. Call once per frame before rendering.
        void build(DevModeState &state);
        // Records ImGui draw commands; call inside the final render pass.
        void record(VkCommandBuffer cmd) const;

    private:
        // Sizes the style and fonts for the display the window is on.
        void updateScale();
        void frameStatsPanel(DevModeState &state);
        void fpsOverlay(DevModeState const &state);
        void noticeOverlay();
        void crosshairOverlay() const;
        void frameTimings(DevModeState const &state);
        void renderGraphPanel(DevModeState &state);
        void renderingPanel(DevModeState &state);
        void dlssControls(DevModeState &state);
        void metalFxControls(DevModeState &state);
        void cameraPanel(DevModeState &state);
};

} // namespace grphx
