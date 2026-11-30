#pragma once

#include "gfx/context.hpp"
#include "gfx/render_settings.hpp"

#include <array>
#include <functional>
#include <string>

union SDL_Event;
struct SDL_Window;

namespace grphx {

struct FlyCamera;

// Everything the dev panels show or control.
struct DevModeState {
    gfx::RenderSettings& settings;
    FlyCamera& camera;
    const std::string& gpuName;
    const std::string& shaderError;
    float cpuFrameMs = 0.0f;
    float gpuFrameMs = 0.0f;
    bool autoReloadShaders = true;
    std::function<void()> reloadShaders;
    std::function<void()> takeScreenshot;
    std::function<void()> gamePanels; // extra panels drawn by the game (player, world, ...)
    const char* controlsHint = "";    // shown in a corner when dev mode is hidden
};

// Dev mode: toggled with F1. ImGui panels to tweak rendering live.
class DevUI {
public:
    DevUI(SDL_Window* window, gfx::Context& context, VkFormat colorFormat, uint32_t swapchainImageCount);
    ~DevUI();
    DevUI(const DevUI&) = delete;
    DevUI& operator=(const DevUI&) = delete;

    void processEvent(const SDL_Event& event);
    bool wantsMouse() const;
    bool wantsKeyboard() const;

    bool visible = false;

    // Builds this frame's UI. Call once per frame before rendering.
    void build(DevModeState& state);
    // Records ImGui draw commands; call inside the final render pass.
    void record(VkCommandBuffer cmd);

private:
    void frameStatsPanel(DevModeState& state);
    void renderingPanel(DevModeState& state);
    void cameraPanel(DevModeState& state);

    VkFormat colorFormat_;
    std::array<float, 120> frameTimes_{};
    size_t frameTimeCursor_ = 0;
    bool hasFrame_ = false;
};

} // namespace grphx
