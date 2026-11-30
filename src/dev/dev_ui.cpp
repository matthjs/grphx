#include "dev/dev_ui.hpp"

#include "scene/camera.hpp"

#include <SDL3/SDL.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <numeric>

namespace grphx {

DevUI::DevUI(SDL_Window* window, gfx::Context& context, VkFormat colorFormat, uint32_t swapchainImageCount)
    : colorFormat_(colorFormat) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.IniFilename = "imgui.ini";
    ImGui::StyleColorsDark();

    ImGui_ImplSDL3_InitForVulkan(window);

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_4;
    info.Instance = context.instance;
    info.PhysicalDevice = context.physicalDevice;
    info.Device = context.device;
    info.QueueFamily = context.graphicsQueueFamily;
    info.Queue = context.graphicsQueue;
    info.DescriptorPoolSize = 64; // let the backend own its (small) descriptor pool
    info.MinImageCount = 2;
    info.ImageCount = std::max(2u, swapchainImageCount);
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                                         .colorAttachmentCount = 1,
                                                         .pColorAttachmentFormats = &colorFormat_};
    ImGui_ImplVulkan_Init(&info);
}

DevUI::~DevUI() {
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
}

void DevUI::processEvent(const SDL_Event& event) { ImGui_ImplSDL3_ProcessEvent(&event); }

bool DevUI::wantsMouse() const { return visible && ImGui::GetIO().WantCaptureMouse; }

bool DevUI::wantsKeyboard() const { return visible && ImGui::GetIO().WantCaptureKeyboard; }

void DevUI::build(DevModeState& state) {
    frameTimes_[frameTimeCursor_] = state.cpuFrameMs;
    frameTimeCursor_ = (frameTimeCursor_ + 1) % frameTimes_.size();

    hasFrame_ = true;
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();

    if (!visible) {
        // Just a small hint in the corner.
        ImGui::SetNextWindowPos({12, ImGui::GetIO().DisplaySize.y - 12}, ImGuiCond_Always, {0, 1});
        ImGui::SetNextWindowBgAlpha(0.35f);
        ImGui::Begin("##hint", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoInputs |
                         ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
        ImGui::TextUnformatted(state.controlsHint);
        ImGui::End();
        ImGui::Render();
        return;
    }

    ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({360, 0}, ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Dev mode (F1)")) {
        frameStatsPanel(state);
        if (state.gamePanels)
            state.gamePanels();
        renderingPanel(state);
        cameraPanel(state);
    }
    ImGui::End();

    ImGui::Render();
}

void DevUI::record(VkCommandBuffer cmd) {
    if (hasFrame_)
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
}

void DevUI::frameStatsPanel(DevModeState& state) {
    if (!ImGui::CollapsingHeader("Performance", ImGuiTreeNodeFlags_DefaultOpen))
        return;
    const float average =
        std::accumulate(frameTimes_.begin(), frameTimes_.end(), 0.0f) / static_cast<float>(frameTimes_.size());
    ImGui::Text("%s", state.gpuName.c_str());
    ImGui::Text("Frame %.2f ms (%.0f FPS)   GPU %.2f ms", average, average > 0 ? 1000.0f / average : 0.0f,
                state.gpuFrameMs);
    ImGui::PlotLines("##frametimes", frameTimes_.data(), static_cast<int>(frameTimes_.size()),
                     static_cast<int>(frameTimeCursor_), nullptr, 0.0f, 33.3f, {-1, 50});
    ImGui::Checkbox("VSync", &state.settings.vsync);
    ImGui::SameLine();
    if (ImGui::Button("Screenshot (F12)"))
        state.takeScreenshot();
}

void DevUI::renderingPanel(DevModeState& state) {
    gfx::RenderSettings& s = state.settings;

    if (ImGui::CollapsingHeader("Shaders", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Hot reload on save", &state.autoReloadShaders);
        ImGui::SameLine();
        if (ImGui::Button("Reload now"))
            state.reloadShaders();
        if (state.shaderError.empty()) {
            ImGui::TextColored({0.5f, 0.9f, 0.5f, 1.0f}, "Shaders OK");
        } else {
            ImGui::TextColored({1.0f, 0.45f, 0.4f, 1.0f}, "Compile error (old shaders still active):");
            ImGui::TextWrapped("%s", state.shaderError.c_str());
        }
    }

    if (ImGui::CollapsingHeader("Look", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* styles[] = {"Soft", "Toon", "Lambert"};
        int style = static_cast<int>(s.shadingStyle);
        if (ImGui::Combo("Shading", &style, styles, IM_ARRAYSIZE(styles)))
            s.shadingStyle = static_cast<gfx::ShadingStyle>(style);

        const char* views[] = {"Lit", "Normals", "Distance"};
        int view = static_cast<int>(s.debugView);
        if (ImGui::Combo("Debug view", &view, views, IM_ARRAYSIZE(views)))
            s.debugView = static_cast<gfx::DebugView>(view);
        ImGui::Checkbox("Wireframe", &s.wireframe);

        const char* tonemappers[] = {"None", "ACES", "Reinhard"};
        int tonemapper = static_cast<int>(s.tonemapper);
        if (ImGui::Combo("Tonemapper", &tonemapper, tonemappers, IM_ARRAYSIZE(tonemappers)))
            s.tonemapper = static_cast<gfx::Tonemapper>(tonemapper);
        ImGui::SliderFloat("Exposure", &s.exposure, 0.1f, 4.0f);
    }

    if (ImGui::CollapsingHeader("Sky & sun", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Zenith", glm::value_ptr(s.skyZenith));
        ImGui::ColorEdit3("Horizon", glm::value_ptr(s.skyHorizon));
        ImGui::ColorEdit3("Ground", glm::value_ptr(s.groundColor));
        ImGui::SliderFloat("Sun azimuth", &s.sunAzimuthDegrees, -180.0f, 180.0f);
        ImGui::SliderFloat("Sun elevation", &s.sunElevationDegrees, -10.0f, 90.0f);
        ImGui::ColorEdit3("Sun color", glm::value_ptr(s.sunColor));
        ImGui::SliderFloat("Sun intensity", &s.sunIntensity, 0.0f, 10.0f);
        ImGui::SliderFloat("Fog density", &s.fogDensity, 0.0f, 0.05f, "%.4f", ImGuiSliderFlags_Logarithmic);
    }

    if (ImGui::Button("Reset look to defaults"))
        s = gfx::RenderSettings{.vsync = s.vsync};
}

void DevUI::cameraPanel(DevModeState& state) {
    if (!ImGui::CollapsingHeader("Free camera (Tab)"))
        return;
    FlyCamera& c = state.camera;
    ImGui::TextDisabled("Right mouse to look, WASD + Q/E to fly, Shift = fast");
    ImGui::DragFloat3("Position", glm::value_ptr(c.position), 0.1f);
    ImGui::SliderFloat("FOV", &c.fovDegrees, 30.0f, 120.0f);
    ImGui::SliderFloat("Speed", &c.moveSpeed, 1.0f, 100.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
}

} // namespace grphx
