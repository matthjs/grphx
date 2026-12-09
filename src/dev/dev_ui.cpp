#include "dev/dev_ui.hpp"

#include "scene/camera.hpp"

#include <SDL3/SDL.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <format>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace grphx
{

DevUI::DevUI(
    SDL_Window *window, gfx::Context &context, VkFormat colorFormat, uint32_t swapchainImageCount) :
    d_window(window),
    d_colorFormat(colorFormat),
    d_hardware(context)
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.IniFilename = "imgui.ini";
    updateScale();

    ImGui_ImplSDL3_InitForVulkan(window);

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_4;
    info.Instance = context.instance();
    info.PhysicalDevice = context.physicalDevice();
    info.Device = context.device();
    info.QueueFamily = context.graphicsQueueFamily();
    info.Queue = context.graphicsQueue();
    info.DescriptorPoolSize = 64; // let the backend own its (small) descriptor pool
    info.MinImageCount = 2;
    info.ImageCount = std::max(2u, swapchainImageCount);
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &d_colorFormat};
    ImGui_ImplVulkan_Init(&info);
}

DevUI::~DevUI()
{
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
}

void DevUI::processEvent(SDL_Event const &event)
{
    if (event.type == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED)
        updateScale();
    ImGui_ImplSDL3_ProcessEvent(&event);
}

// The content scale is the OS's UI scaling (Windows display scaling). On macOS it stays 1: there
// Retina is handled by the framebuffer scale, so this would scale twice.
void DevUI::updateScale()
{
    float const scale = SDL_GetDisplayContentScale(SDL_GetDisplayForWindow(d_window));
    d_scale = scale > 0.0f ? scale : 1.0f; // 0 when SDL can't tell
    ImGuiStyle style;
    ImGui::StyleColorsDark(&style);
    style.ScaleAllSizes(d_scale);
    style.FontScaleDpi = d_scale;
    ImGui::GetStyle() = style;
}

bool DevUI::wantsMouse() const
{
    return d_visible and ImGui::GetIO().WantCaptureMouse;
}

bool DevUI::wantsKeyboard() const
{
    return d_visible and ImGui::GetIO().WantCaptureKeyboard;
}

void DevUI::build(DevModeState &state)
{
    // Once the display reports presentation times, plot those instead of the loop's intervals.
    if (state.presentedTiming != d_presentedTiming)
    {
        d_presentedTiming = state.presentedTiming;
        d_presentedFrames = state.presentedFrames;
        d_frameTimes = {};
        d_frameTimeCount = 0;
        d_frameTimeCursor = 0;
    }
    bool const presented = state.presentedTiming and state.presentedFrames != d_presentedFrames;
    if (presented)
        d_presentedFrames = state.presentedFrames;
    if (presented or not state.presentedTiming)
    {
        d_frameTimes[d_frameTimeCursor] = presented ? state.presentedFrameMs : state.frameMs;
        d_frameTimeCursor = (d_frameTimeCursor + 1) % d_frameTimes.size();
        d_frameTimeCount = std::min(d_frameTimeCount + 1, d_frameTimes.size());
    }

    d_hasFrame = true;
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    noticeOverlay();
    crosshairOverlay();
    if (state.gameOverlay)
        state.gameOverlay();

    if (not d_visible)
    {
        if (*state.controlsHint != '\0') // a small hint in the corner, unless disabled
        {
            float const margin = 12.0f * d_scale;
            ImGui::SetNextWindowPos(
                {margin, ImGui::GetIO().DisplaySize.y - margin}, ImGuiCond_Always, {0, 1});
            ImGui::SetNextWindowBgAlpha(0.35f);
            ImGui::Begin(
                "##hint",
                nullptr,
                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
            ImGui::TextUnformatted(state.controlsHint);
            ImGui::End();
        }
        if (d_fpsVisible)
            fpsOverlay(state);
        ImGui::Render();
        return;
    }

    ImGui::SetNextWindowPos({12.0f * d_scale, 12.0f * d_scale}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({360.0f * d_scale, 0}, ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Dev mode (F1)"))
    {
        frameStatsPanel(state);
        if (state.gamePanels)
            state.gamePanels();
        renderingPanel(state);
        cameraPanel(state);
    }
    ImGui::End();

    ImGui::Render();
}

void DevUI::record(VkCommandBuffer cmd) const
{
    if (d_hasFrame)
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
}

void DevUI::notify(std::string text)
{
    d_notice = std::move(text);
    d_noticeSeconds = 1.5f;
}

// A small ring with a dot in the middle of the screen, where the ball gun aims.
void DevUI::crosshairOverlay() const
{
    if (not d_crosshairVisible)
        return;
    ImVec2 const size = ImGui::GetIO().DisplaySize;
    ImVec2 const center{size.x * 0.5f, size.y * 0.5f};
    ImDrawList *draw = ImGui::GetForegroundDrawList();
    float const s = d_scale;
    draw->AddCircle(center, 9.0f * s, IM_COL32(0, 0, 0, 110), 24, 3.5f * s);
    draw->AddCircle(center, 9.0f * s, IM_COL32(255, 255, 255, 230), 24, 1.5f * s);
    draw->AddCircleFilled(center, 2.0f * s, IM_COL32(255, 255, 255, 230));
}

void DevUI::noticeOverlay()
{
    if (d_noticeSeconds <= 0.0f)
        return;
    d_noticeSeconds -= ImGui::GetIO().DeltaTime;
    ImGui::SetNextWindowPos(
        {ImGui::GetIO().DisplaySize.x * 0.5f, 24.0f * d_scale}, ImGuiCond_Always, {0.5f, 0});
    ImGui::SetNextWindowBgAlpha(0.6f * std::clamp(d_noticeSeconds / 0.3f, 0.0f, 1.0f)); // fades out
    ImGui::Begin(
        "##notice",
        nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
    ImGui::TextUnformatted(d_notice.c_str());
    ImGui::End();
}

void DevUI::fpsOverlay(DevModeState const &state)
{
    float const margin = 12.0f * d_scale;
    float const displayWidth = ImGui::GetIO().DisplaySize.x;
    ImGui::SetNextWindowPos({displayWidth - margin, margin}, ImGuiCond_Always, {1, 0});
    float const width = std::clamp(displayWidth - 2.0f * margin, 1.0f, 360.0f * d_scale);
    ImGui::SetNextWindowSize({width, 0}, ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.5f);
    ImGui::Begin(
        "##fps",
        nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoNav);
    frameTimings(state);
    ImGui::End();
}

void DevUI::frameStatsPanel(DevModeState &state)
{
    if (not ImGui::CollapsingHeader("Performance", ImGuiTreeNodeFlags_DefaultOpen))
        return;
    frameTimings(state);
    renderGraphPanel(state);
    ImGui::Checkbox("VSync", &state.settings.vsync);
    ImGui::SameLine();
    if (ImGui::Button("Screenshot (F12)"))
        state.takeScreenshot();
}

static void resolutionText(DevModeState const &state)
{
    ImGui::TextWrapped(
        "Render %u x %u  |  Target %u x %u",
        state.renderExtent.width,
        state.renderExtent.height,
        state.windowExtent.width,
        state.windowExtent.height);
}

static std::string readout(std::optional<double> value, char const *unit)
{
    return value ? std::format("{:.0f}{}", *value, unit) : "n/a";
}

static void processorText(char const *name, ProcessorStats const &stats)
{
    // macOS has no public temperature or power counters, so only the load is shown there.
    std::string line = std::format("{}  Load {}", name, readout(stats.load, "%"));
    if (stats.temperature)
        line += std::format("  |  Temp {:.0f} °C", *stats.temperature);
    if (stats.watts)
        line += std::format("  |  Power {:.0f} W", *stats.watts);
    ImGui::TextWrapped("%s", line.c_str());
}

static void hardwareText(HardwareSample const &sample)
{
    processorText("CPU (system)", sample.cpu);
    processorText("GPU (system)", sample.gpu);
    constexpr double kBytesPerGib = 1073741824.0;
    char const *ramLabel = sample.deviceMemory.unified ? "Shared RAM" : "RAM";
    if (sample.ramTotal != 0)
        ImGui::TextWrapped(
            "%s  %.1f / %.1f GiB",
            ramLabel,
            static_cast<double>(sample.ramUsed) / kBytesPerGib,
            static_cast<double>(sample.ramTotal) / kBytesPerGib);
    else
        ImGui::TextWrapped("%s  n/a", ramLabel);

    gfx::DeviceMemoryStats const &memory = sample.deviceMemory;
    if (memory.budget != 0)
        ImGui::TextWrapped(
            "VRAM  %.1f / %.1f GiB budget",
            static_cast<double>(memory.usage) / kBytesPerGib,
            static_cast<double>(memory.budget) / kBytesPerGib);
    else if (memory.allocated != 0)
        ImGui::TextWrapped(
            "%s  %.1f GiB allocated",
            memory.unified ? "Game Vulkan memory (shared)" : "Game VRAM",
            static_cast<double>(memory.allocated) / kBytesPerGib);
}

// Frame history, hardware readings and GPU timings for the individual render passes.
void DevUI::frameTimings(DevModeState const &state)
{
    float const samples = static_cast<float>(std::max<size_t>(d_frameTimeCount, 1));
    float const average = std::accumulate(d_frameTimes.begin(), d_frameTimes.end(), 0.0f) / samples;
    ImGui::TextWrapped("%s", state.gpuName.c_str());
    ImGui::TextWrapped("Frame %.2f ms (%.0f FPS)", average, average > 0 ? 1000.0f / average : 0.0f);
    // Vulkan pass time only: MetalFX runs outside Vulkan, on its own Metal command buffer.
    char const *metalFx =
        state.settings.antiAliasing == gfx::AntiAliasing::MetalFx ? " (+ MetalFX)" : "";
    ImGui::TextWrapped(
        "Game CPU %.2f ms   Vulkan GPU %.2f ms (%.0f%% of frame)%s",
        static_cast<double>(state.gameCpuMs),
        static_cast<double>(state.gpuFrameMs),
        average > 0 ? 100.0f * state.gpuFrameMs / average : 0.0f,
        metalFx);
    int const plotted = static_cast<int>(d_frameTimeCount);
    int const offset =
        d_frameTimeCount == d_frameTimes.size() ? static_cast<int>(d_frameTimeCursor) : 0;
    ImGui::PlotLines(
        "##frametimes",
        d_frameTimes.data(),
        plotted,
        offset,
        nullptr,
        0.0f,
        33.3f,
        {-1, 50.0f * d_scale});
    if (state.renderExtent.width != state.windowExtent.width or
        state.renderExtent.height != state.windowExtent.height)
        resolutionText(state);
    hardwareText(d_hardware.poll());
    ImGui::Spacing();
    for (gfx::PassTiming const &pass : state.passTimings)
        ImGui::TextWrapped(
            "%s  %.3f ms%s", pass.name, pass.milliseconds, pass.async ? "  (async)" : "");
}

// The render graph's switches, and what it did last frame (see gfx/render_graph.hpp).
void DevUI::renderGraphPanel(DevModeState &state)
{
    if (not state.graph or not ImGui::TreeNode("Render graph"))
        return;
    gfx::RenderGraph &graph = *state.graph;
    gfx::RenderGraphOptions &options = graph.options();
    ImGui::BeginDisabled(not graph.hasAsyncQueue());
    ImGui::Checkbox("Async compute", &options.asyncCompute);
    ImGui::EndDisabled();
    if (not graph.hasAsyncQueue())
        ImGui::TextDisabled("(no second queue on this GPU)");
    ImGui::Checkbox("Cull unused passes", &options.cullPasses);
    ImGui::Checkbox("Full barriers (debug)", &options.fullBarriers);
    ImGui::Checkbox("Share memory between transient images", &options.aliasing);
    ImGui::Text(
        "Transient images: %.0f MB (%.0f MB unshared)",
        state.transientMb,
        state.transientUnsharedMb);
    ImGui::Text(
        "Image layouts: %s", graph.unifiedLayouts() ? "unified (GENERAL)" : "tracked per use");
    gfx::RenderGraphStats const &stats = graph.stats();
    ImGui::Text(
        "%u passes (%u async, %u culled), %u submits",
        stats.passes,
        stats.asyncPasses,
        stats.culled,
        stats.submits);
    ImGui::Text(
        "%u barriers, %u image/buffer barriers, %u queue transfers",
        stats.barriers,
        stats.imageBarriers,
        stats.queueTransfers);
    ImGui::TreePop();
}

void DevUI::renderingPanel(DevModeState &state)
{
    gfx::RenderSettings &s = state.settings;

    if (ImGui::CollapsingHeader("Shaders", ImGuiTreeNodeFlags_DefaultOpen))
    {
        ImGui::Checkbox("Hot reload on save", &state.autoReloadShaders);
        ImGui::SameLine();
        if (ImGui::Button("Reload now"))
            state.reloadShaders();
        if (state.shadersCompiling)
            ImGui::TextColored({0.9f, 0.8f, 0.4f, 1.0f}, "Compiling in the background...");
        else if (state.shaderError.empty())
            ImGui::TextColored({0.5f, 0.9f, 0.5f, 1.0f}, "Shaders OK");
        else
        {
            ImGui::TextColored(
                {1.0f, 0.45f, 0.4f, 1.0f}, "Compile error (old shaders still active):");
            ImGui::TextWrapped("%s", state.shaderError.c_str());
        }
    }

    if (ImGui::CollapsingHeader("Look", ImGuiTreeNodeFlags_DefaultOpen))
    {
        auto const &styles = gfx::kShadingStyleNames;
        auto const styleCount = static_cast<int>(styles.size());
        int style = static_cast<int>(s.shadingStyle);
        if (ImGui::Combo("Shading (F3)", &style, styles.data(), styleCount))
            s.shadingStyle = static_cast<gfx::ShadingStyle>(style);
        ImGui::Checkbox("Characters match", &s.charactersMatchShading);
        ImGui::BeginDisabled(s.charactersMatchShading);
        // Retro is the whole frame, not a style for characters alone: leave it out here.
        int characterStyle = static_cast<int>(s.characterShadingStyle);
        if (ImGui::Combo("Character shading", &characterStyle, styles.data(), styleCount - 1))
            s.characterShadingStyle = static_cast<gfx::ShadingStyle>(characterStyle);
        ImGui::EndDisabled();
        if (s.shadingStyle == gfx::ShadingStyle::Retro)
        {
            ImGui::TextDisabled("Retro: 90s fixed-function look; ignores debug views,");
            ImGui::TextDisabled("shadows, AO, exposure, bloom and tonemapping");
            ImGui::SliderFloat("Retro ambient", &s.retroAmbient, 0.0f, 1.0f);
            ImGui::SliderFloat("Retro fog start", &s.retroFogStart, 0.0f, 500.0f, "%.0f m");
            ImGui::SliderFloat("Retro fog end", &s.retroFogEnd, 10.0f, 2000.0f, "%.0f m");
            ImGui::Checkbox("16-bit dithering", &s.retroDithering);
        }
        ImGui::Checkbox("Sky irradiance (SH)", &s.skyIrradiance);
        ImGui::SameLine();
        ImGui::Checkbox("Sky reflections", &s.skyReflections);
        ImGui::Checkbox("EON diffuse (PBR)", &s.eonDiffuse);

        char const *views[] = {
            "Lit",
            "Normals",
            "Distance",
            "Shadows",
            "Ambient occlusion",
            "Cloud shadows",
            "White furnace",
            "Bounce light",
            "Motion vectors"};
        int view = static_cast<int>(s.debugView);
        if (ImGui::Combo("Debug view", &view, views, IM_ARRAYSIZE(views)))
            s.debugView = static_cast<gfx::DebugView>(view);
        ImGui::Checkbox("Wireframe", &s.wireframe);

        char const *tonemappers[] = {"None", "ACES", "Reinhard", "AgX"};
        int tonemapper = static_cast<int>(s.tonemapper);
        if (ImGui::Combo("Tonemapper", &tonemapper, tonemappers, IM_ARRAYSIZE(tonemappers)))
            s.tonemapper = static_cast<gfx::Tonemapper>(tonemapper);
        ImGui::Checkbox("Auto exposure", &s.autoExposure);
        ImGui::SameLine();
        ImGui::TextDisabled("EV100 %.1f (meter %.1f)", state.ev100, state.meteredEv100);
        ImGui::SliderFloat(
            "Exposure compensation", &s.exposureCompensation, -4.0f, 4.0f, "%.1f EV");
        if (s.autoExposure)
        {
            ImGui::SliderFloat("Min EV100", &s.minEv100, 0.0f, 24.0f, "%.1f");
            ImGui::SliderFloat("Max EV100", &s.maxEv100, 0.0f, 24.0f, "%.1f");
            ImGui::SliderFloat("Adaptation speed", &s.adaptationSpeed, 0.1f, 10.0f);
        }
        else
        {
            ImGui::SliderFloat("EV100", &s.manualEv100, 0.0f, 24.0f, "%.1f");
            ImGui::SetItemTooltip("Before compensation. Sunny day: 15, overcast: 12, indoors: 8");
        }
        ImGui::SliderFloat("Saturation", &s.saturation, 0.0f, 2.0f);
    }

    if (ImGui::CollapsingHeader("Sky & sun", ImGuiTreeNodeFlags_DefaultOpen))
    {
        ImGui::SliderFloat("Stylization", &s.stylization, 0.0f, 1.0f);
        ImGui::SetItemTooltip("0 = realistic sky and clouds, 1 = anime");
        ImGui::SliderFloat("Sky brightness", &s.skyBrightness, 1.0f, 30.0f);
        ImGui::SliderFloat("Sky saturation", &s.skySaturation, 0.0f, 2.0f);
        ImGui::ColorEdit3("Ground", glm::value_ptr(s.groundColor));
        ImGui::SliderFloat("Sun azimuth", &s.sunAzimuthDegrees, -180.0f, 180.0f);
        ImGui::SliderFloat("Sun elevation", &s.sunElevationDegrees, -10.0f, 90.0f);
        ImGui::ColorEdit3("Sun color", glm::value_ptr(s.sunColor));
        ImGui::SliderFloat(
            "Sun illuminance",
            &s.sunIlluminance,
            1000.0f,
            200000.0f,
            "%.0f lux",
            ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Sky light", &s.skyLightIntensity, 0.0f, 2.0f);
        ImGui::SliderFloat(
            "Fog density", &s.fogDensity, 0.0f, 0.05f, "%.4f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Fog height falloff", &s.fogHeightFalloff, 0.0f, 0.2f);
        ImGui::SliderFloat("Cloud coverage", &s.cloudCoverage, 0.0f, 1.0f);
        ImGui::SliderFloat("Cloud altitude", &s.cloudAltitude, 300.0f, 4000.0f);
        ImGui::SliderFloat("Cloud thickness", &s.cloudThickness, 200.0f, 4000.0f);
        ImGui::SliderFloat("Cloud density", &s.cloudDensity, 0.1f, 3.0f);
        ImGui::SliderFloat("Cloud speed", &s.cloudSpeed, 0.0f, 5.0f);
        ImGui::SliderFloat("Cloud shadows", &s.cloudShadows, 0.0f, 1.0f);
    }

    if (ImGui::CollapsingHeader("Shadows, AO & grass", ImGuiTreeNodeFlags_DefaultOpen))
    {
        ImGui::Checkbox("Shadows", &s.shadows);
        ImGui::SliderFloat("Shadow distance", &s.shadowDistance, 20.0f, 400.0f);
        ImGui::SliderFloat("Shadow softness", &s.shadowSoftness, 0.0f, 4.0f);
        ImGui::Checkbox("Character shadow map", &s.characterShadows);
        char const *depths[] = {"32-bit float", "16-bit"};
        int depth = static_cast<int>(s.shadowDepth);
        if (ImGui::Combo("Shadow depth", &depth, depths, IM_ARRAYSIZE(depths)))
            s.shadowDepth = static_cast<gfx::ShadowDepth>(depth);
        ImGui::Checkbox("Stagger far cascades", &s.staggeredCascades);
        ImGui::SliderFloat(
            "Character shadow softness", &s.characterShadowSoftness, 0.0f, 0.03f, "%.3f m");
        ImGui::Checkbox("Ambient occlusion", &s.ambientOcclusion);
        char const *aoMethods[] = {"SSAO", "Visibility bitmask"};
        int aoMethod = static_cast<int>(s.aoMethod);
        if (ImGui::Combo("AO method", &aoMethod, aoMethods, IM_ARRAYSIZE(aoMethods)))
            s.aoMethod = static_cast<gfx::AoMethod>(aoMethod);
        ImGui::SliderFloat("AO radius", &s.aoRadius, 0.1f, 3.0f);
        ImGui::SliderFloat("AO strength", &s.aoStrength, 0.0f, 2.0f);
        if (s.aoMethod == gfx::AoMethod::VisibilityBitmask)
        {
            ImGui::SliderFloat("AO thickness", &s.aoThickness, 0.05f, 2.0f);
            ImGui::SetItemTooltip(
                "How deep surfaces are assumed to be behind what the depth "
                "buffer shows");
            ImGui::SliderFloat("Bounce light", &s.bounceLight, 0.0f, 2.0f);
        }
        ImGui::Checkbox("Grass", &s.grass);
        ImGui::SliderFloat("Grass density", &s.grassDensity, 0.1f, 2.0f);
        ImGui::SliderFloat("Grass height", &s.grassHeight, 0.05f, 1.5f);
        ImGui::SliderFloat("Wind", &s.windStrength, 0.0f, 3.0f);
        ImGui::SliderFloat("Flowers", &s.flowerDensity, 0.0f, 0.3f);
    }

    if (ImGui::CollapsingHeader("Water", ImGuiTreeNodeFlags_DefaultOpen))
    {
        ImGui::Checkbox("Water", &s.water);
        ImGui::SameLine();
        ImGui::Checkbox("Reflections", &s.waterReflections);
        ImGui::SliderFloat("Wind speed", &s.windSpeed, 0.5f, 20.0f, "%.1f m/s");
        ImGui::SliderFloat("Wind direction", &s.windDirectionDegrees, -180.0f, 180.0f, "%.0f deg");
        ImGui::SliderFloat(
            "Fetch", &s.waveFetch, 10.0f, 100000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        ImGui::SetItemTooltip("Distance the wind has blown over open water: longer, bigger waves");
        ImGui::SliderFloat("Choppiness", &s.waveChoppiness, 0.0f, 2.0f);
        ImGui::SliderFloat("Foam", &s.waterFoam, 0.0f, 2.0f);
        ImGui::SliderFloat("Refraction", &s.refraction, 0.0f, 0.15f);
        ImGui::ColorEdit3("Absorption /m", &s.waterAbsorption.x, ImGuiColorEditFlags_Float);
        ImGui::ColorEdit3("Scattering /m", &s.waterScattering.x, ImGuiColorEditFlags_Float);
    }

    if (ImGui::CollapsingHeader("Anti-aliasing", ImGuiTreeNodeFlags_DefaultOpen))
    {
        char const *methods[] = {"Off", "TAA", "DLSS", "MetalFX"};
        int method = static_cast<int>(s.antiAliasing);
        if (ImGui::Combo("Method", &method, methods, IM_ARRAYSIZE(methods)))
        {
            s.antiAliasing = static_cast<gfx::AntiAliasing>(method);
            // MetalFX only saves time when it upscales: start it at Quality, the others at the
            // window's size.
            s.renderScale =
                s.antiAliasing == gfx::AntiAliasing::MetalFx ? gfx::kMetalFxScales[1] : 1.0f;
        }
        bool const dlss = s.antiAliasing == gfx::AntiAliasing::Dlss;
        bool const metalFx = s.antiAliasing == gfx::AntiAliasing::MetalFx;
        if (s.antiAliasing == gfx::AntiAliasing::Taa)
        {
            char const *clippings[] = {"Box (variance)", "k-DOP (22)"};
            int clipping = static_cast<int>(s.taaClipping);
            if (ImGui::Combo("History clipping", &clipping, clippings, IM_ARRAYSIZE(clippings)))
                s.taaClipping = static_cast<gfx::TaaClipping>(clipping);
            ImGui::SetItemTooltip(
                "How old frames that no longer fit are rejected: the k-DOP fits "
                "the colours around a pixel tighter, so less ghosting");
        }
        if (dlss)
            dlssControls(state);
        if (metalFx)
            metalFxControls(state);
        if (s.shadingStyle == gfx::ShadingStyle::Retro)
            ImGui::TextDisabled("Retro keeps its aliased edges");
        ImGui::BeginDisabled(dlss and state.dlssAvailable); // DLSS picks its own render size
        ImGui::SliderFloat("Render scale", &s.renderScale, 0.25f, 1.0f, "%.2f");
        ImGui::SetItemTooltip(
            "The scene renders at this share of the window's width and height, "
            "then is stretched to fit");
        ImGui::EndDisabled();
        resolutionText(state);
    }

    if (ImGui::CollapsingHeader("Post-processing", ImGuiTreeNodeFlags_DefaultOpen))
    {
        ImGui::Checkbox("Bloom", &s.bloom);
        ImGui::SliderFloat("Bloom intensity", &s.bloomIntensity, 0.0f, 0.3f);
        ImGui::SliderFloat("Warmth", &s.warmth, -0.5f, 0.5f);
        ImGui::SliderFloat("Shadow lift", &s.shadowLift, 0.0f, 0.15f);
        ImGui::SliderFloat("Vignette", &s.vignette, 0.0f, 1.0f);
    }

    if (ImGui::Button("Reset look to defaults"))
        s = gfx::RenderSettings{.vsync = s.vsync};
}

// DLSS's mode and network, or why this machine has no DLSS.
void DevUI::dlssControls(DevModeState &state)
{
    gfx::RenderSettings &s = state.settings;
    ImGui::TextDisabled("DLSS: %s", state.dlssStatus);
    if (not state.dlssAvailable)
    {
        ImGui::TextDisabled("Using TAA");
        return;
    }
    auto const &modes = gfx::kDlssModeNames;
    int mode = static_cast<int>(s.dlssMode);
    if (ImGui::Combo("DLSS mode", &mode, modes.data(), static_cast<int>(modes.size())))
        s.dlssMode = static_cast<gfx::DlssMode>(mode);
    ImGui::SetItemTooltip(
        "DLAA renders at the window's size; the others render smaller and "
        "upscale");
    auto const &presets = gfx::kDlssPresetNames;
    int preset = static_cast<int>(s.dlssPreset);
    if (ImGui::Combo("DLSS preset", &preset, presets.data(), static_cast<int>(presets.size())))
        s.dlssPreset = static_cast<gfx::DlssPreset>(preset);
    ImGui::SetItemTooltip(
        "The network. Recommended: NVIDIA's pick per mode (K for DLAA to "
        "Balanced, M for Performance, L for Ultra Performance). J is K with a "
        "little less ghosting and more flicker; L and M are DLSS 4.5's");
}

// MetalFX's mode, or why this machine has no MetalFX.
void DevUI::metalFxControls(DevModeState &state)
{
    gfx::RenderSettings &s = state.settings;
    ImGui::TextDisabled("MetalFX: %s", state.metalFxStatus);
    if (not state.metalFxAvailable)
    {
        ImGui::TextDisabled("Using TAA");
        return;
    }
    auto const &modes = gfx::kMetalFxModeNames;
    int mode = static_cast<int>(s.metalFxMode);
    if (ImGui::Combo("MetalFX mode", &mode, modes.data(), static_cast<int>(modes.size())))
        s.metalFxMode = static_cast<gfx::MetalFxMode>(mode);
    ImGui::SetItemTooltip(
        "Temporal reconstructs from motion vectors and jitter, like TAA and DLSS; spatial only "
        "upscales the current frame. The render scale sets the input size.");
    // The render scale as a preset; Custom when the slider was moved off them.
    auto const preset = std::ranges::find(gfx::kMetalFxScales, s.renderScale);
    int quality = static_cast<int>(preset - gfx::kMetalFxScales.begin());
    if (ImGui::Combo(
            "MetalFX quality", &quality, "Native\0Quality\0Balanced\0Performance\0Custom\0") and
        static_cast<size_t>(quality) < gfx::kMetalFxScales.size())
        s.renderScale = gfx::kMetalFxScales[static_cast<size_t>(quality)];
    ImGui::SetItemTooltip(
        "Native renders at the window's size (anti-aliasing only, slower than TAA); the others "
        "render smaller and upscale, which is where MetalFX saves time");
}

void DevUI::cameraPanel(DevModeState &state)
{
    if (not ImGui::CollapsingHeader("Free camera (Tab)"))
        return;
    FlyCamera &c = state.camera;
    ImGui::TextDisabled("Right mouse to look, WASD + Q/E to fly, Shift = fast");
    ImGui::DragFloat3("Position", glm::value_ptr(c.position), 0.1f);
    ImGui::SliderFloat("FOV", &c.fovDegrees, 30.0f, 120.0f);
    ImGui::SliderFloat("Speed", &c.moveSpeed, 1.0f, 100.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
}

} // namespace grphx
