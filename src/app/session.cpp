#include "app/session.hpp"

#include "anim/model_overrides.hpp"
#include "anim/vrm.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/smoothing.hpp"

#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <ctime>
#endif

namespace grphx
{

namespace
{

constexpr float kCharacterHeight = 1.8f;   // the mannequin's; contact sheets frame this much
constexpr float kModelHeight = 1.6f;       // characters from model files are fitted to this
constexpr uint64_t kModelSheetWarmup = 90; // frames the loaded character stands first
constexpr double kPhysicsStep = 1.0 / 60.0;
constexpr double kMaxCatchUp = 3.0 * kPhysicsStep;

// Arriving somewhere, the view comes down from above onto the player.
constexpr float kDropIn = 12.0f;

constexpr char const *kControlsHint =
    "WASD move  |  Shift sprint  |  Ctrl / C slide  |  Space jump, again in the air: double jump\n"
    "Mouse look  |  Alt + mouse: pan the camera (middle click resets)\n"
    "Wheel zoom  |  V first person  |  R respawn  |  Tab free camera  |  Hold B: emotes  |  "
    "L levels\n"
    "F1 / Esc dev mode  |  F2 FPS  |  F3 shading  |  F4 vs. Lambert  |  F5 ball gun (hold left "
    "mouse)\nF11 fullscreen  |  F12 screenshot";

constexpr float kGunInterval = 0.2f; // seconds between balls while firing
constexpr float kGunSpeed = 30.0f;   // m/s
constexpr float kSunEase = 0.35f;    // 1/s: a level's sun moves to its new place over seconds

// Fires a ball through the middle of the screen. It starts on the camera's line of sight just
// past the player (so the player doesn't block it), or just in front of a free camera.
void shootBall(World &world, CameraView const &camera, glm::vec3 player, bool behindPlayer)
{
    glm::vec3 const forward = -glm::vec3(glm::inverse(camera.view)[2]);
    float distance = 1.5f;
    if (behindPlayer)
    {
        glm::vec3 const chest = player + glm::vec3(0.0f, 1.3f, 0.0f);
        distance = std::max(glm::dot(chest - camera.position, forward) + 1.3f, 1.5f);
    }
    world.shootBall(camera.position + forward * distance, forward * kGunSpeed);
}

// Platform switch: macOS trackpads scroll with two fingers, which we use to turn the camera.
#ifdef __APPLE__
constexpr bool kTrackpadLook = true;
#else
constexpr bool kTrackpadLook = false;
#endif
constexpr float kTrackpadLookScale = 10.0f; // SDL scales trackpad scrolling by 0.1: back to points
constexpr uint64_t kTrackpadGestureNs = 300'000'000; // events this close belong to one gesture

// Trackpads scroll in fractional steps, mouse wheels in whole notches. A trackpad gesture can
// contain a whole step too, so events shortly after a fractional one count as trackpad as well.
bool isTrackpadScroll(uint64_t &lastTrackpadScroll, SDL_MouseWheelEvent const &wheel)
{
    if (not kTrackpadLook)
        return false;
    bool const fractional = wheel.x != std::trunc(wheel.x) or wheel.y != std::trunc(wheel.y);
    if (not fractional and wheel.timestamp - lastTrackpadScroll > kTrackpadGestureNs)
        return false;
    lastTrackpadScroll = wheel.timestamp;
    return true;
}

// Where the head bone of a character drawn with `modelMatrix` and skinned with `joints` is, for
// framing the face; nothing for models without a head bone among their joints.
std::optional<glm::vec3> headPosition(
    SkinnedModel const &model, std::vector<glm::mat4> const &joints, glm::mat4 const &modelMatrix)
{
    auto const head = model.humanBones.find("head");
    if (head == model.humanBones.end())
        return std::nullopt;
    for (size_t idx = 0; idx != std::min(model.palette.size(), joints.size()); ++idx)
        if (model.palette[idx].node == head->second) // joint = global * inverse bind
            return glm::vec3(
                modelMatrix * joints[idx] * glm::inverse(model.palette[idx].inverseBind)[3]);
    return std::nullopt;
}

// The box around the posed skeleton drawn with `modelMatrix`, for framing a whole-body pose in a
// contact sheet; nothing for a character without joints.
std::optional<std::pair<glm::vec3, glm::vec3>> jointBounds(
    SkinnedModel const &model, std::vector<glm::mat4> const &joints, glm::mat4 const &modelMatrix)
{
    std::optional<std::pair<glm::vec3, glm::vec3>> bounds;
    for (size_t idx = 0; idx != std::min(model.palette.size(), joints.size()); ++idx)
    {
        glm::vec3 const point =
            glm::vec3(modelMatrix * joints[idx] * glm::inverse(model.palette[idx].inverseBind)[3]);
        if (not bounds)
        {
            bounds = std::pair{point, point};
            continue;
        }
        bounds->first = glm::min(bounds->first, point);
        bounds->second = glm::max(bounds->second, point);
    }
    return bounds;
}

std::vector<CharacterOption> findCharacters(gfx::MeshId mannequinMesh)
{
    std::vector<CharacterOption> characters;
    characters.push_back({.name = "Mannequin", .mesh = mannequinMesh});
    std::filesystem::path const assets = paths::assetDirectory();
    for (auto const &[directory, suffix] :
         {std::pair{assets, ""}, std::pair{assets / "private", " (private)"}})
    {
        std::error_code error;
        for (auto const &entry : std::filesystem::directory_iterator(directory, error))
        {
            std::string const extension = entry.path().extension().string();
            if (extension != ".glb" and extension != ".gltf" and extension != ".vrm")
                continue;
            std::string const stem = entry.path().stem().string();
            characters.push_back({.name = stem + suffix, .path = entry.path()});
            for (std::string const &variant : modelVariants(entry.path()))
                characters.push_back(
                    {.name = std::format("{} {}{}", stem, variant, suffix),
                     .path = entry.path(),
                     .variant = variant});
        }
    }
    return characters;
}

// Starts loading a character on a worker thread; the current appearance stays until it is ready.
void requestCharacter(
    CharacterOption &character,
    SkinnedModel const &mannequin,
    bool compressTextures,
    bool paintBindings)
{
    if (character.model or character.pendingModel or character.load.valid() or
        not character.error.empty() or character.path.empty())
        return;
    character.load = std::async(
        std::launch::async,
        [path = character.path,
         variant = character.variant,
         name = character.name,
         &mannequin,
         compressTextures,
         paintBindings] -> std::unique_ptr<CharacterLoadResult>
        {
            auto const start = std::chrono::steady_clock::now();
            auto result = std::make_unique<CharacterLoadResult>();
            std::expected<SkinnedModel, std::string> loaded =
                loadSkinnedModel(path, kModelHeight, compressTextures, variant, paintBindings);
            log::info(
                "Loaded {} in {:.0f} ms{}",
                name,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count(),
                compressTextures ? " (textures BC7)" : "");
            if (not loaded)
            {
                result->error = loaded.error();
                return result;
            }
            std::expected<Retarget, std::string> retarget = Retarget::create(mannequin, *loaded);
            if (not retarget)
            {
                result->error = std::format("Cannot animate {}: {}", name, retarget.error());
                return result;
            }
            result->fit = std::make_unique<EmoteFit>(mannequin, *loaded);
            result->model = std::make_unique<SkinnedModel>(std::move(*loaded));
            result->retarget = std::make_unique<Retarget>(std::move(*retarget));
            return result;
        });
}

// Uploads a ready background load a few textures per frame; the last step uploads the mesh.
UploadState stepCharacterUpload(CharacterOption &character, gfx::Renderer &renderer)
{
    if (character.load.valid())
    {
        if (character.load.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return UploadState::Pending;
        std::unique_ptr<CharacterLoadResult> result = character.load.get();
        if (not result->error.empty())
        {
            character.error = std::move(result->error);
            return UploadState::Failed;
        }
        if (not result->model or not result->retarget or not result->fit)
        {
            character.error = std::format("Cannot load {}", character.name);
            return UploadState::Failed;
        }
        character.pendingModel = std::move(result->model);
        character.pendingRetarget = std::move(result->retarget);
        character.pendingFit = std::move(result->fit);
        character.nextImage = 0;
        character.pendingTextures.clear();
    }
    if (not character.pendingModel)
        return UploadState::Pending;

    constexpr size_t kTexturesPerFrame = 4;
    for (size_t idx = 0;
         idx != kTexturesPerFrame and character.nextImage != character.pendingModel->images.size();
         ++idx)
    {
        character.pendingTextures.push_back(
            renderer.uploadTexture(character.pendingModel->images[character.nextImage]));
        ++character.nextImage;
    }
    if (character.nextImage != character.pendingModel->images.size())
        return UploadState::Pending;

    // Vertices refer to the model's images; point them at the uploaded textures instead.
    for (gfx::SkinnedVertex &vertex : character.pendingModel->mesh.skinnedVertices)
        if (vertex.texcoord.z > 0.0f)
            vertex.texcoord.z = static_cast<float>(
                1 + character.pendingTextures[static_cast<size_t>(vertex.texcoord.z) - 1]);
    auto const uploadStart = std::chrono::steady_clock::now();
    character.mesh = renderer.uploadMesh(character.pendingModel->mesh);
    // Retargeting and the emote fit already measured what they need from it.
    character.pendingModel->mesh = {};
    log::info(
        "Mesh upload: {:.1f} ms",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - uploadStart)
            .count());
    character.pendingModel->images.clear(); // on the GPU now
    character.model = std::move(*character.pendingModel);
    character.retarget = std::move(*character.pendingRetarget);
    character.fit = std::move(*character.pendingFit);
    character.pendingModel.reset();
    character.pendingRetarget.reset();
    character.pendingFit.reset();
    character.pendingTextures.clear();
    return UploadState::Ready;
}

VkExtent2D windowPixelSize(SDL_Window *window)
{
    int width = 0;
    int height = 0;
    SDL_GetWindowSizeInPixels(window, &width, &height);
    return {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

char const *styleName(gfx::RenderSettings const &settings)
{
    return gfx::kShadingStyleNames[static_cast<size_t>(settings.shadingStyle)];
}

std::filesystem::path screenshotPath()
{
    auto const now = std::chrono::system_clock::now();
    return std::format(
        "screenshots/grphx_{:%Y%m%d_%H%M%S}.png", std::chrono::floor<std::chrono::seconds>(now));
}

// The process's CPU time over all threads. Wall-clock time spent waiting (a blocking submit or
// present) is not work and does not count.
double processCpuSeconds()
{
#if defined(_WIN32)
    FILETIME creation{};
    FILETIME exit{};
    FILETIME kernel{};
    FILETIME user{};
    if (not GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user))
        return 0.0;
    auto const ticks = [](FILETIME const &time)
    { return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime; };
    constexpr double kSecondsPerTick = 1e-7;
    return static_cast<double>(ticks(kernel) + ticks(user)) * kSecondsPerTick;
#else
    timespec stamp{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &stamp) != 0)
        return 0.0;
    return static_cast<double>(stamp.tv_sec) + static_cast<double>(stamp.tv_nsec) * 1e-9;
#endif
}

} // namespace

void CpuProfile::start()
{
    d_start = SDL_GetPerformanceCounter();
}

void CpuProfile::stop(Section section)
{
    uint64_t const now = SDL_GetPerformanceCounter();
    d_totals[section] += static_cast<double>(now - d_start) * 1000.0 /
        static_cast<double>(SDL_GetPerformanceFrequency());
    d_start = now;
}

void CpuProfile::addFrame(double ms)
{
    ++d_frames;
    d_totals[Frame] += ms;
    d_worstFrame = std::max(d_worstFrame, ms);
}

void CpuProfile::log() const
{
    char const *names[] = {"player", "physics", "animation", "dev ui", "render", "frame"};
    for (size_t idx = 0; idx != d_totals.size(); ++idx)
        log::info(
            "  cpu {:<10} {:6.3f} ms",
            names[idx],
            d_totals[idx] / static_cast<double>(std::max<uint64_t>(d_frames, 1)));
    log::info("  cpu {:<10} {:6.3f} ms", "worst frame", d_worstFrame);
}

Session::Session(AppOptions const &options, SDL_Window *window) :
    GameLoop(options.fixedTimestep, kPhysicsStep, kMaxCatchUp),
    d_options(options),
    d_window(window),
    d_automated(options.frameLimit or options.contactSheet or options.modelSheet),
    d_startTicks(SDL_GetTicksNS()),
    d_context(window, options.validation, options.syncValidation),
    d_renderer(d_context, windowPixelSize(window), options.vsync, options.offscreen),
    d_devUI(
        window, d_context, d_renderer.swapchain().format(), d_renderer.swapchain().imageCount()),
    d_world(d_renderer, d_physics, options.level),
    d_mannequin(buildMannequin(kCharacterHeight)),
    d_characterMesh(d_renderer.uploadMesh(d_mannequin.model.mesh)),
    d_player(d_physics, d_mannequin.model, d_world.level().spawnPoint()),
    d_windowMode(options.windowMode),
    d_devState{
        .settings = d_settings,
        .camera = d_flyCamera,
        .gpuName = d_context.gpuName(),
        .shaderError = d_renderer.shaderError(),
        .reloadShaders = [this] { d_renderer.requestShaderReload(); },
        .takeScreenshot = [this] { d_screenshotRequested = true; },
        .gamePanels = [this] { buildGamePanels(); },
        .gameOverlay = [this] { drawGameOverlay(); },
        .controlsHint = options.capturePath or options.recordFolder or options.contactSheet or
                options.modelSheet
            ? ""
            : kControlsHint}
{
    d_previousCpuSeconds = processCpuSeconds();
    gfx::RenderGraphOptions &graphOptions = d_renderer.graph().options();
    if (options.asyncCompute)
        graphOptions.asyncCompute = *options.asyncCompute and d_renderer.graph().hasAsyncQueue();
    graphOptions.cullPasses = options.passCulling;
    graphOptions.fullBarriers = options.fullBarriers;
    graphOptions.aliasing = options.aliasing;
    d_devUI.show(options.devModeVisible);
    log::info("Startup: {:.1f} ms", static_cast<double>(SDL_GetTicksNS() - d_startTicks) * 1e-6);

    // --- Game world (its scenery follows on the first frame, with the sun already in place) ---
    d_player.tuning().softTissue = options.softTissue;
    d_player.tuning().garments = options.garments;
    if (options.simpleAnimation)
        d_player.tuning().methods = AnimationMethods::simple();
    // Every emote baked into the mannequin; the wheel offers those not marked hidden.
    std::ranges::copy_if(
        d_mannequin.emotes,
        std::back_inserter(d_wheelEmotes),
        [](Emote const &emote) { return not emote.hidden; });
    d_pendingEmote = options.emote;
    d_characters = findCharacters(d_characterMesh);
    if (options.character)
        for (size_t idx = 0; idx != d_characters.size(); ++idx)
            if (d_characters[idx].name.starts_with(*options.character))
            {
                if (d_characters[idx].model or d_characters[idx].path.empty())
                    applyCharacter(idx);
                else
                {
                    requestCharacter(
                        d_characters[idx],
                        d_mannequin.model,
                        d_renderer.compressedTextures(),
                        options.showBindings);
                    d_requestedCharacter = idx;
                }
                break;
            }

    if (options.startAtLandmark)
        teleportToMarker("landmark", {0.0f, 0.5f, -4.0f});
    if (options.startAtMirror)
        teleportToMarker("landmark", {-3.0f, 0.5f, -1.5f});
    if (options.startAtTestBed)
        teleportToMarker("testBed", {0.0f, 0.5f, -3.5f});
    if (options.startAtParkour)
        teleportToMarker("parkour", glm::vec3(0.0f));
    Terrain const *terrain = d_world.level().terrain();
    if (std::optional<gfx::Lake> const lake = d_world.level().lake(); lake and options.startAtLake)
    {
        // On the north shore, looking south across the water towards the sun and the tea hill.
        glm::vec2 const shore = lake->center + glm::vec2(0.0f, lake->halfSize * 0.95f);
        d_player.teleport({shore.x, terrain->heightAt(shore.x, shore.y) + 0.5f, shore.y});
        d_playerCamera.turn(-d_playerCamera.yawDegrees());
    }
    if (options.cameraDistance)
        d_playerCamera.setDistance(*options.cameraDistance);
    if (options.cameraPitch)
        d_playerCamera.setPitch(*options.cameraPitch);
    if (options.cameraPan)
        d_playerCamera.setPan(*options.cameraPan);

    d_settings.vsync = options.vsync;
    if (options.debugView)
        d_settings.debugView = static_cast<gfx::DebugView>(*options.debugView);
    if (options.shadingStyle)
        d_settings.shadingStyle = static_cast<gfx::ShadingStyle>(
            std::clamp(*options.shadingStyle, 0, static_cast<int>(gfx::ShadingStyle::Count) - 1));
    if (options.sunElevation)
        d_settings.sunElevationDegrees = std::clamp(*options.sunElevation, -10.0f, 90.0f);
    if (options.noGrass)
        d_settings.grass = false;
// The Windows NGX backend reports support after renderer initialization.
#ifdef _WIN32
    if (d_renderer.dlss().available() and not options.renderScale and not options.taaBoxClipping)
        d_settings.antiAliasing = gfx::AntiAliasing::Dlss;
#endif
    if (not options.taa)
        d_settings.antiAliasing = gfx::AntiAliasing::Off;
    if (options.taaBoxClipping)
        d_settings.taaClipping = gfx::TaaClipping::Box;
    if (options.renderScale)
        d_settings.renderScale = std::clamp(*options.renderScale, 0.25f, 1.0f);
#if defined(__APPLE__)
    // On Apple GPUs MetalFX temporal is the default anti-aliasing, unless the command line asks
    // for something else.
    if (d_renderer.metalFx().available() and options.taa and not options.taaBoxClipping and
        not options.renderScale and not options.dlssMode and not options.metalFxMode)
    {
        d_settings.antiAliasing = gfx::AntiAliasing::MetalFx;
        d_settings.metalFxMode = gfx::MetalFxMode::Temporal;
        d_settings.renderScale = gfx::kMetalFxScales[1];
    }
#endif
    if (options.metalFxMode)
    {
        d_settings.antiAliasing = gfx::AntiAliasing::MetalFx;
        d_settings.metalFxMode = static_cast<gfx::MetalFxMode>(*options.metalFxMode);
        if (options.metalFxScale and not options.renderScale)
            d_settings.renderScale = *options.metalFxScale;
    }
    if (options.dlssMode)
    {
        d_settings.antiAliasing = gfx::AntiAliasing::Dlss;
        d_settings.dlssMode = static_cast<gfx::DlssMode>(*options.dlssMode);
    }
    if (options.dlssPreset)
        d_settings.dlssPreset = static_cast<gfx::DlssPreset>(*options.dlssPreset);
    applyWindowMode(d_windowMode);

    // --contact-sheet / --model-sheet: shots are rendered into one image, then the game quits.
    if (options.contactSheet)
        d_contactSheet.emplace(
            *options.contactSheet,
            SheetKind::Emote,
            options.sheetMoments,
            options.sheetAngle,
            options.sheetZoom,
            options.sheetElevation);
    else if (options.modelSheet)
        d_contactSheet.emplace(
            *options.modelSheet,
            SheetKind::Model,
            0,
            0.0f,
            options.sheetZoom,
            options.sheetElevation);

    if (options.frameLog)
    {
        d_frameLog.open(*options.frameLog);
        d_frameLog << "frame,frame_ms,raw_ms,update_ms";
        for (gfx::PassTiming const &step : d_renderer.cpuTimings())
            d_frameLog << ',' << step.name;
        d_frameLog << ",gpu_ms,submit_ms,external_gpu_ms,submit_cpu_ms,occluded\n";
    }

    if (not options.level.empty() and options.level != d_world.index().start)
        travel(options.level);
    if (options.checkpoint)
    {
        d_world.level().reachCheckpoints(static_cast<size_t>(*options.checkpoint));
        restart();
    }
    if (options.cameraYaw)
        d_playerCamera.turn(*options.cameraYaw - d_playerCamera.yawDegrees());
}

Session::~Session()
{
    // The GPU may still be reading the renderer's resources: finish before they are destroyed.
    d_context.waitIdle();
}

FrameResult Session::processInput(FrameTime const &time)
{
    if (not d_running)
        return FrameResult::Quit;
    d_frameStartTicks = SDL_GetTicksNS();
    d_mouseDx = 0.0f;
    d_mouseDy = 0.0f;
    d_jumpPressed = false;

    // --- Events ---
    SDL_Event event;
    while (SDL_PollEvent(&event))
    {
        d_devUI.processEvent(event);
        switch (event.type)
        {
            case SDL_EVENT_QUIT:
                return FrameResult::Quit;
            case SDL_EVENT_KEY_DOWN:
                if (not event.key.repeat)
                    handleKey(event.key);
                break;
            case SDL_EVENT_KEY_UP:
                if (event.key.key == SDLK_B and d_emoteWheel.isOpen())
                    if (std::optional<size_t> const chosen = d_emoteWheel.close())
                        d_player.playEmote(d_emoteWheel.emote(*chosen));
                break;
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (event.button.button == SDL_BUTTON_MIDDLE and not d_devUI.visible())
                    d_playerCamera.resetPan();
                if (event.button.button == SDL_BUTTON_RIGHT and d_devUI.visible() and
                    not d_devUI.wantsMouse())
                    d_mouseLook = true;
                if (event.button.button == SDL_BUTTON_LEFT and d_emoteWheel.isOpen())
                {
                    if (std::optional<size_t> const chosen = d_emoteWheel.close())
                        d_player.playEmote(d_emoteWheel.emote(*chosen));
                }
                else if (
                    event.button.button == SDL_BUTTON_LEFT and d_ballGun and
                    not d_devUI.wantsMouse() and not d_levelMenu.isOpen())
                    d_firing = true;
                break;
            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (event.button.button == SDL_BUTTON_RIGHT)
                    d_mouseLook = false;
                if (event.button.button == SDL_BUTTON_LEFT)
                    d_firing = false;
                break;
            case SDL_EVENT_MOUSE_WHEEL:
                if (d_devUI.wantsMouse() or d_freeCamera)
                    break;
                if (d_emoteWheel.isOpen()) // the wheel turns the emote pages
                {
                    if (event.wheel.y != 0.0f)
                        d_emoteWheel.turnPage(event.wheel.y > 0.0f ? -1 : 1);
                }
                else if (isTrackpadScroll(d_lastTrackpadScroll, event.wheel))
                {
                    // Two-finger swipe turns the camera like moving the mouse would.
                    float const flip =
                        event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1.0f : 1.0f;
                    d_mouseDx += flip * event.wheel.x * kTrackpadLookScale;
                    d_mouseDy -= flip * event.wheel.y * kTrackpadLookScale;
                }
                else
                    d_playerCamera.zoom(event.wheel.y);
                break;
            case SDL_EVENT_PINCH_UPDATE:
                if (not d_devUI.wantsMouse() and not d_freeCamera)
                    d_playerCamera.pinch(event.pinch.scale);
                break;
            case SDL_EVENT_MOUSE_MOTION:
                if (d_mouseCaptured)
                {
                    d_mouseDx += event.motion.xrel;
                    d_mouseDy += event.motion.yrel;
                }
                break;
            default:
                break;
        }
    }

    // Playing: the mouse controls the camera. Dev mode: the mouse is free unless right mouse is
    // held. Automated runs leave the mouse alone: someone may be working meanwhile.
    bool const wantCapture = (not d_devUI.visible() or d_mouseLook) and not d_levelMenu.isOpen() and
        not d_options.autopilot and not d_automated;
    if (wantCapture != d_mouseCaptured)
    {
        SDL_SetWindowRelativeMouseMode(d_window, wantCapture);
        d_mouseCaptured = wantCapture;
    }

    if (SDL_GetWindowFlags(d_window) & SDL_WINDOW_MINIMIZED)
    {
        SDL_WaitEventTimeout(nullptr, 100);
        return FrameResult::Skip;
    }

    d_updateStartTicks = SDL_GetTicksNS();
    float const dt =
        static_cast<float>(std::min(time.seconds, 1.0 / 20.0)); // avoid huge steps after a hitch

    // --- Input ---
    bool const *keys = SDL_GetKeyboardState(nullptr);
    d_input = {};
    if (d_freeCamera)
    {
        d_flyCamera.look(d_mouseDx, d_mouseDy);
        if (not d_devUI.wantsKeyboard())
            d_flyCamera.move(keys, dt);
    }
    else
    {
        if (d_emoteWheel.isOpen()) // the mouse points into the wheel instead of looking
        {
            d_emoteWheel.aim(d_mouseDx, d_mouseDy);
            d_mouseDx = 0.0f;
            d_mouseDy = 0.0f;
        }
        // Alt turns mouse movement into a camera pan instead of looking around.
        bool const panHeld = (keys[SDL_SCANCODE_LALT] or keys[SDL_SCANCODE_RALT]) and
            not d_devUI.visible() and not d_options.autopilot and not d_playerCamera.firstPerson();
        if (panHeld)
            d_playerCamera.pan(d_mouseDx, d_mouseDy);
        else
            d_playerCamera.look(d_mouseDx, d_mouseDy);
        if (not d_devUI.wantsKeyboard() and not d_levelMenu.isOpen())
        {
            d_input.move.y =
                (keys[SDL_SCANCODE_W] ? 1.0f : 0.0f) - (keys[SDL_SCANCODE_S] ? 1.0f : 0.0f);
            d_input.move.x =
                (keys[SDL_SCANCODE_D] ? 1.0f : 0.0f) - (keys[SDL_SCANCODE_A] ? 1.0f : 0.0f);
            d_input.sprint = keys[SDL_SCANCODE_LSHIFT];
            d_input.slide = keys[SDL_SCANCODE_LCTRL] or keys[SDL_SCANCODE_C];
            d_input.jumpPressed = d_jumpPressed;
            d_input.jumpHeld = keys[SDL_SCANCODE_SPACE];
        }
    }
    d_pendingJump = d_pendingJump or d_input.jumpPressed;

    // Finish background character loads a few textures at a time; the old appearance stays
    // visible until the new model is fully uploaded.
    for (size_t idx = 0; idx != d_characters.size(); ++idx)
    {
        UploadState const state = stepCharacterUpload(d_characters[idx], d_renderer);
        if (not d_requestedCharacter or *d_requestedCharacter != idx)
            continue;
        if (state == UploadState::Ready)
        {
            applyCharacter(idx);
            d_characterReadyFrame = time.frame;
        }
        else if (state == UploadState::Failed)
        {
            log::warn("{}", d_characters[idx].error);
            d_requestedCharacter.reset();
        }
    }
    return FrameResult::Continue;
}

void Session::update(double fixedSeconds)
{
    ZoneScopedN("Simulation");
    auto const step = static_cast<float>(fixedSeconds);
    ++d_physicsTicks;
    d_input.jumpPressed = d_pendingJump;
    d_pendingJump = false;
    if (d_options.autopilot)
    {
        uint64_t const tick = d_physicsTicks % 360;
        d_input.move = {0.0f, 1.0f};
        d_input.sprint = tick > 150;
        d_input.slide = tick > 240 and tick < 318;
        d_input.jumpPressed = tick == 90 or tick == 117 or tick == 306;
        d_input.jumpHeld = (tick > 90 and tick < 138) or (tick > 306 and tick < 330);
        d_playerCamera.turn(12.0f * step);
    }
    d_cpuProfile.start();
    d_player.update(
        step,
        d_input,
        d_playerCamera.yawDegrees(),
        d_playerCamera.firstPerson() and not d_freeCamera);
    d_cpuProfile.stop(CpuProfile::PlayerUpdate);
    d_gunCooldown = std::max(d_gunCooldown - step, 0.0f);
    if (d_firing and d_gunCooldown <= 0.0f)
    {
        CameraView const aim =
            d_freeCamera ? d_flyCamera.cameraView() : d_playerCamera.cameraView();
        shootBall(d_world, aim, d_player.position(), not d_freeCamera);
        d_gunCooldown = kGunInterval;
    }
    d_world.applyWaterForces(step);
    d_world.rememberBodyTransforms();
    d_physics.step(step);
    d_cpuProfile.stop(CpuProfile::Physics);
    d_player.animate(step);
    d_cpuProfile.stop(CpuProfile::Animation);
    if (d_world.level().fellOff(d_player.position()))
        restart(); // from the last checkpoint reached
    if (std::optional<std::string> const checkpoint =
            d_world.level().reachCheckpoint(d_player.position()))
        d_devUI.notify(*checkpoint);
}

void Session::render(FrameTime const &time)
{
    float const dt = static_cast<float>(std::min(time.seconds, 1.0 / 20.0));
    d_feet = d_player.renderPosition(time.alpha);
    d_playerCamera.update(dt, d_player, d_physics, d_feet);

    // Shader hot reload: poll the shader folder a few times per second.
    d_shaderPollTimer += dt;
    if (d_devState.autoReloadShaders and d_shaderPollTimer > 0.25f)
    {
        d_shaderPollTimer = 0.0f;
        if (d_renderer.shaderCompiler().shadersChanged())
            d_renderer.requestShaderReload();
        if (d_world.reloadIfChanged()) // level files reload as the shaders do
            d_devUI.notify(std::format("Reloaded {}", d_world.levelEntry().name));
    }

    // Measured frame time, not the paced step, which can claim refreshes the GPU misses.
    d_devState.frameMs = static_cast<float>(time.rawSeconds) * 1000.0f;
    double const cpuSeconds = processCpuSeconds();
    d_devState.gameCpuMs = static_cast<float>((cpuSeconds - d_previousCpuSeconds) * 1000.0);
    d_previousCpuSeconds = cpuSeconds;
    d_devState.gpuFrameMs = d_renderer.gpuFrameMs();
    d_devState.presentedTiming = d_renderer.presentTiming();
    d_devState.presentedFrameMs = d_renderer.presentedFrameMs();
    d_devState.presentedFrames = d_renderer.presentedFrames();
    d_devState.passTimings = d_renderer.passTimings();
    d_devState.graph = &d_renderer.graph();
    d_devState.transientMb = static_cast<float>(d_renderer.transientMemory()) / 1048576.0f;
    d_devState.transientUnsharedMb =
        static_cast<float>(d_renderer.transientMemoryUnshared()) / 1048576.0f;
    d_devState.ev100 = d_renderer.ev100();
    d_devState.meteredEv100 = d_renderer.meteredEv100();
    d_devState.shadersCompiling = d_renderer.shadersCompiling();
    d_devState.renderExtent = d_renderer.renderExtent();
    d_devState.windowExtent = d_renderer.swapchain().extent();
    d_devState.dlssAvailable = d_renderer.dlss().available();
    d_devState.dlssStatus = d_renderer.dlss().status().c_str();
    d_devState.metalFxAvailable = d_renderer.metalFx().available();
    d_devState.metalFxStatus = d_renderer.metalFx().status().c_str();
    d_cpuProfile.start();
    d_devUI.build(d_devState);
    d_cpuProfile.stop(CpuProfile::DevUi);

    prepareDraws(time);
    drawFrame(time);
    finishFrame(time);
}

void Session::prepareDraws(FrameTime const &time)
{
    d_draws.clear();
    if (d_contactSheet)
        d_world.collectTerrain(d_draws);
    else
        d_world.collectDraws(d_draws, time.alpha);
    glm::mat4 renderModel = d_player.modelMatrix();
    renderModel[3] += glm::vec4(d_feet - d_player.position(), 0.0f);
    bool const showPlayer =
        d_freeCamera or not d_playerCamera.firstPerson() or d_contactSheet.has_value();
    d_draws.push_back(
        {d_characters[d_activeCharacter].mesh,
         renderModel,
         0,
         not showPlayer,
         gfx::kPlayerMotionKey,
         d_player.blink(),
         d_player.relaxed(),
         d_player.mouth(),
         d_player.tissueOffset(),
         d_player.tissueSize()});

    d_view = d_freeCamera ? d_flyCamera.cameraView() : d_playerCamera.cameraView();
    VkExtent2D const extent = windowPixelSize(d_window);
    // The contact sheet holds the emote at each moment and frames it with its own camera, once
    // the emote has blended in fully.
    d_sheetShot.reset();
    d_sheetFrame.reset();
    bool const emoteSheet = d_contactSheet and d_contactSheet->kind() == SheetKind::Emote;
    bool const modelSheet = d_contactSheet and d_contactSheet->kind() == SheetKind::Model;
    bool const modelReady = modelSheet and not d_requestedCharacter and d_player.grounded() and
        time.frame >= d_characterReadyFrame + kModelSheetWarmup;
    if ((emoteSheet and d_player.emoteDuration() > 0.0f) or modelReady)
    {
        CharacterOption const &shown = d_characters[d_activeCharacter];
        SkinnedModel const &shownModel = shown.model ? *shown.model : d_mannequin.model;
        float const height = shown.model ? kModelHeight : kCharacterHeight;
        std::optional<std::pair<glm::vec3, glm::vec3>> const bounds =
            jointBounds(shownModel, d_player.jointMatrices(), renderModel);
        SheetSubject const subject{
            .feet = d_feet,
            .forward = glm::vec3(renderModel[2]),
            .height = height,
            .head = headPosition(shownModel, d_player.jointMatrices(), renderModel)
                        .value_or(d_feet + glm::vec3(0.0f, 0.87f * height, 0.0f)),
            .boundsMin = bounds ? bounds->first : glm::vec3(0.0f),
            .boundsMax = bounds ? bounds->second : glm::vec3(0.0f),
        };
        d_sheetShot = d_contactSheet->shot(
            subject,
            glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height)),
            d_player.emoteDuration(),
            d_player.emote().loop);
        d_view = d_sheetShot->view;
        if (emoteSheet and not d_player.emoteSettled())
        {
            d_sheetShot->capture = false;
            d_sheetShot->label.clear();
            d_player.freezeEmote(0.0f);
        }
        else if (emoteSheet)
            d_player.freezeEmote(d_sheetShot->emoteTime);
    }
    else if (d_contactSheet and time.frame > 1200 + d_characterReadyFrame)
    {
        if (emoteSheet)
            log::error("Contact sheet: no emote played (see --emote)");
        else
            log::error("Model sheet: the character did not load or stand still");
        d_running = false;
    }

    playQueuedEmotes();
    d_lastFrame = d_options.frameLimit and time.frame + 1 >= *d_options.frameLimit;
}

void Session::syncScenery(float dt)
{
    std::optional<SunPosition> const sun = d_world.level().sun();
    if (d_sceneryLevel != d_world.generation())
    {
        d_world.level().applyScenery(d_renderer);
        d_sceneryLevel = d_world.generation();
        if (sun)
            d_sunElevation = sun->elevation; // arrive with the sun already in place
    }
    if (sun)
        d_sunElevation = glm::mix(d_sunElevation, sun->elevation, smoothingFactor(kSunEase, dt));
}

void Session::drawFrame(FrameTime const &time)
{
    syncScenery(static_cast<float>(std::min(time.seconds, 1.0 / 20.0)));
    VkExtent2D const extent = windowPixelSize(d_window);
    float const aspect =
        static_cast<float>(extent.width) / static_cast<float>(std::max(1u, extent.height));
    gfx::FrameInput frameInput;
    frameInput.view = d_view.view;
    frameInput.projection = infiniteReverseZ(d_view.fovDegrees, aspect, d_view.nearPlane);
    frameInput.cameraPosition = d_view.position;
    frameInput.time = static_cast<float>(time.gameSeconds);
    frameInput.windowExtent = extent;
    // Grass and water need a level with terrain, and nothing hides the feet or reflects the
    // body in a contact sheet. A level may also set the sun (Cloudbreak's sets as you climb) and
    // bring its own clouds (Cloudbreak's are a sea of clouds to climb through) and haze.
    gfx::RenderSettings levelSettings = d_settings;
    LevelRuntime const &level = d_world.level();
    if (level.terrain() == nullptr or d_contactSheet)
    {
        levelSettings.grass = false;
        levelSettings.water = false;
    }
    if (std::optional<SunPosition> const sun = level.sun(); sun and not d_contactSheet)
    {
        levelSettings.sunAzimuthDegrees = sun->azimuth;
        levelSettings.sunElevationDegrees = d_sunElevation;
    }
    if (std::optional<LevelClouds> const &clouds = level.clouds(); clouds and not d_contactSheet)
    {
        levelSettings.cloudAltitude = clouds->altitude;
        levelSettings.cloudThickness = clouds->thickness;
        levelSettings.cloudScale = clouds->scale;
        levelSettings.cloudCoverage = clouds->coverage;
        levelSettings.cloudDensity = clouds->density;
    }
    if (std::optional<float> const fog = level.fog(); fog and not d_contactSheet)
        levelSettings.fogDensity = *fog;
    frameInput.settings = &levelSettings;
    frameInput.draws = d_draws;
    frameInput.joints = d_player.jointMatrices();
    frameInput.player = glm::vec4(d_player.position(), 1.2f); // grass bends within 1.2 m
    // The player first (a capsule from the feet up), then the balls.
    d_waterBodies.clear();
    if (levelSettings.water)
    {
        d_waterBodies.push_back({d_player.position(), 1.8f, 0.3f});
        d_world.collectWaterBodies(d_waterBodies);
    }
    frameInput.waterBodies = d_waterBodies;
    frameInput.overlay = [this](VkCommandBuffer cmd) { d_devUI.record(cmd); };
    if (d_screenshotRequested)
        frameInput.capturePath = screenshotPath();
    else if (d_lastFrame and d_options.capturePath)
        frameInput.capturePath = d_options.capturePath;
    else if (d_options.recordFolder)
        frameInput.capturePath = *d_options.recordFolder / std::format("{:05}.png", time.frame + 1);
    d_screenshotRequested = false;
    if (d_sheetShot and d_sheetShot->capture)
        frameInput.onCapture = [this](gfx::ImageData const &image) { d_sheetFrame = image; };

    d_updateMs = static_cast<double>(SDL_GetTicksNS() - d_updateStartTicks) * 1e-6;
    d_cpuProfile.start();
    // Per-pass timestamps can force extra encoders on tile GPUs. The final report reads
    // the slot from two frames ago. Multi-queue runs also need timings from the other queue.
    gfx::RenderGraphOptions &graph = d_renderer.graph().options();
    graph.measureSubmitCpu = d_frameLog.is_open();
    graph.timePasses = d_devUI.visible() or graph.asyncCompute or
        (d_options.frameLimit and time.frame + 3 >= *d_options.frameLimit);
    d_renderer.render(frameInput);
    d_cpuProfile.stop(CpuProfile::Render);
}

void Session::finishFrame(FrameTime const &time)
{
    bool const modelSheet = d_contactSheet and d_contactSheet->kind() == SheetKind::Model;
    if (d_contactSheet and d_sheetShot and (modelSheet or d_player.emoteSettled()))
    {
        d_contactSheet->advance(d_sheetFrame ? &*d_sheetFrame : nullptr);
        if (d_contactSheet->done())
        {
            if (not d_contactSheet->save())
                d_exitCode = 1;
            d_running = false;
        }
    }
    if (d_frameLog)
    {
        d_frameLog << time.frame + 1 << ',' << time.seconds * 1000.0 << ','
                   << time.rawSeconds * 1000.0 << ',' << d_updateMs;
        for (gfx::PassTiming const &step : d_renderer.cpuTimings())
            d_frameLog << ',' << step.milliseconds;
        gfx::RenderGraph const &graph = d_renderer.graph();
        d_frameLog << ',' << graph.gpuFrameMs() << ',' << graph.stats().submitMs << ','
                   << graph.externalMs() << ',' << graph.stats().submitCpuMs << ','
                   << ((SDL_GetWindowFlags(d_window) & SDL_WINDOW_OCCLUDED) != 0) << '\n';
    }
    if (time.frame + 1 <= 2) // exclude initial shader compilation from every section
        d_cpuProfile = {};
    else
        d_cpuProfile.addFrame(static_cast<double>(SDL_GetTicksNS() - d_frameStartTicks) * 1e-6);

    if (d_lastFrame)
    {
        glm::vec3 const p = d_player.position();
        log::info(
            "t={:.2f}s player at ({:.1f}, {:.1f}, {:.1f}), speed {:.1f} m/s, {}, GPU span {:.2f} "
            "ms",
            time.gameSeconds,
            p.x,
            p.y,
            p.z,
            d_player.horizontalSpeed(),
            d_player.sliding() ? "sliding" : (d_player.grounded() ? "grounded" : "airborne"),
            d_renderer.gpuFrameMs());
        log::info(
            "  draws: {} camera, {} shadow (of {} objects)",
            d_renderer.sceneDraws(),
            d_renderer.shadowDraws(),
            d_draws.size());
        log::info(
            "  exposure: EV100 {:.2f} (scene meters {:.2f})",
            d_renderer.ev100(),
            d_renderer.meteredEv100());
        gfx::RenderGraphStats const &graph = d_renderer.graph().stats();
        log::info(
            "  render graph: {} passes ({} async, {} culled), {} submits, {} barriers ({} "
            "image/buffer), {} queue transfers",
            graph.passes,
            graph.asyncPasses,
            graph.culled,
            graph.submits,
            graph.barriers,
            graph.imageBarriers,
            graph.queueTransfers);
        d_cpuProfile.log();
        for (gfx::PassTiming const &step : d_renderer.cpuTimings())
            log::info("    {:<16} {:6.3f} ms", step.name, step.milliseconds);
        for (gfx::PassTiming const &pass : d_renderer.passTimings())
            log::info("  {:<18} {:6.3f} ms", pass.name, pass.milliseconds);
        d_running = false;
    }
}

double Session::refreshSeconds() const
{
    if (not d_settings.vsync)
        return 0.0;
    SDL_DisplayMode const *mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(d_window));
    if (mode == nullptr or mode->refresh_rate <= 0.0f)
        return 0.0;
    return 1.0 / static_cast<double>(mode->refresh_rate);
}

void Session::handleKey(SDL_KeyboardEvent const &key)
{
    if (d_emoteWheel.isOpen() and key.key == SDLK_ESCAPE)
        d_emoteWheel.cancel();
    else if (d_levelMenu.isOpen() and (key.key == SDLK_ESCAPE or key.key == SDLK_L))
        d_levelMenu.close();
    else if (
        d_levelMenu.isOpen() and key.key >= SDLK_1 and
        key.key < SDLK_1 + std::min<size_t>(d_world.index().levels.size(), 9))
        travel(d_world.index().levels[key.key - SDLK_1].id);
    else if (d_emoteWheel.isOpen() and key.key >= SDLK_1 and key.key <= SDLK_8)
    {
        if (std::optional<size_t> const slot = d_emoteWheel.atSlot(key.key - SDLK_1))
        {
            d_emoteWheel.cancel();
            d_player.playEmote(d_emoteWheel.emote(*slot));
        }
    }
    else if (key.key == SDLK_F1 or key.key == SDLK_ESCAPE)
        d_devUI.toggle();
    else if (key.key == SDLK_F2)
        d_devUI.toggleFps();
    else if (key.key == SDLK_F3)
    {
        d_settings.shadingStyle = gfx::nextShadingStyle(d_settings.shadingStyle);
        d_styleBeforeLambert.reset();
        d_devUI.notify(std::format("Shading: {}", styleName(d_settings)));
    }
    else if (key.key == SDLK_F4)
    {
        // A/B comparison: the chosen style against plain Lambert and back.
        if (d_styleBeforeLambert)
        {
            d_settings.shadingStyle = *d_styleBeforeLambert;
            d_styleBeforeLambert.reset();
            d_devUI.notify(std::format("Shading: {}", styleName(d_settings)));
        }
        else if (d_settings.shadingStyle != gfx::ShadingStyle::Lambert)
        {
            d_styleBeforeLambert = d_settings.shadingStyle;
            d_settings.shadingStyle = gfx::ShadingStyle::Lambert;
            d_devUI.notify(
                std::format(
                    "Shading: Lambert (F4: back to {})",
                    gfx::kShadingStyleNames[static_cast<size_t>(*d_styleBeforeLambert)]));
        }
        else
            d_devUI.notify("Shading: Lambert (pick another style with F3)");
    }
    else if (key.key == SDLK_F5)
    {
        d_ballGun = not d_ballGun;
        d_firing = false;
        d_devUI.showCrosshair(d_ballGun);
        d_devUI.notify(
            d_ballGun ? "Ball gun on: hold the left mouse button to fire" : "Ball gun off");
    }
    else if (key.key == SDLK_F12)
        d_screenshotRequested = true;
    else if (key.key == SDLK_F11)
    {
        d_windowMode =
            d_windowMode == WindowMode::Windowed ? WindowMode::Borderless : WindowMode::Windowed;
        applyWindowMode(d_windowMode);
    }
    else if (d_devUI.wantsKeyboard())
        return;
    else if (key.key == SDLK_TAB)
        d_freeCamera = not d_freeCamera;
    else if (key.key == SDLK_V)
        d_playerCamera.toggleFirstPerson();
    else if (key.key == SDLK_R)
        restart();
    else if (key.key == SDLK_SPACE)
        d_jumpPressed = true;
    else if (
        key.key == SDLK_B and not d_devUI.visible() and not d_freeCamera and
        not d_levelMenu.isOpen())
    {
        d_emoteWheel.setEmotes(d_wheelEmotes);
        d_emoteWheel.open();
    }
    else if (key.key == SDLK_L and not d_emoteWheel.isOpen())
        d_levelMenu.open();
}

void Session::applyCharacter(size_t index)
{
    CharacterOption &character = d_characters[index];
    d_activeCharacter = index;
    if (character.model and character.retarget and character.fit)
        d_player.setAppearance(&*character.model, &*character.retarget, &*character.fit);
    else
        d_player.setAppearance(nullptr, nullptr, nullptr);
    d_requestedCharacter.reset();
}

void Session::applyWindowMode(WindowMode mode)
{
    if (mode == WindowMode::Windowed)
    {
        SDL_SetWindowFullscreen(d_window, false);
        return;
    }
    // No display mode means borderless ("desktop") fullscreen; the desktop's mode means
    // exclusive.
    SDL_DisplayMode const *exclusive = mode == WindowMode::Fullscreen
        ? SDL_GetDesktopDisplayMode(SDL_GetDisplayForWindow(d_window))
        : nullptr;
    if (not SDL_SetWindowFullscreenMode(d_window, exclusive) or
        not SDL_SetWindowFullscreen(d_window, true))
        log::warn("Could not change the window mode: {}", SDL_GetError());
}

void Session::respawn()
{
    d_player.teleport(d_world.level().spawnPoint());
    d_world.resetDynamicObjects();
    d_playerCamera.dropIn(kDropIn);
}

void Session::restart()
{
    d_player.teleport(d_world.level().restartPoint());
    if (d_world.level().hasCheckpoints())
        d_playerCamera.turn(d_world.level().restartYaw() - d_playerCamera.yawDegrees());
    d_world.resetDynamicObjects();
    d_playerCamera.dropIn(kDropIn);
}

// Travels to a level (loading it unless it is the current one): its start, facing the way its
// spawn faces, with its balls put back.
void Session::travel(std::string const &level)
{
    d_levelMenu.close();
    if (level != d_world.levelId() and not d_world.setLevel(level))
        return;
    d_world.level().clearCheckpoint();
    respawn();
    d_playerCamera.turn(d_world.level().desc().spawnYaw - d_playerCamera.yawDegrees());
    d_devUI.notify(d_world.levelEntry().name);
}

// Moves the player next to a named marker (`offset` from it), travelling to the first level
// that has one if the current level doesn't.
void Session::teleportToMarker(std::string const &name, glm::vec3 offset)
{
    if (not d_world.level().marker(name))
        for (LevelEntry const &entry : d_world.index().levels)
            if (entry.id != d_world.levelId())
            {
                travel(entry.id);
                if (d_world.level().marker(name))
                    break;
            }
    if (std::optional<glm::vec3> const marker = d_world.level().marker(name))
        d_player.teleport(*marker + offset);
    else
        log::warn("No level has a marker \"{}\"", name);
}

void Session::playQueuedEmotes()
{
    if (std::optional<std::string> const next = d_player.emoteFollowUp())
    {
        auto const named = [&](Emote const &emote) { return emote.name == *next; };
        auto const found = std::ranges::find_if(d_mannequin.emotes, named);
        if (found != d_mannequin.emotes.end())
            d_player.playEmote(*found);
        else
            d_player.stopEmote();
    }
    if (d_pendingEmote and d_player.grounded() and not d_requestedCharacter)
    {
        auto const named = [&](Emote const &emote)
        { return emote.name.starts_with(*d_pendingEmote); };
        auto const found = std::ranges::find_if(d_mannequin.emotes, named);
        if (found != d_mannequin.emotes.end())
            d_player.playEmote(*found);
        else
        {
            std::string names;
            for (Emote const &emote : d_mannequin.emotes)
                names += (names.empty() ? "" : ", ") + emote.name;
            log::warn("No emote named {} (the emotes: {})", *d_pendingEmote, names);
            if (d_contactSheet)
            {
                d_exitCode = 1;
                d_running = false;
            }
        }
        d_pendingEmote.reset();
    }
}

void Session::buildGamePanels()
{
    if (ImGui::CollapsingHeader("Player", ImGuiTreeNodeFlags_DefaultOpen))
    {
        glm::vec3 const p = d_player.position();
        ImGui::Text(
            "Speed %.1f m/s  %s",
            d_player.horizontalSpeed(),
            d_player.sliding() ? "sliding" : (d_player.grounded() ? "grounded" : "in the air"));
        ImGui::Text("Position %.1f, %.1f, %.1f", p.x, p.y, p.z);
        CharacterOption const &preview = d_requestedCharacter ? d_characters[*d_requestedCharacter]
                                                              : d_characters[d_activeCharacter];
        std::string previewName = preview.name;
        if (d_requestedCharacter and not preview.model)
            previewName += " (loading...)";
        if (ImGui::BeginCombo("Character", previewName.c_str()))
        {
            for (size_t idx = 0; idx != d_characters.size(); ++idx)
            {
                CharacterOption const &character = d_characters[idx];
                std::string itemName = character.name;
                if (d_requestedCharacter == idx and not character.model)
                    itemName += " (loading...)";
                if (ImGui::Selectable(itemName.c_str(), idx == d_activeCharacter))
                {
                    if (character.model or character.path.empty())
                        applyCharacter(idx);
                    else if (character.error.empty())
                    {
                        requestCharacter(
                            d_characters[idx],
                            d_mannequin.model,
                            d_renderer.compressedTextures(),
                            d_options.showBindings);
                        d_requestedCharacter = idx;
                    }
                }
            }
            ImGui::EndCombo();
        }
        for (CharacterOption const &character : d_characters)
            if (not character.error.empty())
                ImGui::TextColored({1.0f, 0.5f, 0.4f, 1.0f}, "%s", character.error.c_str());
        if (d_characters.size() == 1)
            ImGui::TextDisabled("Add .vrm / .glb models to assets/private/");
        PlayerTuning &t = d_player.tuning();
        AnimationMethods &methods = t.methods;
        ImGui::TextUnformatted("Animation mode");
        if (ImGui::RadioButton("Simple", methods == AnimationMethods::simple()))
            methods = AnimationMethods::simple();
        ImGui::SameLine();
        if (ImGui::RadioButton("Experimental", methods == AnimationMethods{}))
            methods = AnimationMethods{};
        // The list keeps its shape for a future cloth method; only the springs exist now.
        int garmentMode = static_cast<int>(t.garments);
        if (ImGui::Combo("Garments", &garmentMode, "VRM springs\0"))
            t.garments = static_cast<GarmentMotion>(garmentMode);
        if (ImGui::TreeNode("Customize animation methods"))
        {
            ImGui::Checkbox("Inertialization (off: crossfade)", &methods.inertialization);
            ImGui::Checkbox("Foot placement and locking", &methods.footPlacement);
            ImGui::Checkbox("Body reach for emote contacts", &methods.bodyReach);
            ImGui::Checkbox("Stride warping", &methods.strideWarping);
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Secondary motion"))
        {
            auto const slider = [](char const *label, float &strength, float maximum = 4.0f)
            {
                ImGui::SliderFloat(
                    label, &strength, 0.0f, maximum, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
            };
            int tissueStyle = t.secondaryMotion.stylizedTissue ? 1 : 0;
            if (ImGui::Combo("Soft tissue", &tissueStyle, "Realistic\0Stylized\0"))
                t.secondaryMotion.stylizedTissue = tissueStyle == 1;
            slider("Upper body", t.secondaryMotion.upperBody, 6.0f);
            slider("Lower body", t.secondaryMotion.lowerBody, 6.0f);
            slider("Hair", t.secondaryMotion.hair);
            slider("Clothing and accessories", t.secondaryMotion.other);
            if (ImGui::Button("Reset motion strengths"))
                t.secondaryMotion = {};
            ImGui::TreePop();
        }
        bool const upperShape = d_player.hasSoftTissue(SoftTissue::Upper);
        bool const lowerShape = d_player.hasSoftTissue(SoftTissue::Lower);
        if ((upperShape or lowerShape) and
            ImGui::TreeNodeEx("Soft tissue size", ImGuiTreeNodeFlags_DefaultOpen))
        {
            auto const slider = [](char const *label, float &size)
            {
                ImGui::SliderFloat(
                    label,
                    &size,
                    kSlimmestTissue,
                    kFullestTissue,
                    "%.2fx",
                    ImGuiSliderFlags_AlwaysClamp);
            };
            if (upperShape)
                slider("Upper##size", t.softTissue.upper);
            if (lowerShape)
                slider("Lower##size", t.softTissue.lower);
            if (ImGui::Button("Reset sizes"))
                t.softTissue = {};
            ImGui::TreePop();
        }
        ImGui::SliderFloat("Run speed", &t.runSpeed, 2.0f, 15.0f);
        ImGui::SliderFloat("Sprint speed", &t.sprintSpeed, 4.0f, 30.0f);
        ImGui::SliderFloat("Acceleration", &t.groundAcceleration, 1.0f, 40.0f);
        ImGui::SliderFloat("Momentum bleed", &t.groundDeceleration, 0.1f, 15.0f);
        ImGui::SeparatorText("Slide");
        ImGui::SliderFloat("Min speed", &t.slideMinSpeed, 0.0f, 10.0f);
        ImGui::SliderFloat("Boost", &t.slideBoost, 0.0f, 10.0f);
        ImGui::SliderFloat("Friction", &t.slideFriction, 0.0f, 3.0f);
        ImGui::SliderFloat("Slope gravity", &t.slideGravity, 0.0f, 4.0f);
        ImGui::SliderFloat("Steering", &t.slideSteering, 0.0f, 8.0f);
        ImGui::SliderFloat("Max speed", &t.maxSpeed, 10.0f, 60.0f);
        ImGui::SliderFloat("Ground braking", &t.groundBraking, 1.0f, 40.0f);
        ImGui::SliderFloat("Turn grip", &t.turnGrip, 1.0f, 40.0f);
        ImGui::SeparatorText("Air control");
        if (ImGui::Button("Base##air"))
            t.air = {};
        ImGui::SameLine();
        if (ImGui::Button("Upgraded##air"))
            t.air = AirControl::upgraded();
        ImGui::SliderFloat("Turn rate", &t.air.turnRate, 0.0f, 1000.0f, "%.0f deg/s");
        ImGui::SliderFloat("Turn falloff", &t.air.turnFalloff, 0.0f, 1.0f);
        ImGui::SliderFloat("Air acceleration", &t.air.acceleration, 0.0f, 120.0f);
        ImGui::SliderFloat("Air brake", &t.air.brake, 0.0f, 120.0f);
        ImGui::SliderFloat("Brake angle", &t.air.brakeAngle, 90.0f, 170.0f, "%.0f deg");
        ImGui::SliderFloat("Redirect time", &t.air.redirectTime, 0.0f, 0.5f);
        ImGui::SliderFloat("Redirect turn", &t.air.redirectTurn, 1.0f, 4.0f);
        ImGui::SeparatorText("Jump");
        ImGui::SliderFloat("Jump speed", &t.jumpSpeed, 2.0f, 20.0f);
        ImGui::SliderFloat("Double jump speed", &t.doubleJumpSpeed, 0.0f, 20.0f);
        ImGui::SliderInt("Air jumps", &t.airJumps, 0, 3);
        ImGui::SliderFloat("Gravity scale", &t.gravityScale, 0.3f, 4.0f);
        ImGui::SliderFloat("Fall gravity", &t.fallGravity, 1.0f, 3.0f);
        ImGui::SliderFloat("Apex gravity", &t.apexGravity, 0.2f, 1.0f);
        ImGui::SliderFloat("Short-hop cut", &t.jumpCut, 0.1f, 1.0f);
        ImGui::SliderFloat("Coyote time", &t.coyoteTime, 0.0f, 0.3f);
        ImGui::SliderFloat("Jump buffer", &t.jumpBuffer, 0.0f, 0.3f);
        ImGui::SliderFloat("Slide jump boost", &t.slideJumpBoost, 0.0f, 8.0f);
        ImGui::SeparatorText("Walls");
        ImGui::SliderFloat("Wall run min speed", &t.wallRunMinSpeed, 0.0f, 15.0f);
        ImGui::SliderFloat("Wall run duration", &t.wallRunDuration, 0.2f, 4.0f);
        ImGui::SliderFloat("Wall run lift", &t.wallRunLift, 0.0f, 10.0f);
        ImGui::SliderFloat("Wall run gravity", &t.wallRunGravity, 0.0f, 1.0f);
        ImGui::SliderFloat("Wall jump push", &t.wallJumpPush, 0.0f, 20.0f);
        ImGui::SliderFloat("Wall jump speed", &t.wallJumpSpeed, 0.0f, 20.0f);
        ImGui::SliderFloat("Wall jump grace", &t.wallJumpGrace, 0.0f, 0.5f);
        ImGui::SliderFloat("Wall slide speed", &t.wallSlideSpeed, 0.0f, 10.0f);
        ImGui::SeparatorText("Surf");
        ImGui::SliderFloat("Min steepness", &t.surf.minSteepness, 50.0f, 70.0f, "%.0f deg");
        ImGui::SliderFloat("Max steepness", &t.surf.maxSteepness, 50.0f, 85.0f, "%.0f deg");
        ImGui::SliderFloat("Surf steering", &t.surf.steer, 0.0f, 200.0f);
        ImGui::SliderFloat("Hold speed", &t.surf.holdSpeed, 0.0f, 8.0f);
        ImGui::SliderFloat("Surf gravity", &t.surf.gravity, 0.2f, 2.0f);
        ImGui::SeparatorText("Ledges");
        ImGui::SliderFloat("Hang reach", &t.hangReach, 1.5f, 3.0f);
        ImGui::SliderFloat("Mantle height", &t.mantleHeight, 0.4f, 2.0f);
        ImGui::SliderFloat("Climb duration", &t.climbDuration, 0.1f, 1.5f);
        ImGui::SliderFloat("Mantle duration", &t.mantleDuration, 0.1f, 1.0f);
        ImGui::SliderFloat("Shimmy speed", &t.shimmySpeed, 0.0f, 4.0f);
        if (ImGui::Button("Respawn (R)"))
            restart();
        ImGui::SameLine();
        if (ImGui::Button("Parkour course"))
            teleportToMarker("parkour", glm::vec3(0.0f));
        ImGui::SameLine();
        if (ImGui::Button("Teleport to tea table"))
            teleportToMarker("landmark", {0.0f, 2.0f, 0.0f});
    }
    if (ImGui::CollapsingHeader("Display"))
    {
        char const *modes[] = {"Windowed", "Borderless fullscreen", "Fullscreen"};
        int mode = static_cast<int>(d_windowMode);
        if (ImGui::Combo("Window (F11)", &mode, modes, IM_ARRAYSIZE(modes)))
        {
            d_windowMode = static_cast<WindowMode>(mode);
            applyWindowMode(d_windowMode);
        }
    }
    if (ImGui::CollapsingHeader("Player camera"))
    {
        float distance = d_playerCamera.distance();
        if (ImGui::SliderFloat("Distance (wheel)", &distance, 0.0f, 12.0f))
            d_playerCamera.setDistance(distance);
        ImGui::SliderFloat("Field of view", &d_playerCamera.settings().fovDegrees, 40.0f, 110.0f);
        ImGui::SliderFloat(
            "Speed FOV boost", &d_playerCamera.settings().speedFovBoost, 0.0f, 30.0f);
        ImGui::SliderFloat(
            "Mouse sensitivity", &d_playerCamera.settings().lookSensitivity, 0.02f, 0.5f);
        PlayerCameraSettings const &camera = d_playerCamera.settings();
        glm::vec2 pan = d_playerCamera.panOffset();
        bool panChanged = ImGui::SliderFloat(
            "Pan sideways (Alt)", &pan.x, -camera.maxPanSideways, camera.maxPanSideways);
        panChanged |= ImGui::SliderFloat(
            "Pan height (Alt)", &pan.y, camera.minPanHeight, camera.maxPanHeight);
        if (panChanged)
            d_playerCamera.setPan(pan);
        if (ImGui::Button("Reset pan (middle click)"))
            d_playerCamera.resetPan();
        ImGui::SliderFloat(
            "Pan sensitivity", &d_playerCamera.settings().panSensitivity, 0.002f, 0.05f);
    }
}

void Session::drawGameOverlay()
{
    if (d_sheetShot and not d_sheetShot->label.empty())
    {
        ImDrawList *draw = ImGui::GetForegroundDrawList();
        ImVec2 const at{d_sheetShot->labelPosition.x, d_sheetShot->labelPosition.y};
        ImVec2 const size = ImGui::GetFont()->CalcTextSizeA(
            d_sheetShot->labelSize, FLT_MAX, 0.0f, d_sheetShot->label.c_str());
        float const pad = 0.2f * d_sheetShot->labelSize;
        draw->AddRectFilled(
            {at.x - pad, at.y - pad},
            {at.x + size.x + pad, at.y + size.y + pad},
            IM_COL32(20, 22, 28, 190));
        draw->AddText(
            ImGui::GetFont(),
            d_sheetShot->labelSize,
            at,
            IM_COL32(240, 242, 248, 255),
            d_sheetShot->label.c_str());
    }
    d_emoteWheel.draw(d_devUI.scale());
    if (std::optional<std::string> const chosen =
            d_levelMenu.draw(d_world.index(), d_world.levelId(), d_devUI.scale()))
        travel(*chosen);
}

} // namespace grphx
