#include "app.hpp"

#include "anim/animation.hpp"
#include "anim/emote_manifest.hpp"
#include "anim/mannequin.hpp"
#include "anim/model_overrides.hpp"
#include "anim/retarget.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "dev/contact_sheet.hpp"
#include "dev/dev_ui.hpp"
#include "game/emote_wheel.hpp"
#include "game/level_menu.hpp"
#include "game/player.hpp"
#include "game/player_camera.hpp"
#include "gfx/context.hpp"
#include "gfx/renderer.hpp"
#include "physics/physics.hpp"
#include "scene/camera.hpp"
#include "world/world.hpp"

#include <SDL3/SDL.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <utility>

namespace grphx
{

namespace
{

constexpr float kCharacterHeight = 1.8f;   // the mannequin's; contact sheets frame this much
constexpr float kModelHeight = 1.6f;       // characters from model files are fitted to this
constexpr uint64_t kModelSheetWarmup = 90; // frames the loaded character stands first

constexpr char const *kControlsHint =
    "WASD move  |  Shift sprint  |  Ctrl / C slide  |  Space jump, again in the air: double jump\n"
    "Mouse look  |  Alt + mouse: pan the camera (middle click resets)\n"
    "Wheel zoom  |  V first person  |  R respawn  |  Tab free camera  |  Hold B: emotes  |  "
    "L levels\n"
    "F1 / Esc dev mode  |  F2 FPS  |  F3 shading  |  F4 vs. Lambert  |  F5 ball gun (hold left "
    "mouse)\nF11 fullscreen  |  F12 screenshot";

constexpr float kGunInterval = 0.2f; // seconds between balls while firing
constexpr float kGunSpeed = 30.0f;   // m/s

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

// The background part of a character load: CPU model, retarget and an error string.
struct CharacterLoadResult
{
    std::unique_ptr<SkinnedModel> model;
    std::unique_ptr<Retarget>     retarget;
    std::unique_ptr<EmoteFit>     fit;
    std::string                   error;
};
using CharacterLoad = std::future<std::unique_ptr<CharacterLoadResult>>;

// A character the player can be shown as: the mannequin, or a model from the assets folder
// (assets/private/ for models that stay off the public repository). Like SkinnedModel, it may
// throw when moved (MSVC's unordered_map); the list is built once at startup.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct CharacterOption
{
    std::string                   name;
    std::filesystem::path         path; // empty for the mannequin
    std::string                   variant; // of the model's overrides, empty for none
    std::optional<SkinnedModel>   model; // loaded on first use
    std::optional<Retarget>       retarget;
    std::optional<EmoteFit>       fit; // measured from the mesh, before it goes to the GPU
    gfx::MeshId                   mesh = 0;
    std::string                   error; // why it could not be loaded
    CharacterLoad                 load; // background load in flight
    std::unique_ptr<SkinnedModel> pendingModel; // loaded, waiting for the GPU
    std::unique_ptr<Retarget>     pendingRetarget;
    std::unique_ptr<EmoteFit>     pendingFit;
    std::vector<uint32_t>         pendingTextures; // bindless indices uploaded so far
    size_t                        nextImage = 0;
};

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

enum class UploadState
{
    Pending,
    Ready,
    Failed
};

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

void applyWindowMode(SDL_Window *window, WindowMode mode)
{
    if (mode == WindowMode::Windowed)
    {
        SDL_SetWindowFullscreen(window, false);
        return;
    }
    // No display mode means borderless ("desktop") fullscreen; the desktop's mode means exclusive.
    SDL_DisplayMode const *exclusive = mode == WindowMode::Fullscreen
        ? SDL_GetDesktopDisplayMode(SDL_GetDisplayForWindow(window))
        : nullptr;
    if (not SDL_SetWindowFullscreenMode(window, exclusive) or
        not SDL_SetWindowFullscreen(window, true))
        log::warn("Could not change the window mode: {}", SDL_GetError());
}

// Prefer the second display when present. An explicit selection takes precedence.
SDL_DisplayID chooseDisplay(std::optional<int> requested)
{
    int count = 0;
    SDL_DisplayID *displays = SDL_GetDisplays(&count);
    SDL_DisplayID chosen = SDL_GetPrimaryDisplay();
    if (not requested)
    {
        SDL_free(displays);
        return chosen;
    }
    if (displays and *requested >= 1 and *requested <= count)
        chosen = displays[*requested - 1];
    else
        log::warn(
            "Display {} not found ({} connected); using the primary display", *requested, count);
    SDL_free(displays);
    return chosen;
}

// The initial window size: 1600x900, scaled down to leave some room on smaller (laptop) screens.
SDL_Point initialWindowSize(SDL_DisplayID display)
{
    constexpr float kWidth = 1600.0f;
    constexpr float kHeight = 900.0f;
    constexpr float kScreenFraction = 0.8f;
    SDL_Rect usable{};
    if (not SDL_GetDisplayUsableBounds(display, &usable))
        return {static_cast<int>(kWidth), static_cast<int>(kHeight)};
    float const scale = std::min(
        {1.0f,
         kScreenFraction * static_cast<float>(usable.w) / kWidth,
         kScreenFraction * static_cast<float>(usable.h) / kHeight});
    return {static_cast<int>(kWidth * scale), static_cast<int>(kHeight * scale)};
}

VkExtent2D windowPixelSize(SDL_Window *window)
{
    int width = 0;
    int height = 0;
    SDL_GetWindowSizeInPixels(window, &width, &height);
    return {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

// Measures CPU time per section of the frame loop, averaged over the whole run (test log).
class CpuProfile
{
    std::array<double, 6> d_totals{};
    double                d_worstFrame = 0.0;
    uint64_t              d_start = 0;
    uint64_t              d_frames = 0;

    public:
        enum Section : size_t
        {
            PlayerUpdate,
            Physics,
            Animation,
            DevUi,
            Render,
            Frame,
        };

        void start() { d_start = SDL_GetPerformanceCounter(); }
        void stop(Section section)
        {
            uint64_t const now = SDL_GetPerformanceCounter();
            d_totals[section] += static_cast<double>(now - d_start) * 1000.0 /
                static_cast<double>(SDL_GetPerformanceFrequency());
            d_start = now;
        }
        void addFrame(double ms)
        {
            ++d_frames;
            d_totals[Frame] += ms;
            d_worstFrame = std::max(d_worstFrame, ms);
        }

        void log() const
        {
            char const *names[] = {"player", "physics", "animation", "dev ui", "render", "frame"};
            for (size_t idx = 0; idx != d_totals.size(); ++idx)
                log::info(
                    "  cpu {:<10} {:6.3f} ms",
                    names[idx],
                    d_totals[idx] / static_cast<double>(std::max<uint64_t>(d_frames, 1)));
            log::info("  cpu {:<10} {:6.3f} ms", "worst frame", d_worstFrame);
        }
};

// Frame pacing: with vsync every frame stays on screen for a whole number of display refreshes,
// but the CPU loop wakes up at slightly different moments each time. Simulating with that raw
// time makes motion uneven on a perfectly steady display (Ladavac, "The Elusive Frame Timing"),
// so the step is rounded to whole refreshes and the rounding error carried into the next frame.
class FramePacer
{
    double d_error = 0.0; // seconds the paced clock trails the real one (or leads, if negative)

    public:
        // refreshSeconds 0: no pacing (vsync off or unknown refresh rate).
        double step(double rawSeconds, double refreshSeconds);
};

double FramePacer::step(double rawSeconds, double refreshSeconds)
{
    if (refreshSeconds <= 0.0)
    {
        d_error = 0.0;
        return rawSeconds;
    }
    double const owed = rawSeconds + d_error;
    double const paced = std::max(1.0, std::round(owed / refreshSeconds)) * refreshSeconds;
    d_error = std::clamp(owed - paced, -refreshSeconds, refreshSeconds);
    return paced;
}

// The display's refresh interval when frames are tied to it, otherwise 0.
double refreshSeconds(SDL_Window *window, bool vsync)
{
    if (not vsync)
        return 0.0;
    SDL_DisplayMode const *mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window));
    if (mode == nullptr or mode->refresh_rate <= 0.0f)
        return 0.0;
    return 1.0 / static_cast<double>(mode->refresh_rate);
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

} // namespace

int run(AppOptions const &options)
{
    // Automated runs (--frames, contact and model sheets) stay in the background: on macOS the
    // app would otherwise become the active one and take the focus from whatever the user is
    // doing.
    bool const automated = options.frameLimit or options.contactSheet or options.modelSheet;
    if (automated)
        SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
    if (not SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
        fatal(std::format("SDL_Init failed: {}", SDL_GetError()));
    int exitCode = 0;

    SDL_DisplayID const display = chooseDisplay(options.display);
    SDL_Point const windowSize = initialWindowSize(display);
    // Automated runs don't take the keyboard focus from whatever the user is doing.
    SDL_WindowFlags const background = automated ? SDL_WINDOW_NOT_FOCUSABLE : SDL_WindowFlags{0};
    if (automated)
        SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    SDL_Window *window = SDL_CreateWindow(
        "grphx",
        windowSize.x,
        windowSize.y,
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | background |
            (options.hiddenWindow ? SDL_WINDOW_HIDDEN : 0));
    if (not window)
        fatal(std::format("SDL_CreateWindow failed: {}", SDL_GetError()));
    if (not options.hiddenWindow)
        SDL_SetWindowPosition(
            window,
            SDL_WINDOWPOS_CENTERED_DISPLAY(display),
            SDL_WINDOWPOS_CENTERED_DISPLAY(display));

    {
        auto startup = std::chrono::steady_clock::now();
        auto const startupStep = [&](char const *step)
        {
            auto const now = std::chrono::steady_clock::now();
            log::info(
                "Startup: {:<18} {:7.1f} ms",
                step,
                std::chrono::duration<double, std::milli>(now - startup).count());
            startup = now;
        };

        gfx::Context context(window, options.validation, options.syncValidation);
        startupStep("Vulkan context");
        gfx::Renderer renderer(context, windowPixelSize(window), true);
        gfx::RenderGraphOptions &graphOptions = renderer.graph().options();
        if (options.asyncCompute)
            graphOptions.asyncCompute = *options.asyncCompute and renderer.graph().hasAsyncQueue();
        graphOptions.cullPasses = options.passCulling;
        graphOptions.fullBarriers = options.fullBarriers;
        graphOptions.aliasing = options.aliasing;
        startupStep("Renderer + shaders");
        DevUI devUI(
            window, context, renderer.swapchain().format(), renderer.swapchain().imageCount());
        devUI.show(options.devModeVisible);

        // --- Game world ---
        Physics physics;
        World world(renderer, physics, 1337);
        startupStep("World");
        renderer.setGrassField(world.grassField());
        renderer.setLake(world.lake());
        Mannequin mannequin = buildMannequin(kCharacterHeight);
        gfx::MeshId const characterMesh = renderer.uploadMesh(mannequin.model.mesh);
        Player player(physics, mannequin.model, world.spawnPoint());
        player.tuning().softTissue = options.softTissue;
        player.tuning().garments = options.garments;
        if (options.simpleAnimation)
            player.tuning().methods = AnimationMethods::simple();
        // Every emote baked into the mannequin; the wheel offers those not marked hidden.
        std::vector<Emote> const &emotes = mannequin.emotes;
        std::vector<Emote> wheelEmotes;
        std::ranges::copy_if(
            emotes,
            std::back_inserter(wheelEmotes),
            [](Emote const &emote) { return not emote.hidden; });
        std::optional<std::string> pendingEmote = options.emote; // --emote, played once
        std::vector<CharacterOption> characters = findCharacters(characterMesh);
        size_t activeCharacter = 0;
        std::optional<size_t> requestedCharacter;
        auto const applyCharacter = [&](size_t index)
        {
            CharacterOption &character = characters[index];
            activeCharacter = index;
            bool const custom = character.model.has_value();
            player.setAppearance(
                custom ? &*character.model : nullptr,
                custom ? &*character.retarget : nullptr,
                custom ? &*character.fit : nullptr);
            requestedCharacter.reset();
        };
        if (options.character)
            for (size_t idx = 0; idx != characters.size(); ++idx)
                if (characters[idx].name.starts_with(*options.character))
                {
                    if (characters[idx].model or characters[idx].path.empty())
                        applyCharacter(idx);
                    else
                    {
                        requestCharacter(
                            characters[idx],
                            mannequin.model,
                            renderer.compressedTextures(),
                            options.showBindings);
                        requestedCharacter = idx;
                    }
                    break;
                }
        PlayerCamera playerCamera;
        startupStep("Character");
        if (options.startAtLandmark)
            player.teleport(world.landmark() + glm::vec3(0.0f, 0.5f, -4.0f));
        if (options.startAtMirror)
            player.teleport(world.landmark() + glm::vec3(-3.0f, 0.5f, -1.5f));
        if (options.startAtTestBed)
            player.teleport(world.testBed() + glm::vec3(0.0f, 0.5f, -3.5f));
        if (options.startAtParkour)
            player.teleport(world.parkour());
        if (options.startAtLake)
        {
            // On the north shore, looking south across the water towards the sun and the tea hill.
            gfx::Lake const lake = world.lake();
            glm::vec2 const shore = lake.center + glm::vec2(0.0f, lake.halfSize * 0.95f);
            player.teleport({shore.x, world.terrain().heightAt(shore.x, shore.y) + 0.5f, shore.y});
            playerCamera.turn(-playerCamera.yawDegrees());
        }
        if (options.cameraDistance)
            playerCamera.setDistance(*options.cameraDistance);
        if (options.cameraYaw)
            playerCamera.turn(*options.cameraYaw - playerCamera.yawDegrees());
        if (options.cameraPitch)
            playerCamera.setPitch(*options.cameraPitch);
        if (options.cameraPan)
            playerCamera.setPan(*options.cameraPan);

        gfx::RenderSettings settings;
        // F4 compares the shading style against Lambert: the style to return to, while comparing.
        std::optional<gfx::ShadingStyle> styleBeforeLambert;
        settings.vsync = options.vsync;
        if (options.debugView)
            settings.debugView = static_cast<gfx::DebugView>(*options.debugView);
        if (options.shadingStyle)
            settings.shadingStyle = static_cast<gfx::ShadingStyle>(std::clamp(
                *options.shadingStyle, 0, static_cast<int>(gfx::ShadingStyle::Count) - 1));
        if (options.sunElevation)
            settings.sunElevationDegrees = std::clamp(*options.sunElevation, -10.0f, 90.0f);
        if (options.noGrass)
            settings.grass = false;
// The Windows NGX backend reports support after renderer initialization.
#ifdef _WIN32
        if (renderer.dlss().available() and not options.renderScale and not options.taaBoxClipping)
            settings.antiAliasing = gfx::AntiAliasing::Dlss;
#endif
        if (not options.taa)
            settings.antiAliasing = gfx::AntiAliasing::Off;
        if (options.taaBoxClipping)
            settings.taaClipping = gfx::TaaClipping::Box;
        if (options.renderScale)
            settings.renderScale = std::clamp(*options.renderScale, 0.25f, 1.0f);
#if defined(__APPLE__)
        // On Apple GPUs MetalFX temporal is the default anti-aliasing, unless the command line
        // asks for something else.
        if (renderer.metalFx().available() and options.taa and not options.taaBoxClipping and
            not options.renderScale and not options.dlssMode and not options.metalFxMode)
        {
            settings.antiAliasing = gfx::AntiAliasing::MetalFx;
            settings.metalFxMode = gfx::MetalFxMode::Temporal;
            settings.renderScale = gfx::kMetalFxScales[1];
        }
#endif
        if (options.metalFxMode)
        {
            settings.antiAliasing = gfx::AntiAliasing::MetalFx;
            settings.metalFxMode = static_cast<gfx::MetalFxMode>(*options.metalFxMode);
            if (options.metalFxScale and not options.renderScale)
                settings.renderScale = *options.metalFxScale;
        }
        if (options.dlssMode)
        {
            settings.antiAliasing = gfx::AntiAliasing::Dlss;
            settings.dlssMode = static_cast<gfx::DlssMode>(*options.dlssMode);
        }
        if (options.dlssPreset)
            settings.dlssPreset = static_cast<gfx::DlssPreset>(*options.dlssPreset);
        WindowMode windowMode = options.windowMode;
        applyWindowMode(window, windowMode);
        FlyCamera flyCamera;
        bool freeCamera = false;
        bool mouseLook = false;          // right mouse held while dev mode is open
        bool mouseCaptured = false;      // relative mouse mode active
        bool ballGun = false;            // F5: the left mouse button fires balls
        bool firing = false;             // left mouse held with the ball gun on
        float gunCooldown = 0.0f;        // seconds until the next ball can fire
        uint64_t lastTrackpadScroll = 0; // timestamp of the last trackpad scroll event
        bool running = true;
        bool screenshotRequested = false;
        uint64_t frame = 0;
        // --contact-sheet / --model-sheet: shots are rendered into one image, then the game quits.
        std::optional<ContactSheet> contactSheet;
        if (options.contactSheet)
            contactSheet.emplace(
                *options.contactSheet,
                SheetKind::Emote,
                options.sheetMoments,
                options.sheetAngle,
                options.sheetZoom,
                options.sheetElevation);
        else if (options.modelSheet)
            contactSheet.emplace(
                *options.modelSheet,
                SheetKind::Model,
                0,
                0.0f,
                options.sheetZoom,
                options.sheetElevation);
        uint64_t characterReadyFrame = 0;         // when the requested character appeared
        std::optional<ContactShot> sheetShot;     // this frame's
        std::optional<gfx::ImageData> sheetFrame; // the image captured for it
        float shaderPollTimer = 0.0f;
        std::vector<gfx::DrawItem> draws;
        std::vector<gfx::WaterBody> waterBodies;

        // Arriving somewhere, the view comes down from above onto the player.
        constexpr float kDropIn = 12.0f;
        // After a fall, and on travelling: back to the level's spawn point.
        auto respawn = [&]
        {
            player.teleport(world.spawnPoint());
            world.resetDynamicObjects();
            playerCamera.dropIn(kDropIn);
        };
        // On request (R): back to the last checkpoint reached.
        auto restart = [&]
        {
            player.teleport(world.restartPoint());
            world.resetDynamicObjects();
            playerCamera.dropIn(kDropIn);
        };

        EmoteWheel emoteWheel;
        LevelMenu levelMenu;
        // Travels to a level: its start, facing along +z, with the meadow's balls put back.
        auto const travel = [&](Level level)
        {
            levelMenu.close();
            world.setLevel(level);
            respawn();
            playerCamera.turn(180.0f - playerCamera.yawDegrees());
            devUI.notify(levelInfo(level).name);
        };
        if (options.level != Level::Meadow)
            travel(options.level);
        DevModeState devState{
            .settings = settings,
            .camera = flyCamera,
            .gpuName = context.gpuName(),
            .shaderError = renderer.shaderError(),
            .reloadShaders = [&] { renderer.requestShaderReload(); },
            .takeScreenshot = [&] { screenshotRequested = true; },
            .gamePanels =
                [&]
            {
                if (ImGui::CollapsingHeader("Player", ImGuiTreeNodeFlags_DefaultOpen))
                {
                    glm::vec3 const p = player.position();
                    ImGui::Text(
                        "Speed %.1f m/s  %s",
                        player.horizontalSpeed(),
                        player.sliding() ? "sliding"
                                         : (player.grounded() ? "grounded" : "in the air"));
                    ImGui::Text("Position %.1f, %.1f, %.1f", p.x, p.y, p.z);
                    CharacterOption const &preview = requestedCharacter
                        ? characters[*requestedCharacter]
                        : characters[activeCharacter];
                    std::string previewName = preview.name;
                    if (requestedCharacter and not preview.model)
                        previewName += " (loading...)";
                    if (ImGui::BeginCombo("Character", previewName.c_str()))
                    {
                        for (size_t idx = 0; idx != characters.size(); ++idx)
                        {
                            CharacterOption const &character = characters[idx];
                            std::string itemName = character.name;
                            if (requestedCharacter == idx and not character.model)
                                itemName += " (loading...)";
                            if (ImGui::Selectable(itemName.c_str(), idx == activeCharacter))
                            {
                                if (character.model or character.path.empty())
                                    applyCharacter(idx);
                                else if (character.error.empty())
                                {
                                    requestCharacter(
                                        characters[idx],
                                        mannequin.model,
                                        renderer.compressedTextures(),
                                        options.showBindings);
                                    requestedCharacter = idx;
                                }
                            }
                        }
                        ImGui::EndCombo();
                    }
                    for (CharacterOption const &character : characters)
                        if (not character.error.empty())
                            ImGui::TextColored(
                                {1.0f, 0.5f, 0.4f, 1.0f}, "%s", character.error.c_str());
                    if (characters.size() == 1)
                        ImGui::TextDisabled("Add .vrm / .glb models to assets/private/");
                    PlayerTuning &t = player.tuning();
                    AnimationMethods &methods = t.methods;
                    ImGui::TextUnformatted("Animation mode");
                    if (ImGui::RadioButton("Simple", methods == AnimationMethods::simple()))
                    {
                        methods = AnimationMethods::simple();
                        t.garments = GarmentMotion::Springs;
                    }
                    ImGui::SameLine();
                    if (ImGui::RadioButton("Experimental", methods == AnimationMethods{}))
                        methods = AnimationMethods{};
                    int garmentMode = static_cast<int>(t.garments);
                    if (ImGui::Combo(
                            "Garments",
                            &garmentMode,
                            "VRM springs\0Bone cloth\0Mesh cloth (test)\0"))
                        t.garments = static_cast<GarmentMotion>(garmentMode);
                    if (t.garments != GarmentMotion::Springs)
                        ImGui::TextDisabled(
                            "Cloth simulation is removed; the VRM springs carry the garment.");
                    if (ImGui::TreeNode("Customize animation methods"))
                    {
                        ImGui::Checkbox(
                            "Inertialization (off: crossfade)", &methods.inertialization);
                        ImGui::Checkbox("Foot placement and locking", &methods.footPlacement);
                        ImGui::Checkbox("Body reach for emote contacts", &methods.bodyReach);
                        ImGui::Checkbox("Stride warping", &methods.strideWarping);
                        ImGui::TreePop();
                    }
                    if (ImGui::TreeNode("Secondary motion"))
                    {
                        auto const slider =
                            [](char const *label, float &strength, float maximum = 4.0f)
                        {
                            ImGui::SliderFloat(
                                label,
                                &strength,
                                0.0f,
                                maximum,
                                "%.2fx",
                                ImGuiSliderFlags_AlwaysClamp);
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
                    bool const upperShape = player.hasSoftTissue(SoftTissue::Upper);
                    bool const lowerShape = player.hasSoftTissue(SoftTissue::Lower);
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
                    ImGui::SliderFloat("Air control", &t.airControl, 0.0f, 30.0f);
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
                    {
                        world.setLevel(Level::Meadow);
                        player.teleport(world.parkour());
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Teleport to tea table"))
                    {
                        world.setLevel(Level::Meadow);
                        player.teleport(world.landmark() + glm::vec3(0, 2, 0));
                    }
                }
                if (ImGui::CollapsingHeader("Display"))
                {
                    char const *modes[] = {"Windowed", "Borderless fullscreen", "Fullscreen"};
                    int mode = static_cast<int>(windowMode);
                    if (ImGui::Combo("Window (F11)", &mode, modes, IM_ARRAYSIZE(modes)))
                    {
                        windowMode = static_cast<WindowMode>(mode);
                        applyWindowMode(window, windowMode);
                    }
                }
                if (ImGui::CollapsingHeader("Player camera"))
                {
                    float distance = playerCamera.distance();
                    if (ImGui::SliderFloat("Distance (wheel)", &distance, 0.0f, 12.0f))
                        playerCamera.setDistance(distance);
                    ImGui::SliderFloat(
                        "Field of view", &playerCamera.settings().fovDegrees, 40.0f, 110.0f);
                    ImGui::SliderFloat(
                        "Speed FOV boost", &playerCamera.settings().speedFovBoost, 0.0f, 30.0f);
                    ImGui::SliderFloat(
                        "Mouse sensitivity", &playerCamera.settings().lookSensitivity, 0.02f, 0.5f);
                    PlayerCameraSettings const &camera = playerCamera.settings();
                    glm::vec2 pan = playerCamera.panOffset();
                    bool panChanged = ImGui::SliderFloat(
                        "Pan sideways (Alt)",
                        &pan.x,
                        -camera.maxPanSideways,
                        camera.maxPanSideways);
                    panChanged |= ImGui::SliderFloat(
                        "Pan height (Alt)", &pan.y, camera.minPanHeight, camera.maxPanHeight);
                    if (panChanged)
                        playerCamera.setPan(pan);
                    if (ImGui::Button("Reset pan (middle click)"))
                        playerCamera.resetPan();
                    ImGui::SliderFloat(
                        "Pan sensitivity", &playerCamera.settings().panSensitivity, 0.002f, 0.05f);
                }
            },
            .gameOverlay =
                [&]
            {
                if (sheetShot and not sheetShot->label.empty())
                {
                    ImDrawList *draw = ImGui::GetForegroundDrawList();
                    ImVec2 const at{sheetShot->labelPosition.x, sheetShot->labelPosition.y};
                    ImVec2 const size = ImGui::GetFont()->CalcTextSizeA(
                        sheetShot->labelSize, FLT_MAX, 0.0f, sheetShot->label.c_str());
                    float const pad = 0.2f * sheetShot->labelSize;
                    draw->AddRectFilled(
                        {at.x - pad, at.y - pad},
                        {at.x + size.x + pad, at.y + size.y + pad},
                        IM_COL32(20, 22, 28, 190));
                    draw->AddText(
                        ImGui::GetFont(),
                        sheetShot->labelSize,
                        at,
                        IM_COL32(240, 242, 248, 255),
                        sheetShot->label.c_str());
                }
                emoteWheel.draw(devUI.scale());
                if (std::optional<Level> const chosen =
                        levelMenu.draw(world.level(), devUI.scale()))
                    travel(*chosen);
            },
            // Clean automated captures.
            .controlsHint =
                options.capturePath or options.recordFolder or contactSheet ? "" : kControlsHint,
        };

        uint64_t const startTicks = SDL_GetTicksNS();
        std::ofstream frameLog;
        if (options.frameLog)
        {
            frameLog.open(*options.frameLog);
            frameLog << "frame,frame_ms,raw_ms,update_ms";
            for (gfx::PassTiming const &step : renderer.cpuTimings())
                frameLog << ',' << step.name;
            frameLog << ",gpu_ms\n";
        }
        FramePacer framePacer;
        constexpr double kPhysicsStep = 1.0 / 60.0;
        constexpr auto kStepSeconds = static_cast<float>(kPhysicsStep);
        double physicsRemainder = 0.0;
        uint64_t physicsTicks = 0;
        bool pendingJump = false;
        double gameSeconds = 0.0; // paced, so it advances in whole display refreshes
        uint64_t lastTicks = startTicks;
        CpuProfile cpuProfile;

        while (running)
        {
            ZoneScopedN("Frame");
            uint64_t const frameStart = SDL_GetTicksNS();

            // --- Events ---
            float mouseDx = 0.0f;
            float mouseDy = 0.0f;
            bool jumpPressed = false;
            SDL_Event event;
            while (SDL_PollEvent(&event))
            {
                devUI.processEvent(event);
                switch (event.type)
                {
                    case SDL_EVENT_QUIT:
                        running = false;
                        break;
                    case SDL_EVENT_KEY_DOWN:
                        if (event.key.repeat)
                            break;
                        if (emoteWheel.isOpen() and event.key.key == SDLK_ESCAPE)
                            emoteWheel.cancel();
                        else if (
                            levelMenu.isOpen() and
                            (event.key.key == SDLK_ESCAPE or event.key.key == SDLK_L))
                            levelMenu.close();
                        else if (
                            levelMenu.isOpen() and event.key.key >= SDLK_1 and
                            event.key.key < SDLK_1 + kLevels.size())
                            travel(kLevels[event.key.key - SDLK_1].level);
                        else if (
                            emoteWheel.isOpen() and event.key.key >= SDLK_1 and
                            event.key.key <= SDLK_8)
                        {
                            if (std::optional<size_t> const slot =
                                    emoteWheel.atSlot(event.key.key - SDLK_1))
                            {
                                emoteWheel.cancel();
                                player.playEmote(emoteWheel.emote(*slot));
                            }
                        }
                        else if (event.key.key == SDLK_F1 or event.key.key == SDLK_ESCAPE)
                            devUI.toggle();
                        else if (event.key.key == SDLK_F2)
                            devUI.toggleFps();
                        else if (event.key.key == SDLK_F3)
                        {
                            settings.shadingStyle = gfx::nextShadingStyle(settings.shadingStyle);
                            styleBeforeLambert.reset();
                            devUI.notify(std::format("Shading: {}", styleName(settings)));
                        }
                        else if (event.key.key == SDLK_F4)
                        {
                            // A/B comparison: the chosen style against plain Lambert and back.
                            if (styleBeforeLambert)
                            {
                                settings.shadingStyle = *styleBeforeLambert;
                                styleBeforeLambert.reset();
                                devUI.notify(std::format("Shading: {}", styleName(settings)));
                            }
                            else if (settings.shadingStyle != gfx::ShadingStyle::Lambert)
                            {
                                styleBeforeLambert = settings.shadingStyle;
                                settings.shadingStyle = gfx::ShadingStyle::Lambert;
                                devUI.notify(
                                    std::format(
                                        "Shading: Lambert (F4: back to {})",
                                        gfx::kShadingStyleNames[static_cast<size_t>(
                                            *styleBeforeLambert)]));
                            }
                            else
                                devUI.notify("Shading: Lambert (pick another style with F3)");
                        }
                        else if (event.key.key == SDLK_F5)
                        {
                            ballGun = not ballGun;
                            firing = false;
                            devUI.showCrosshair(ballGun);
                            devUI.notify(
                                ballGun ? "Ball gun on: hold the left mouse button to fire"
                                        : "Ball gun off");
                        }
                        else if (event.key.key == SDLK_F12)
                            screenshotRequested = true;
                        else if (event.key.key == SDLK_F11)
                        {
                            windowMode = windowMode == WindowMode::Windowed ? WindowMode::Borderless
                                                                            : WindowMode::Windowed;
                            applyWindowMode(window, windowMode);
                        }
                        else if (devUI.wantsKeyboard())
                            break;
                        else if (event.key.key == SDLK_TAB)
                            freeCamera = not freeCamera;
                        else if (event.key.key == SDLK_V)
                            playerCamera.toggleFirstPerson();
                        else if (event.key.key == SDLK_R)
                            restart();
                        else if (event.key.key == SDLK_SPACE)
                            jumpPressed = true;
                        else if (
                            event.key.key == SDLK_B and not devUI.visible() and not freeCamera and
                            not levelMenu.isOpen())
                        {
                            emoteWheel.setEmotes(wheelEmotes);
                            emoteWheel.open();
                        }
                        else if (event.key.key == SDLK_L and not emoteWheel.isOpen())
                            levelMenu.open();
                        break;
                    case SDL_EVENT_KEY_UP:
                        if (event.key.key == SDLK_B and emoteWheel.isOpen())
                            if (std::optional<size_t> const chosen = emoteWheel.close())
                                player.playEmote(emoteWheel.emote(*chosen));
                        break;
                    case SDL_EVENT_MOUSE_BUTTON_DOWN:
                        if (event.button.button == SDL_BUTTON_MIDDLE and not devUI.visible())
                            playerCamera.resetPan();
                        if (event.button.button == SDL_BUTTON_RIGHT and devUI.visible() and
                            not devUI.wantsMouse())
                            mouseLook = true;
                        if (event.button.button == SDL_BUTTON_LEFT and emoteWheel.isOpen())
                        {
                            if (std::optional<size_t> const chosen = emoteWheel.close())
                                player.playEmote(emoteWheel.emote(*chosen));
                        }
                        else if (
                            event.button.button == SDL_BUTTON_LEFT and ballGun and
                            not devUI.wantsMouse() and not levelMenu.isOpen())
                            firing = true;
                        break;
                    case SDL_EVENT_MOUSE_BUTTON_UP:
                        if (event.button.button == SDL_BUTTON_RIGHT)
                            mouseLook = false;
                        if (event.button.button == SDL_BUTTON_LEFT)
                            firing = false;
                        break;
                    case SDL_EVENT_MOUSE_WHEEL:
                        if (devUI.wantsMouse() or freeCamera)
                            break;
                        if (emoteWheel.isOpen()) // the wheel turns the emote pages
                        {
                            if (event.wheel.y != 0.0f)
                                emoteWheel.turnPage(event.wheel.y > 0.0f ? -1 : 1);
                        }
                        else if (isTrackpadScroll(lastTrackpadScroll, event.wheel))
                        {
                            // Two-finger swipe turns the camera like moving the mouse would.
                            float const flip =
                                event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1.0f : 1.0f;
                            mouseDx += flip * event.wheel.x * kTrackpadLookScale;
                            mouseDy -= flip * event.wheel.y * kTrackpadLookScale;
                        }
                        else
                            playerCamera.zoom(event.wheel.y);
                        break;
                    case SDL_EVENT_PINCH_UPDATE:
                        if (not devUI.wantsMouse() and not freeCamera)
                            playerCamera.pinch(event.pinch.scale);
                        break;
                    case SDL_EVENT_MOUSE_MOTION:
                        if (mouseCaptured)
                        {
                            mouseDx += event.motion.xrel;
                            mouseDy += event.motion.yrel;
                        }
                        break;
                    default:
                        break;
                }
            }

            // Playing: the mouse controls the camera. Dev mode: the mouse is free unless right
            // mouse is held.
            // Automated runs leave the mouse alone: someone may be working meanwhile.
            bool const wantCapture = (not devUI.visible() or mouseLook) and
                not levelMenu.isOpen() and not options.autopilot and not automated;
            if (wantCapture != mouseCaptured)
            {
                SDL_SetWindowRelativeMouseMode(window, wantCapture);
                mouseCaptured = wantCapture;
            }

            if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED)
            {
                SDL_WaitEventTimeout(nullptr, 100);
                lastTicks = SDL_GetTicksNS();
                continue;
            }

            // --- Time ---
            uint64_t const nowTicks = SDL_GetTicksNS();
            double const rawSeconds = static_cast<double>(nowTicks - lastTicks) * 1e-9;
            lastTicks = nowTicks;
            auto const frameSeconds = options.fixedTimestep
                ? 1.0f / 60.0f
                : static_cast<float>(
                      framePacer.step(rawSeconds, refreshSeconds(window, settings.vsync)));
            float const dt = std::min(frameSeconds, 1.0f / 20.0f); // avoid huge steps after a hitch
            gameSeconds += frameSeconds;
            auto const time = static_cast<float>(gameSeconds);

            // --- Input ---
            bool const *keys = SDL_GetKeyboardState(nullptr);
            PlayerInput input;
            if (freeCamera)
            {
                flyCamera.look(mouseDx, mouseDy);
                if (not devUI.wantsKeyboard())
                    flyCamera.move(keys, dt);
            }
            else
            {
                if (emoteWheel.isOpen()) // the mouse points into the wheel instead of looking
                {
                    emoteWheel.aim(mouseDx, mouseDy);
                    mouseDx = 0.0f;
                    mouseDy = 0.0f;
                }
                // Alt turns mouse movement into a camera pan instead of looking around.
                bool const panHeld = (keys[SDL_SCANCODE_LALT] or keys[SDL_SCANCODE_RALT]) and
                    not devUI.visible() and not options.autopilot and
                    not playerCamera.firstPerson();
                if (panHeld)
                    playerCamera.pan(mouseDx, mouseDy);
                else
                    playerCamera.look(mouseDx, mouseDy);
                if (not devUI.wantsKeyboard() and not levelMenu.isOpen())
                {
                    input.move.y =
                        (keys[SDL_SCANCODE_W] ? 1.0f : 0.0f) - (keys[SDL_SCANCODE_S] ? 1.0f : 0.0f);
                    input.move.x =
                        (keys[SDL_SCANCODE_D] ? 1.0f : 0.0f) - (keys[SDL_SCANCODE_A] ? 1.0f : 0.0f);
                    input.sprint = keys[SDL_SCANCODE_LSHIFT];
                    input.slide = keys[SDL_SCANCODE_LCTRL] or keys[SDL_SCANCODE_C];
                    input.jumpPressed = jumpPressed;
                    input.jumpHeld = keys[SDL_SCANCODE_SPACE];
                }
            }
            // Finish background character loads a few textures at a time; the old appearance
            // stays visible until the new model is fully uploaded.
            for (size_t idx = 0; idx != characters.size(); ++idx)
            {
                UploadState const state = stepCharacterUpload(characters[idx], renderer);
                if (not requestedCharacter or *requestedCharacter != idx)
                    continue;
                if (state == UploadState::Ready)
                {
                    applyCharacter(idx);
                    characterReadyFrame = frame;
                }
                else if (state == UploadState::Failed)
                {
                    log::warn("{}", characters[idx].error);
                    requestedCharacter.reset();
                }
            }

            // --- Simulation ---
            {
                ZoneScopedN("Simulation");
                pendingJump = pendingJump or input.jumpPressed;
                // Keep elapsed time across short frames. Catch up at most a few steps per frame:
                // when steps cost more than they simulate, catching up fully would make every
                // frame longer than the last. Fall behind (slow motion) instead.
                constexpr double kMaxCatchUp = 3.0 * kPhysicsStep;
                physicsRemainder = std::min(
                    physicsRemainder +
                        (options.fixedTimestep ? kPhysicsStep : std::min(rawSeconds, 0.25)),
                    kMaxCatchUp);
                while (physicsRemainder >= kPhysicsStep)
                {
                    physicsRemainder -= kPhysicsStep;
                    ++physicsTicks;
                    input.jumpPressed = pendingJump;
                    pendingJump = false;
                    if (options.autopilot)
                    {
                        uint64_t const tick = physicsTicks % 360;
                        input.move = {0.0f, 1.0f};
                        input.sprint = tick > 150;
                        input.slide = tick > 240 and tick < 318;
                        input.jumpPressed = tick == 90 or tick == 117 or tick == 306;
                        input.jumpHeld = (tick > 90 and tick < 138) or (tick > 306 and tick < 330);
                        playerCamera.turn(12.0f * kStepSeconds);
                    }
                    cpuProfile.start();
                    player.update(
                        kStepSeconds,
                        input,
                        playerCamera.yawDegrees(),
                        playerCamera.firstPerson() and not freeCamera);
                    cpuProfile.stop(CpuProfile::PlayerUpdate);
                    gunCooldown = std::max(gunCooldown - kStepSeconds, 0.0f);
                    if (firing and gunCooldown <= 0.0f)
                    {
                        CameraView const aim =
                            freeCamera ? flyCamera.cameraView() : playerCamera.cameraView();
                        shootBall(world, aim, player.position(), not freeCamera);
                        gunCooldown = kGunInterval;
                    }
                    world.applyWaterForces(kStepSeconds);
                    world.rememberBodyTransforms();
                    physics.step(kStepSeconds);
                    cpuProfile.stop(CpuProfile::Physics);
                    player.animate(kStepSeconds);
                    cpuProfile.stop(CpuProfile::Animation);
                    if (player.position().y < world.fallLimit())
                        respawn();
                    if (std::optional<char const *> const checkpoint =
                            world.reachCheckpoint(player.position()))
                        devUI.notify(*checkpoint);
                }
            }

            auto const fraction = static_cast<float>(physicsRemainder / kPhysicsStep);
            glm::vec3 const feet = player.renderPosition(fraction);
            playerCamera.update(dt, player, physics, feet);

            // Shader hot reload: poll the shader folder a few times per second.
            shaderPollTimer += dt;
            if (devState.autoReloadShaders and shaderPollTimer > 0.25f)
            {
                shaderPollTimer = 0.0f;
                if (renderer.shaderCompiler().shadersChanged())
                    renderer.requestShaderReload();
            }

            devState.frameMs = frameSeconds * 1000.0f;
            devState.gpuFrameMs = renderer.gpuFrameMs();
            devState.passTimings = renderer.passTimings();
            devState.graph = &renderer.graph();
            devState.transientMb = static_cast<float>(renderer.transientMemory()) / 1048576.0f;
            devState.transientUnsharedMb =
                static_cast<float>(renderer.transientMemoryUnshared()) / 1048576.0f;
            devState.ev100 = renderer.ev100();
            devState.meteredEv100 = renderer.meteredEv100();
            devState.shadersCompiling = renderer.shadersCompiling();
            devState.renderExtent = renderer.renderExtent();
            devState.windowExtent = renderer.swapchain().extent();
            devState.dlssAvailable = renderer.dlss().available();
            devState.dlssStatus = renderer.dlss().status().c_str();
            devState.metalFxAvailable = renderer.metalFx().available();
            devState.metalFxStatus = renderer.metalFx().status().c_str();
            cpuProfile.start();
            devUI.build(devState);
            cpuProfile.stop(CpuProfile::DevUi);

            // --- Render ---
            draws.clear();
            if (contactSheet)
                world.collectTerrain(draws);
            else
                world.collectDraws(draws, fraction);
            glm::mat4 renderModel = player.modelMatrix();
            renderModel[3] += glm::vec4(feet - player.position(), 0.0f);
            bool const showPlayer =
                freeCamera or not playerCamera.firstPerson() or contactSheet.has_value();
            draws.push_back(
                {characters[activeCharacter].mesh,
                 renderModel,
                 0,
                 not showPlayer,
                 gfx::kPlayerMotionKey,
                 player.blink(),
                 player.relaxed(),
                 player.mouth(),
                 player.tissueOffset(),
                 player.tissueSize()});

            CameraView view = freeCamera ? flyCamera.cameraView() : playerCamera.cameraView();
            VkExtent2D const extent = windowPixelSize(window);
            float const aspect =
                static_cast<float>(extent.width) / static_cast<float>(std::max(1u, extent.height));
            // The contact sheet holds the emote at each moment and frames it with its own camera,
            // once the emote has blended in fully.
            sheetShot.reset();
            sheetFrame.reset();
            bool const emoteSheet = contactSheet and contactSheet->kind() == SheetKind::Emote;
            bool const modelSheet = contactSheet and contactSheet->kind() == SheetKind::Model;
            bool const modelReady = modelSheet and not requestedCharacter and player.grounded() and
                frame >= characterReadyFrame + kModelSheetWarmup;
            if ((emoteSheet and player.emoteDuration() > 0.0f) or modelReady)
            {
                CharacterOption const &shown = characters[activeCharacter];
                SkinnedModel const &shownModel = shown.model ? *shown.model : mannequin.model;
                float const height = shown.model ? kModelHeight : kCharacterHeight;
                std::optional<std::pair<glm::vec3, glm::vec3>> const bounds =
                    jointBounds(shownModel, player.jointMatrices(), renderModel);
                SheetSubject const subject{
                    .feet = feet,
                    .forward = glm::vec3(renderModel[2]),
                    .height = height,
                    .head = headPosition(shownModel, player.jointMatrices(), renderModel)
                                .value_or(feet + glm::vec3(0.0f, 0.87f * height, 0.0f)),
                    .boundsMin = bounds ? bounds->first : glm::vec3(0.0f),
                    .boundsMax = bounds ? bounds->second : glm::vec3(0.0f),
                };
                sheetShot = contactSheet->shot(
                    subject,
                    glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height)),
                    player.emoteDuration(),
                    player.emote().loop);
                view = sheetShot->view;
                if (emoteSheet and not player.emoteSettled())
                {
                    sheetShot->capture = false;
                    sheetShot->label.clear();
                    player.freezeEmote(0.0f);
                }
                else if (emoteSheet)
                    player.freezeEmote(sheetShot->emoteTime);
            }
            else if (contactSheet and frame > 1200 + characterReadyFrame)
            {
                if (emoteSheet)
                    log::error("Contact sheet: no emote played (see --emote)");
                else
                    log::error("Model sheet: the character did not load or stand still");
                running = false;
            }

            ++frame;
            if (std::optional<std::string> const next = player.emoteFollowUp())
            {
                auto const named = [&](Emote const &emote) { return emote.name == *next; };
                if (auto const found = std::ranges::find_if(emotes, named); found != emotes.end())
                    player.playEmote(*found);
                else
                    player.stopEmote();
            }
            if (pendingEmote and player.grounded() and not requestedCharacter)
            {
                auto const named = [&](Emote const &emote)
                { return emote.name.starts_with(*pendingEmote); };
                if (auto const found = std::ranges::find_if(emotes, named); found != emotes.end())
                    player.playEmote(*found);
                else
                {
                    std::string names;
                    for (Emote const &emote : emotes)
                        names += (names.empty() ? "" : ", ") + emote.name;
                    log::warn("No emote named {} (the emotes: {})", *pendingEmote, names);
                    if (contactSheet)
                    {
                        exitCode = 1;
                        running = false;
                    }
                }
                pendingEmote.reset();
            }
            bool const lastFrame = options.frameLimit and frame >= *options.frameLimit;

            gfx::FrameInput frameInput;
            frameInput.view = view.view;
            frameInput.projection = infiniteReverseZ(view.fovDegrees, aspect, view.nearPlane);
            frameInput.cameraPosition = view.position;
            frameInput.time = time;
            frameInput.windowExtent = extent;
            // The meadow's grass and lake are not part of the other levels.
            gfx::RenderSettings levelSettings = settings;
            if (world.level() != Level::Meadow)
            {
                levelSettings.grass = false;
                levelSettings.water = false;
            }
            if (contactSheet) // nothing hides the feet or reflects the body
            {
                levelSettings.grass = false;
                levelSettings.water = false;
            }
            frameInput.settings = &levelSettings;
            frameInput.draws = draws;
            frameInput.joints = player.jointMatrices();
            frameInput.player = glm::vec4(player.position(), 1.2f); // grass bends within 1.2 m
            // The player first (a capsule from the feet up), then the balls.
            waterBodies.clear();
            waterBodies.push_back({player.position(), 1.8f, 0.3f});
            world.collectWaterBodies(waterBodies);
            frameInput.waterBodies = waterBodies;
            frameInput.overlay = [&](VkCommandBuffer cmd) { devUI.record(cmd); };
            if (screenshotRequested)
                frameInput.capturePath = screenshotPath();
            else if (lastFrame and options.capturePath)
                frameInput.capturePath = options.capturePath;
            else if (options.recordFolder)
                frameInput.capturePath = *options.recordFolder / std::format("{:05}.png", frame);
            screenshotRequested = false;
            if (sheetShot and sheetShot->capture)
                frameInput.onCapture = [&](gfx::ImageData const &image) { sheetFrame = image; };

            double const updateMs = static_cast<double>(SDL_GetTicksNS() - nowTicks) * 1e-6;
            cpuProfile.start();
            renderer.render(frameInput);
            cpuProfile.stop(CpuProfile::Render);
            if (sheetShot and (modelSheet or player.emoteSettled()))
            {
                contactSheet->advance(sheetFrame ? &*sheetFrame : nullptr);
                if (contactSheet->done())
                {
                    if (not contactSheet->save())
                        exitCode = 1;
                    running = false;
                }
            }
            if (frameLog)
            {
                frameLog << frame << ',' << frameSeconds * 1000.0f << ',' << rawSeconds * 1000.0
                         << ',' << updateMs;
                for (gfx::PassTiming const &step : renderer.cpuTimings())
                    frameLog << ',' << step.milliseconds;
                frameLog << ',' << renderer.gpuFrameMs() << '\n';
            }
            if (frame <= 2) // exclude initial shader compilation from every section
                cpuProfile = {};
            else
                cpuProfile.addFrame(static_cast<double>(SDL_GetTicksNS() - frameStart) * 1e-6);
            FrameMark;

            if (lastFrame)
            {
                glm::vec3 const p = player.position();
                log::info(
                    "t={:.2f}s player at ({:.1f}, {:.1f}, {:.1f}), speed {:.1f} m/s, {}, GPU "
                    "{:.2f} ms",
                    time,
                    p.x,
                    p.y,
                    p.z,
                    player.horizontalSpeed(),
                    player.sliding() ? "sliding" : (player.grounded() ? "grounded" : "airborne"),
                    renderer.gpuFrameMs());
                log::info(
                    "  draws: {} camera, {} shadow (of {} objects)",
                    renderer.sceneDraws(),
                    renderer.shadowDraws(),
                    draws.size());
                log::info(
                    "  exposure: EV100 {:.2f} (scene meters {:.2f})",
                    renderer.ev100(),
                    renderer.meteredEv100());
                gfx::RenderGraphStats const &graph = renderer.graph().stats();
                log::info(
                    "  render graph: {} passes ({} async, {} culled), {} submits, {} barriers "
                    "({} image/buffer), {} queue transfers",
                    graph.passes,
                    graph.asyncPasses,
                    graph.culled,
                    graph.submits,
                    graph.barriers,
                    graph.imageBarriers,
                    graph.queueTransfers);
                cpuProfile.log();
                for (gfx::PassTiming const &step : renderer.cpuTimings())
                    log::info("    {:<16} {:6.3f} ms", step.name, step.milliseconds);
                for (gfx::PassTiming const &pass : renderer.passTimings())
                    log::info("  {:<18} {:6.3f} ms", pass.name, pass.milliseconds);
                running = false;
            }
        }

        context.waitIdle();
    }

    SDL_DestroyWindow(window);
    SDL_Quit();
    return exitCode;
}

} // namespace grphx
