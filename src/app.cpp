#include "app.hpp"

#include "anim/animation.hpp"
#include "anim/mannequin.hpp"
#include "anim/retarget.hpp"
#include "core/log.hpp"
#include "dev/dev_ui.hpp"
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
#include <memory>

namespace grphx
{

namespace
{

constexpr char const *kControlsHint =
    "WASD move  |  Shift sprint  |  Ctrl / C slide  |  Space jump, again in the air: double jump\n"
    "Mouse look  |  Wheel zoom  |  V first person  |  R respawn  |  Tab free camera\n"
    "F1 / Esc dev mode  |  F11 fullscreen  |  F12 screenshot";

// A character the player can be shown as: the mannequin, or a model from the assets folder
// (assets/private/ for models that stay off the public repository). Like SkinnedModel, it may
// throw when moved (MSVC's unordered_map); the list is built once at startup.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct CharacterOption
{
    std::string                 name;
    std::filesystem::path       path;  // empty for the mannequin
    std::optional<SkinnedModel> model; // loaded on first use
    std::optional<Retarget>     retarget;
    gfx::MeshId                 mesh = 0;
    std::string                 error; // why it could not be loaded
};

std::vector<CharacterOption> findCharacters(gfx::MeshId mannequinMesh)
{
    std::vector<CharacterOption> characters;
    characters.push_back({.name = "Mannequin", .mesh = mannequinMesh});
    std::filesystem::path const assets = GRPHX_ASSET_DIR;
    for (auto const &[directory, suffix] :
         {std::pair{assets, ""}, std::pair{assets / "private", " (private)"}})
    {
        std::error_code error;
        for (auto const &entry : std::filesystem::directory_iterator(directory, error))
        {
            std::string const extension = entry.path().extension().string();
            if (extension == ".glb" or extension == ".gltf" or extension == ".vrm")
                characters.push_back(
                    {.name = entry.path().stem().string() + suffix, .path = entry.path()});
        }
    }
    return characters;
}

// Loads the model, uploads its textures and mesh, and fits the mannequin's animations to it.
void loadCharacter(
    CharacterOption &character, gfx::Renderer &renderer, SkinnedModel const &mannequin)
{
    if (character.model or not character.error.empty() or character.path.empty())
        return;
    std::expected<SkinnedModel, std::string> loaded = loadSkinnedModel(character.path, 1.6f);
    if (not loaded)
    {
        character.error = loaded.error();
        return;
    }
    std::expected<Retarget, std::string> retarget = Retarget::create(mannequin, *loaded);
    if (not retarget)
    {
        character.error = std::format("Cannot animate {}: {}", character.name, retarget.error());
        return;
    }

    // Vertices refer to the model's images; point them at the uploaded textures instead.
    std::vector<uint32_t> textures;
    for (gfx::ImageData const &image : loaded->images)
        textures.push_back(renderer.uploadTexture(image));
    for (gfx::SkinnedVertex &vertex : loaded->mesh.skinnedVertices)
        if (vertex.texcoord.z > 0.0f)
            vertex.texcoord.z =
                static_cast<float>(1 + textures[static_cast<size_t>(vertex.texcoord.z) - 1]);
    character.mesh = renderer.uploadMesh(loaded->mesh);
    loaded->images.clear(); // on the GPU now
    character.model = std::move(*loaded);
    character.retarget = std::move(*retarget);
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
            d_totals[Frame] += ms;
            d_worstFrame = std::max(d_worstFrame, ms);
        }
        void countFrame() { ++d_frames; }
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

std::filesystem::path screenshotPath()
{
    auto const now = std::chrono::system_clock::now();
    return std::format(
        "screenshots/grphx_{:%Y%m%d_%H%M%S}.png", std::chrono::floor<std::chrono::seconds>(now));
}

} // namespace

int run(AppOptions const &options)
{
    if (not SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
        fatal(std::format("SDL_Init failed: {}", SDL_GetError()));

    SDL_Window *window = SDL_CreateWindow(
        "grphx",
        1600,
        900,
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (not window)
        fatal(std::format("SDL_CreateWindow failed: {}", SDL_GetError()));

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

        gfx::Context context(window, options.validation);
        startupStep("Vulkan context");
        gfx::Renderer renderer(context, windowPixelSize(window), true);
        startupStep("Renderer + shaders");
        DevUI devUI(
            window, context, renderer.swapchain().format(), renderer.swapchain().imageCount());
        devUI.show(options.devModeVisible);

        // --- Game world ---
        Physics physics;
        World world(renderer, physics, 1337);
        startupStep("World");
        renderer.setGrassField(world.grassField());
        SkinnedModel const characterModel = buildMannequin(1.8f);
        gfx::MeshId const characterMesh = renderer.uploadMesh(characterModel.mesh);
        Player player(physics, characterModel, world.spawnPoint());
        std::vector<CharacterOption> characters = findCharacters(characterMesh);
        size_t activeCharacter = 0;
        auto const selectCharacter = [&](size_t index)
        {
            CharacterOption &character = characters[index];
            loadCharacter(character, renderer, characterModel);
            if (not character.error.empty())
            {
                log::warn("{}", character.error);
                return;
            }
            activeCharacter = index;
            bool const custom = character.model.has_value();
            player.setAppearance(
                custom ? &*character.model : nullptr, custom ? &*character.retarget : nullptr);
        };
        if (options.character)
            for (size_t idx = 0; idx != characters.size(); ++idx)
                if (characters[idx].name.starts_with(*options.character))
                {
                    selectCharacter(idx);
                    break;
                }
        PlayerCamera playerCamera;
        startupStep("Character");
        if (options.startAtLandmark)
            player.teleport(world.landmark() + glm::vec3(0.0f, 0.5f, -4.0f));
        if (options.cameraDistance)
            playerCamera.setDistance(*options.cameraDistance);

        gfx::RenderSettings settings;
        settings.vsync = options.vsync;
        if (options.debugView)
            settings.debugView = static_cast<gfx::DebugView>(*options.debugView);
        WindowMode windowMode = options.windowMode;
        applyWindowMode(window, windowMode);
        FlyCamera flyCamera;
        bool freeCamera = false;
        bool mouseLook = false;     // right mouse held while dev mode is open
        bool mouseCaptured = false; // relative mouse mode active
        bool running = true;
        bool screenshotRequested = false;
        uint64_t frame = 0;
        float shaderPollTimer = 0.0f;
        std::vector<gfx::DrawItem> draws;

        auto respawn = [&]
        {
            player.teleport(world.spawnPoint());
            world.resetDynamicObjects();
        };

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
                    if (ImGui::BeginCombo("Character", characters[activeCharacter].name.c_str()))
                    {
                        for (size_t idx = 0; idx != characters.size(); ++idx)
                            if (ImGui::Selectable(
                                    characters[idx].name.c_str(), idx == activeCharacter))
                                selectCharacter(idx);
                        ImGui::EndCombo();
                    }
                    for (CharacterOption const &character : characters)
                        if (not character.error.empty())
                            ImGui::TextColored(
                                {1.0f, 0.5f, 0.4f, 1.0f}, "%s", character.error.c_str());
                    if (characters.size() == 1)
                        ImGui::TextDisabled("Add .vrm / .glb models to assets/private/");
                    PlayerTuning &t = player.tuning();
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
                    if (ImGui::Button("Respawn (R)"))
                        respawn();
                    ImGui::SameLine();
                    if (ImGui::Button("Teleport to tea table"))
                        player.teleport(world.landmark() + glm::vec3(0, 2, 0));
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
                }
            },
            .controlsHint = kControlsHint,
        };

        uint64_t const startTicks = SDL_GetTicksNS();
        uint64_t lastTicks = startTicks;
        CpuProfile cpuProfile;

        while (running)
        {
            ZoneScopedN("Frame");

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
                        if (event.key.key == SDLK_F1 or event.key.key == SDLK_ESCAPE)
                            devUI.toggle();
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
                            respawn();
                        else if (event.key.key == SDLK_SPACE)
                            jumpPressed = true;
                        break;
                    case SDL_EVENT_MOUSE_BUTTON_DOWN:
                        if (event.button.button == SDL_BUTTON_RIGHT and devUI.visible() and
                            not devUI.wantsMouse())
                            mouseLook = true;
                        break;
                    case SDL_EVENT_MOUSE_BUTTON_UP:
                        if (event.button.button == SDL_BUTTON_RIGHT)
                            mouseLook = false;
                        break;
                    case SDL_EVENT_MOUSE_WHEEL:
                        if (not devUI.wantsMouse() and not freeCamera)
                            playerCamera.zoom(event.wheel.y);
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
            bool const wantCapture = (not devUI.visible() or mouseLook) and not options.autopilot;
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
            float const frameSeconds = static_cast<float>(nowTicks - lastTicks) * 1e-9f;
            float const dt = std::min(frameSeconds, 1.0f / 20.0f); // avoid huge steps after a hitch
            lastTicks = nowTicks;
            float const time = static_cast<float>(nowTicks - startTicks) * 1e-9f;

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
                playerCamera.look(mouseDx, mouseDy);
                if (not devUI.wantsKeyboard())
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
            if (options.autopilot)
            {
                // A 6 second cycle: run, jump + double jump, sprint, slide, jump out of the slide.
                float const cycle = std::fmod(time, 6.0f);
                auto const pressedAt = [&](float moment)
                { return std::abs(cycle - moment) < dt * 0.5f; };
                input.move = {0.0f, 1.0f};
                input.sprint = cycle > 2.5f;
                input.slide = cycle > 4.0f and cycle < 5.3f;
                input.jumpPressed = pressedAt(1.5f) or pressedAt(1.95f) or pressedAt(5.1f);
                input.jumpHeld = (cycle > 1.5f and cycle < 2.3f) or (cycle > 5.1f and cycle < 5.5f);
                playerCamera.turn(12.0f * dt);
            }

            // --- Simulation ---
            {
                ZoneScopedN("Simulation");
                cpuProfile.start();
                player.update(
                    dt,
                    input,
                    playerCamera.yawDegrees(),
                    playerCamera.firstPerson() and not freeCamera);
                cpuProfile.stop(CpuProfile::PlayerUpdate);
                physics.step(dt);
                cpuProfile.stop(CpuProfile::Physics);
                player.animate(dt);
                playerCamera.update(dt, player, physics);
                cpuProfile.stop(CpuProfile::Animation);
                if (player.position().y < -60.0f)
                    respawn();
            }

            // Shader hot reload: poll the shader folder a few times per second.
            shaderPollTimer += dt;
            if (devState.autoReloadShaders and shaderPollTimer > 0.25f)
            {
                shaderPollTimer = 0.0f;
                if (renderer.shaderCompiler().shadersChanged())
                    renderer.requestShaderReload();
            }

            devState.cpuFrameMs = frameSeconds * 1000.0f;
            devState.gpuFrameMs = renderer.gpuFrameMs();
            devState.passTimings = renderer.passTimings();
            devState.shadersCompiling = renderer.shadersCompiling();
            cpuProfile.start();
            devUI.build(devState);
            cpuProfile.stop(CpuProfile::DevUi);

            // --- Render ---
            draws.clear();
            world.collectDraws(draws);
            bool const showPlayer = freeCamera or not playerCamera.firstPerson();
            if (showPlayer)
                draws.push_back({characters[activeCharacter].mesh, player.modelMatrix(), 0});

            CameraView const view = freeCamera ? flyCamera.cameraView() : playerCamera.cameraView();
            VkExtent2D const extent = windowPixelSize(window);
            float const aspect =
                static_cast<float>(extent.width) / static_cast<float>(std::max(1u, extent.height));

            ++frame;
            bool const lastFrame = options.frameLimit and frame >= *options.frameLimit;

            gfx::FrameInput frameInput;
            frameInput.view = view.view;
            frameInput.projection = infiniteReverseZ(view.fovDegrees, aspect, view.nearPlane);
            frameInput.cameraPosition = view.position;
            frameInput.time = time;
            frameInput.windowExtent = extent;
            frameInput.settings = &settings;
            frameInput.draws = draws;
            frameInput.joints = player.jointMatrices();
            frameInput.player = glm::vec4(player.position(), 1.2f); // grass bends within 1.2 m
            frameInput.overlay = [&](VkCommandBuffer cmd) { devUI.record(cmd); };
            if (screenshotRequested)
                frameInput.capturePath = screenshotPath();
            else if (lastFrame and options.capturePath)
                frameInput.capturePath = options.capturePath;
            screenshotRequested = false;

            cpuProfile.start();
            renderer.render(frameInput);
            cpuProfile.stop(CpuProfile::Render);
            if (frame > 2) // the first frames include waiting for the initial shader compile
                cpuProfile.addFrame(frameSeconds * 1000.0);
            cpuProfile.countFrame();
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
    return 0;
}

} // namespace grphx
