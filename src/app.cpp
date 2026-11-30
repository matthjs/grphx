#include "app.hpp"

#include "core/log.hpp"
#include "dev/dev_ui.hpp"
#include "gfx/context.hpp"
#include "gfx/renderer.hpp"
#include "scene/camera.hpp"

#include <SDL3/SDL.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <chrono>
#include <format>
#include <memory>

namespace grphx {

namespace {

VkExtent2D windowPixelSize(SDL_Window* window) {
    int width = 0, height = 0;
    SDL_GetWindowSizeInPixels(window, &width, &height);
    return {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

std::filesystem::path screenshotPath() {
    const auto now = std::chrono::system_clock::now();
    return std::format("screenshots/grphx_{:%Y%m%d_%H%M%S}.png", std::chrono::floor<std::chrono::seconds>(now));
}

} // namespace

int run(const AppOptions& options) {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
        fatal(std::format("SDL_Init failed: {}", SDL_GetError()));

    SDL_Window* window = SDL_CreateWindow("grphx", 1600, 900,
                                          SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window)
        fatal(std::format("SDL_CreateWindow failed: {}", SDL_GetError()));

    {
        gfx::Context context(window, options.validation);
        gfx::Renderer renderer(context, windowPixelSize(window), true);
        DevUI devUI(window, context, renderer.swapchain().format(), renderer.swapchain().imageCount());

        gfx::RenderSettings settings;
        FlyCamera camera;
        bool looking = false;
        bool running = true;
        bool screenshotRequested = false;
        uint64_t frame = 0;
        float shaderPollTimer = 0.0f;
        float cpuFrameMs = 0.0f;

        DevModeState devState{
            .settings = settings,
            .camera = camera,
            .gpuName = context.gpuName,
            .shaderError = renderer.shaderError(),
            .reloadShaders = [&] { renderer.reloadShaders(); },
            .takeScreenshot = [&] { screenshotRequested = true; },
        };

        const uint64_t startTicks = SDL_GetTicksNS();
        uint64_t lastTicks = startTicks;

        while (running) {
            ZoneScopedN("Frame");

            // --- Events ---
            float mouseDx = 0.0f, mouseDy = 0.0f;
            SDL_Event event;
            while (SDL_PollEvent(&event)) {
                devUI.processEvent(event);
                switch (event.type) {
                case SDL_EVENT_QUIT:
                    running = false;
                    break;
                case SDL_EVENT_KEY_DOWN:
                    if (event.key.repeat)
                        break;
                    if (event.key.key == SDLK_F1)
                        devUI.visible = !devUI.visible;
                    else if (event.key.key == SDLK_F12)
                        screenshotRequested = true;
                    else if (event.key.key == SDLK_ESCAPE && !devUI.wantsKeyboard())
                        running = false;
                    break;
                case SDL_EVENT_MOUSE_BUTTON_DOWN:
                    if (event.button.button == SDL_BUTTON_RIGHT && !devUI.wantsMouse()) {
                        looking = true;
                        SDL_SetWindowRelativeMouseMode(window, true);
                    }
                    break;
                case SDL_EVENT_MOUSE_BUTTON_UP:
                    if (event.button.button == SDL_BUTTON_RIGHT && looking) {
                        looking = false;
                        SDL_SetWindowRelativeMouseMode(window, false);
                    }
                    break;
                case SDL_EVENT_MOUSE_MOTION:
                    if (looking) {
                        mouseDx += event.motion.xrel;
                        mouseDy += event.motion.yrel;
                    }
                    break;
                default:
                    break;
                }
            }

            if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) {
                SDL_WaitEventTimeout(nullptr, 100);
                lastTicks = SDL_GetTicksNS();
                continue;
            }

            // --- Update ---
            const uint64_t nowTicks = SDL_GetTicksNS();
            const float dt = static_cast<float>(nowTicks - lastTicks) * 1e-9f;
            lastTicks = nowTicks;
            cpuFrameMs = dt * 1000.0f;
            const float time = static_cast<float>(nowTicks - startTicks) * 1e-9f;

            camera.look(mouseDx, mouseDy);
            if (!devUI.wantsKeyboard())
                camera.move(SDL_GetKeyboardState(nullptr), dt);

            // Shader hot reload: poll the shader folder a few times per second.
            shaderPollTimer += dt;
            if (devState.autoReloadShaders && shaderPollTimer > 0.25f) {
                shaderPollTimer = 0.0f;
                if (renderer.shaderCompiler().shadersChanged())
                    renderer.reloadShaders();
            }

            devState.cpuFrameMs = cpuFrameMs;
            devState.gpuFrameMs = renderer.gpuFrameMs();
            devUI.build(devState);

            // --- Render ---
            ++frame;
            const bool lastFrame = options.frameLimit && frame >= *options.frameLimit;
            const VkExtent2D extent = windowPixelSize(window);

            gfx::FrameInput input;
            input.view = camera.view();
            input.projection = camera.projection(static_cast<float>(extent.width) /
                                                 static_cast<float>(std::max(1u, extent.height)));
            input.cameraPosition = camera.position;
            input.time = time;
            input.windowExtent = extent;
            input.settings = &settings;
            input.overlay = [&](VkCommandBuffer cmd) { devUI.record(cmd); };
            if (screenshotRequested)
                input.capturePath = screenshotPath();
            else if (lastFrame && options.capturePath)
                input.capturePath = options.capturePath;
            screenshotRequested = false;

            renderer.render(input);
            FrameMark;

            if (lastFrame)
                running = false;
        }

        context.waitIdle();
    }

    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}

} // namespace grphx
