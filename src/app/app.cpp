#include "app/app.hpp"

#include "app/session.hpp"
#include "core/log.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <format>
#include <optional>

namespace grphx
{

namespace
{

// SDL for the lifetime of the run; the window and everything made from it go away first.
class Sdl
{
    public:
        Sdl()
        {
            if (not SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
                fatal(std::format("SDL_Init failed: {}", SDL_GetError()));
        }

        ~Sdl() { SDL_Quit(); }
};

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

// Owns the window, so it is destroyed before SDL quits and after the renderer.
struct Window
{
    SDL_Window *window = nullptr;

    ~Window() { SDL_DestroyWindow(window); }
};

} // namespace

int run(AppOptions const &options)
{
    bool const automated = options.frameLimit or options.contactSheet or options.modelSheet;
    // Automated runs (--frames, contact and model sheets) stay in the background: on macOS the
    // app would otherwise become the active one and take the focus from whatever the user is
    // doing.
    if (automated)
    {
        SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
        SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    }
    Sdl const sdl;
    SDL_DisplayID const display = chooseDisplay(options.display);
    SDL_Point const windowSize = initialWindowSize(display);
    // Automated runs don't take the keyboard focus from whatever the user is doing.
    SDL_WindowFlags const background = automated ? SDL_WINDOW_NOT_FOCUSABLE : SDL_WindowFlags{0};
    Window const window{SDL_CreateWindow(
        "grphx",
        windowSize.x,
        windowSize.y,
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | background |
            (options.hiddenWindow ? SDL_WINDOW_HIDDEN : 0))};
    if (window.window == nullptr)
        fatal(std::format("SDL_CreateWindow failed: {}", SDL_GetError()));
    if (not options.hiddenWindow)
        SDL_SetWindowPosition(
            window.window,
            SDL_WINDOWPOS_CENTERED_DISPLAY(display),
            SDL_WINDOWPOS_CENTERED_DISPLAY(display));

    Session session(options, window.window);
    session.run();
    return session.exitCode();
}

} // namespace grphx
